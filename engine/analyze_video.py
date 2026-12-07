"""
Commercial-Grade 6-Lane Nighttime Corridor Analysis Pipeline (v2.1)
Key Engineering Improvements:
- 2D Alpha-Beta Kinematic Filter + OLS Regression Speed (zero jitter spikes)
- Sustained 85th-Percentile Speed + True Dual-Zone Verification (not noisy max spikes)
- Detrended Residual SDLP + Reversal Weaving Detection (ignores clean legal lane changes)
- Temporally Persistent (>=3 frame) Class-Length-Aware SSMs (TTC, DRAC, THW, Cut-In)
- Commercial ATMS Visual Overlay: Subtle 6-lane + median projection, motion trails, risk tags & auto-cropped evidence thumbnails
"""

import argparse
import json
import math
import os
import subprocess
import time
from collections import deque
from typing import Dict, List, Tuple

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from ultralytics import YOLO

from engine.night_enhance import NightVisionPreprocessor
from engine.physics_ssm import IRCPhysicsSSMEngine, KinematicFilter2D
from engine.enforcement_core import CorridorEnforcementEngine

VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def reencode_browser_h264(raw_mp4: str, final_mp4: str) -> None:
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y", "-i", raw_mp4,
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        final_mp4,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if os.path.exists(raw_mp4):
        os.remove(raw_mp4)


def draw_commercial_overlay_grid(frame: np.ndarray, physics: IRCPhysicsSSMEngine) -> np.ndarray:
    grid = frame.copy()
    l_m = physics.road_length_m
    bounds = physics.get_lane_boundaries_m()

    for x0, x1, label in bounds:
        if label == "MEDIAN":
            poly = np.array([
                physics.meters_to_pixel(x0, 0), physics.meters_to_pixel(x1, 0),
                physics.meters_to_pixel(x1, l_m), physics.meters_to_pixel(x0, l_m)
            ], dtype=np.int32)
            cv2.fillPoly(grid, [poly], (30, 95, 180))
        else:
            cv2.line(grid, physics.meters_to_pixel(x0, 0), physics.meters_to_pixel(x0, l_m), (135, 165, 190), 1)
            cv2.line(grid, physics.meters_to_pixel(x1, 0), physics.meters_to_pixel(x1, l_m), (135, 165, 190), 1)

    # Outer edges
    cv2.line(grid, physics.meters_to_pixel(0, 0), physics.meters_to_pixel(0, l_m), (40, 190, 230), 2)
    cv2.line(grid, physics.meters_to_pixel(physics.road_width_m, 0), physics.meters_to_pixel(physics.road_width_m, l_m), (40, 190, 230), 2)

    # Zone 1 <-> Zone 2 line
    cv2.line(grid, physics.meters_to_pixel(0, l_m * 0.5), physics.meters_to_pixel(physics.road_width_m, l_m * 0.5), (60, 195, 240), 1)

    blended = cv2.addWeighted(grid, 0.38, frame, 0.62, 0)
    for x0, x1, label in bounds:
        if label != "MEDIAN":
            px, py = physics.meters_to_pixel((x0 + x1) * 0.5, l_m * 0.93)
            cv2.putText(blended, label, (px - 10, py), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 230, 240), 1, cv2.LINE_AA)
    return blended


def draw_clean_label(img: np.ndarray, x1: int, y1: int, text: str, bg_color: Tuple[int, int, int]) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
    top = max(42, y1 - th - 8)
    cv2.rectangle(img, (x1, top), (x1 + tw + 8, top + th + 6), bg_color, -1)
    cv2.putText(img, text, (x1 + 4, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 248, 252), 1, cv2.LINE_AA)


def run_analysis(
    video_path: str,
    calib_path: str,
    weights: str,
    weather: str,
    max_seconds: float,
    show_live: bool,
) -> None:
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not os.path.exists(calib_path):
        raise FileNotFoundError(f"Missing {calib_path}. Run engine.calibrate_homography first.")

    with open(calib_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[ENGINE v2.1] Device: {device} | Weights: {weights} | 6-Lane Divided Highway")
    model = YOLO(weights)

    night_proc = NightVisionPreprocessor()
    physics = IRCPhysicsSSMEngine(
        src_pixels=cfg["src_pixels"],
        road_width_m=cfg["road_width_m"],
        road_length_m=cfg["road_length_m"],
        num_lanes=cfg.get("num_lanes", 6),
        median_width_m=cfg.get("median_width_m", 2.0),
        posted_speed_limit_kmh=cfg["posted_speed_limit_kmh"],
        heavy_vehicle_limit_kmh=cfg.get("heavy_vehicle_limit_kmh", 60.0),
        weather_mode=weather,
    )
    enforcer = CorridorEnforcementEngine(
        corridor_name=cfg["corridor_name"],
        homography_sha256=physics.homography_sha256,
        posted_limit_kmh=cfg["posted_speed_limit_kmh"],
        heavy_vehicle_limit_kmh=cfg.get("heavy_vehicle_limit_kmh", 60.0),
    )

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frames = int(min(total_frames, fps * max_seconds)) if max_seconds > 0 else total_frames

    os.makedirs("outputs/evidence", exist_ok=True)
    temp_mp4 = os.path.join("outputs", "temp_raw.mp4")
    final_mp4 = os.path.join("outputs", "annotated_ahmedabad_night.mp4")
    writer = cv2.VideoWriter(temp_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720))

    tracks: Dict[int, Dict] = {}
    pair_persistence: Dict[Tuple[int, int], int] = {}
    unique_pair_conflicts: Dict[Tuple[int, int], Dict] = {}
    heatmap_points: List[Dict] = []
    timeline_series: List[Dict] = []
    clarity_samples: List[float] = []
    cw_vy_samples: Dict[str, List[float]] = {"CW-A": [], "CW-B": []}

    frame_idx, t_start = 0, time.time()

    while frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (1280, 720))
        timestamp_s = frame_idx / fps
        enhanced, clarity = night_proc.enhance(frame)
        clarity_samples.append(clarity)

        results = model.track(
            enhanced,
            persist=True,
            tracker="bytetrack.yaml",
            classes=list(VEHICLE_CLASSES.keys()),
            conf=0.28,
            iou=0.50,
            device=device,
            verbose=False,
        )

        overlay = draw_commercial_overlay_grid(frame, physics)
        active_in_roi: List[Dict] = []

        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.cpu().numpy().astype(int)
            clss = results[0].boxes.cls.cpu().numpy().astype(int)
            confs = results[0].boxes.conf.cpu().numpy()

            for box, tid_raw, cls_id, conf in zip(boxes, ids, clss, confs):
                tid = int(tid_raw)
                x1, y1, x2, y2 = map(int, box)
                tire_px_x, tire_px_y = (x1 + x2) / 2.0, float(y2)
                cls_name = VEHICLE_CLASSES.get(int(cls_id), "vehicle")

                if not physics.is_inside_roi(tire_px_x, tire_px_y):
                    continue

                raw_xm, raw_ym = physics.pixel_to_meters(tire_px_x, tire_px_y)
                lane, carriageway = physics.get_lane_info(raw_xm)

                # Ignore detections sitting strictly on central divider concrete/plants
                if carriageway == "MEDIAN":
                    continue

                if tid not in tracks:
                    tracks[tid] = {
                        "id": tid,
                        "cls_name": cls_name,
                        "cls_votes": {cls_name: 1},
                        "filter": KinematicFilter2D(raw_xm, raw_ym, timestamp_s),
                        "lane": lane,
                        "carriageway": carriageway,
                        "stable_lane_buf": deque(maxlen=6),
                        "confirmed_lanes": [lane],
                        "ols_window": deque(maxlen=15),
                        "trail_px": deque(maxlen=16),
                        "t_all": [],
                        "x_all": [],
                        "y_all": [],
                        "speed_all": [],
                        "vy_all": [],
                        "zone1_speeds": [],
                        "zone2_speeds": [],
                        "confs": [],
                        "near_field_hits": 0,
                        "max_lat_vel": 0.0,
                        "min_ttc": 99.9,
                        "max_drac": 0.0,
                        "min_thw": 99.9,
                        "ssm_frames": 0,
                        "best_crop_area": 0,
                        "best_crop_img": None,
                        "last_ts": timestamp_s,
                        "last_xm": raw_xm,
                        "last_ym": raw_ym,
                    }

                st = tracks[tid]
                # Majority vote on vehicle class (stops flickering car <-> truck labels!)
                st["cls_votes"][cls_name] = st["cls_votes"].get(cls_name, 0) + 1
                voted_cls = max(st["cls_votes"], key=st["cls_votes"].get)
                st["cls_name"] = voted_cls

                # Filtered ground-plane kinematics
                fx, fy, fvx, fvy = st["filter"].update(raw_xm, raw_ym, timestamp_s)
                lane, carriageway = physics.get_lane_info(fx)
                if carriageway == "MEDIAN":
                    lane = st["lane"]
                    carriageway = st["carriageway"]
                else:
                    st["lane"], st["carriageway"] = lane, carriageway

                # Debounced lane-change detection (must stay in new lane >= 5 consecutive frames)
                st["stable_lane_buf"].append(lane)
                if len(st["stable_lane_buf"]) >= 5 and len(set(list(st["stable_lane_buf"])[-5:])) == 1:
                    if st["confirmed_lanes"][-1] != lane:
                        st["confirmed_lanes"].append(lane)

                st["ols_window"].append((timestamp_s, fx, fy))
                st["trail_px"].append((int(tire_px_x), int(tire_px_y)))
                st["t_all"].append(timestamp_s)
                st["x_all"].append(fx)
                st["y_all"].append(fy)
                st["confs"].append(float(conf))
                st["last_ts"], st["last_xm"], st["last_ym"] = timestamp_s, fx, fy

                if fy >= physics.road_length_m * 0.20:
                    st["near_field_hits"] += 1

                # OLS smoothed velocity (requires >= 8 frames & >= 0.28s window)
                vx_ms, vy_ms, speed_kmh = physics.compute_ols_velocity(list(st["ols_window"]))
                if len(st["ols_window"]) >= 8 and 8.0 <= speed_kmh <= 165.0:
                    st["speed_all"].append(speed_kmh)
                    st["vy_all"].append(vy_ms)
                    st["max_lat_vel"] = max(st["max_lat_vel"], abs(vx_ms))
                    if fy >= physics.road_length_m * 0.15:
                        cw_vy_samples[carriageway].append(vy_ms)
                    if fy < physics.road_length_m * 0.48:
                        st["zone1_speeds"].append(speed_kmh)
                    elif fy > physics.road_length_m * 0.52:
                        st["zone2_speeds"].append(speed_kmh)

                disp_speed = float(np.median(st["speed_all"][-7:])) if st["speed_all"] else 0.0
                class_limit = physics.get_speed_limit_for_class(voted_cls)
                trigger_spd = class_limit + physics.legal_tolerance_kmh

                # Save cleanest close-range crop for Inspector evidence thumbnail
                area = max(0, (x2 - x1) * (y2 - y1))
                if area > st["best_crop_area"] and area >= 1200:
                    pad = 12
                    cy1, cy2 = max(0, y1 - pad), min(720, y2 + pad)
                    cx1, cx2 = max(0, x1 - pad), min(1280, x2 + pad)
                    st["best_crop_area"] = area
                    st["best_crop_img"] = frame[cy1:cy2, cx1:cx2].copy()

                if len(st["ols_window"]) >= 8 and disp_speed >= 18.0:
                    active_in_roi.append({
                        "id": tid, "xm": fx, "ym": fy, "lane": lane, "carriageway": carriageway,
                        "vx_ms": vx_ms, "vy_ms": vy_ms, "speed_kmh": disp_speed,
                        "px": tire_px_x, "py": (y1 + y2) / 2.0, "cls_name": voted_cls,
                    })

                # Clean commercial color coding
                if disp_speed >= class_limit + 25.0:
                    box_col = (51, 54, 218)     # Crimson Red (HSIP)
                elif disp_speed > trigger_spd:
                    box_col = (34, 153, 210)    # Amber (Speed Violation)
                else:
                    box_col = (67, 160, 46)     # Matte Green (Compliant)

                # Draw sleek motion trail
                pts = list(st["trail_px"])
                for k in range(1, len(pts)):
                    cv2.line(overlay, pts[k - 1], pts[k], box_col, 1, cv2.LINE_AA)

                cv2.rectangle(overlay, (x1, y1), (x2, y2), box_col, 2)
                spd_str = f"{disp_speed:.0f} km/h" if disp_speed > 0 else "..."
                draw_clean_label(overlay, x1, y1, f"T{tid} {voted_cls[:3].upper()} {lane} | {spd_str}", box_col)

        # Evaluate inter-vehicle SSMs with >=3-frame temporal persistence!
        frame_conflicts = physics.compute_inter_vehicle_ssms(active_in_roi)
        active_pairs_now = set()

        for c in frame_conflicts:
            fid, lid = int(c["follower_id"]), int(c["leader_id"])
            pair_key = (fid, lid)
            active_pairs_now.add(pair_key)
            pair_persistence[pair_key] = pair_persistence.get(pair_key, 0) + 1

            # Only render & log once conflict persists for >= 3 consecutive frames (kills 1-frame noise!)
            if pair_persistence[pair_key] >= 3:
                cv2.line(overlay, c["p1"], c["p2"], (60, 70, 245), 2, cv2.LINE_AA)
                mid_px = (int((c["p1"][0] + c["p2"][0]) / 2), int((c["p1"][1] + c["p2"][1]) / 2))
                tag_txt = f"TTC {c['ttc_s']}s" if c["ttc_s"] < 90.0 else f"THW {c['thw_s']}s"
                draw_clean_label(overlay, mid_px[0] - 26, mid_px[1], tag_txt, (51, 54, 218))

                if fid in tracks:
                    tracks[fid]["min_ttc"] = min(tracks[fid]["min_ttc"], c["ttc_s"])
                    tracks[fid]["max_drac"] = max(tracks[fid]["max_drac"], c["drac_ms2"])
                    tracks[fid]["min_thw"] = min(tracks[fid]["min_thw"], c["thw_s"])
                    tracks[fid]["ssm_frames"] += 1

                prev = unique_pair_conflicts.get(pair_key)
                if prev is None or c["ttc_s"] < prev["ttc_s"] or c["thw_s"] < prev["thw_s"]:
                    unique_pair_conflicts[pair_key] = {
                        "timestamp_s": round(timestamp_s, 2), "follower_id": fid, "leader_id": lid,
                        "lane": c["lane"], "carriageway": c["carriageway"],
                        "ttc_s": float(c["ttc_s"]), "drac_ms2": float(c["drac_ms2"]), "thw_s": float(c["thw_s"]),
                        "gap_m": float(c["gap_m"]), "severity": c["severity"],
                        "x_m": float(c["mid_xm"]), "y_m": float(c["mid_ym"]),
                    }

        # Decay persistence for pairs not conflicting on this frame
        for pk in list(pair_persistence.keys()):
            if pk not in active_pairs_now:
                pair_persistence[pk] = max(0, pair_persistence[pk] - 1)

        # Clean ATMS Top Telemetry Bar
        cv2.rectangle(overlay, (0, 0), (1280, 36), (13, 17, 23), -1)
        hud = (
            f"ATMS 6-LANE NIGHT ANALYTICS  |  {cfg['corridor_name']}  |  "
            f"LMV:{cfg['posted_speed_limit_kmh']:.0f} HCV:{cfg.get('heavy_vehicle_limit_kmh', 60):.0f} (+6 tol)  |  "
            f"Clarity:{int(clarity*100)}%  |  Active:{len(active_in_roi)}  |  Verified SSMs:{len(unique_pair_conflicts)}  |  t={timestamp_s:.1f}s"
        )
        cv2.putText(overlay, hud, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 237, 243), 1, cv2.LINE_AA)
        writer.write(overlay)

        if frame_idx % max(1, int(fps)) == 0:
            spds = [v["speed_kmh"] for v in active_in_roi if v["speed_kmh"] > 10.0]
            persistent_now = sum(1 for pk in active_pairs_now if pair_persistence.get(pk, 0) >= 3)
            timeline_series.append({
                "t_s": round(timestamp_s, 1),
                "active_vehicles": len(active_in_roi),
                "avg_speed_kmh": round(float(np.mean(spds)), 1) if spds else 0.0,
                "ssm_conflicts": persistent_now,
                "clarity": round(clarity, 3),
            })

        if show_live:
            cv2.imshow("ATMS 6-Lane Night Corridor (Q to stop)", overlay)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_idx += 1
        if frame_idx % 120 == 0:
            print(f"  Processed {frame_idx}/{max_frames} frames ({frame_idx/max(time.time()-t_start,0.1):.1f} FPS)...")

    cap.release()
    writer.release()
    if show_live:
        cv2.destroyAllWindows()

    print("[ENGINE v2.1] Re-encoding H.264 stream...")
    reencode_browser_h264(temp_mp4, final_mp4)

    # Dominant travel direction per carriageway (only from reliable fast tracks)
    dominant_sign = {}
    for cw in ("CW-A", "CW-B"):
        dominant_sign[cw] = 1.0 if (np.median(cw_vy_samples[cw]) if cw_vy_samples[cw] else 1.0) >= 0 else -1.0

    ssm_conflict_log = sorted(unique_pair_conflicts.values(), key=lambda x: x["timestamp_s"])
    for c in ssm_conflict_log:
        heatmap_points.append({"x": c["x_m"], "y": c["y_m"], "type": c["severity"], "lane": c["lane"]})

    avg_clarity = round(float(np.mean(clarity_samples)), 3) if clarity_samples else 0.78
    events, lane_counts = [], {f"L{i}": 0 for i in range(1, cfg.get("num_lanes", 6) + 1)}

    for tid, st in tracks.items():
        # Require at least 12 tracked frames AND >= 6m total travel to eliminate ghost detections
        if len(st["x_all"]) < 12 or not st["speed_all"]:
            continue
        travel_m = math.hypot(st["x_all"][-1] - st["x_all"][0], st["y_all"][-1] - st["y_all"][0])
        if travel_m < 6.0:
            continue

        lane_counts[st["lane"]] = lane_counts.get(st["lane"], 0) + 1

        # Sustained 85th-percentile speed (physically robust against single-frame outliers!)
        sustained_speed = float(np.percentile(st["speed_all"], 85))
        z1_spd = float(np.median(st["zone1_speeds"])) if len(st["zone1_speeds"]) >= 3 else sustained_speed
        z2_spd = float(np.median(st["zone2_speeds"])) if len(st["zone2_speeds"]) >= 3 else None

        weave = physics.compute_weaving_metrics(st["t_all"], st["x_all"])
        near_ratio = st["near_field_hits"] / max(1, len(st["x_all"]))
        med_vy = float(np.median(st["vy_all"])) if st["vy_all"] else 0.0

        # Strict wrong-way check: >=12 frames, >=8m displacement against dominant carriageway flow, >=15 km/h
        dy_total = st["y_all"][-1] - st["y_all"][0]
        wrong_way = (
            len(st["vy_all"]) >= 12
            and abs(dy_total) >= 8.0
            and abs(med_vy) >= 4.2
            and (med_vy * dominant_sign.get(st["carriageway"], 1.0) < 0)
        )

        # Save cropped evidence thumbnail for non-compliant tracks (keeps package light)
        snap_rel = None
        ev_preview_tier = None
        ev = enforcer.evaluate_vehicle(
            track_id=int(tid), cls_name=st["cls_name"], lane=st["lane"], carriageway=st["carriageway"],
            timestamp_s=st["last_ts"], zone1_speed=z1_spd, zone2_speed=z2_spd, sustained_speed=sustained_speed,
            detrended_sdlp_m=weave["detrended_sdlp_m"], raw_sdlp_m=weave["raw_sdlp_m"],
            lateral_reversals=weave["reversals"], is_true_weaving=weave["is_true_weaving"],
            max_lat_vel_ms=st["max_lat_vel"], lane_changes=max(0, len(st["confirmed_lanes"]) - 1),
            min_ttc_s=st["min_ttc"], max_drac_ms2=st["max_drac"], min_thw_s=st["min_thw"],
            ssm_conflict_frames=st["ssm_frames"], wrong_way=wrong_way,
            mean_yolo_conf=float(np.mean(st["confs"])) if st["confs"] else 0.5,
            night_clarity=avg_clarity, track_frames=len(st["x_all"]), near_field_ratio=near_ratio,
            xm=st["last_xm"], ym=st["last_ym"],
            ssd_dry_m=physics.compute_irc73_ssd(sustained_speed, 0.35),
            ssd_wet_m=physics.compute_irc73_ssd(sustained_speed, 0.18),
        )

        if ev["tier"] != "COMPLIANT" and st["best_crop_img"] is not None and st["best_crop_img"].size > 0:
            snap_name = f"T{int(tid):03d}.jpg"
            cv2.imwrite(os.path.join("outputs", "evidence", snap_name), st["best_crop_img"], [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            ev["snapshot_file"] = f"outputs/evidence/{snap_name}"

        events.append(ev)
        if ev["tier"] in ("LEVEL_3_HSIP_PATROL", "LEVEL_2_ECHALLAN", "TIER_B_ANALYTICS_ONLY"):
            heatmap_points.append({"x": float(st["last_xm"]), "y": float(st["last_ym"]), "type": ev["tier"], "lane": st["lane"]})

    priority = {"LEVEL_3_HSIP_PATROL": 0, "LEVEL_2_ECHALLAN": 1, "TIER_B_ANALYTICS_ONLY": 2, "LEVEL_1_RECTIFIED": 3, "COMPLIANT": 4}
    events.sort(key=lambda e: (priority.get(e["tier"], 9), -e["risk_score"], e["timestamp_s"]))
    tier_counts = {k: sum(1 for e in events if e["tier"] == k) for k in priority}

    report = {
        "meta": {
            "source_mode": "REAL_CORRIDOR_FEED",
            "engine_version": "v2.1-physics-refined",
            "corridor_name": cfg["corridor_name"],
            "camera_device_id": enforcer.camera_device_id,
            "homography_sha256": physics.homography_sha256,
            "video_file": "outputs/annotated_ahmedabad_night.mp4",
            "duration_s": round(frame_idx / fps, 1),
            "fps": round(fps, 1),
            "frames_processed": frame_idx,
            "num_lanes": cfg.get("num_lanes", 6),
            "road_width_m": cfg["road_width_m"],
            "median_width_m": cfg.get("median_width_m", 2.0),
            "road_length_m": cfg["road_length_m"],
            "posted_speed_limit_kmh": cfg["posted_speed_limit_kmh"],
            "heavy_vehicle_limit_kmh": cfg.get("heavy_vehicle_limit_kmh", 60.0),
            "legal_tolerance_kmh": physics.legal_tolerance_kmh,
            "avg_night_clarity": avg_clarity,
            "processing_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU Edge Inference (GPU/Jetson Ready)",
            "irc73_ssd_dry_m": physics.compute_irc73_ssd(cfg["posted_speed_limit_kmh"], 0.35),
            "irc73_ssd_wet_m": physics.compute_irc73_ssd(cfg["posted_speed_limit_kmh"], 0.18),
            "irc73_wet_advisory_kmh": round(cfg["posted_speed_limit_kmh"] * 0.70, 0),
        },
        "summary": {
            "total_tracked_vehicles": len(events),
            "lane_distribution": lane_counts,
            "total_ssm_conflicts": len(ssm_conflict_log),
            "tier_counts": tier_counts,
            "total_demerit_points": sum(e["demerit_points"] for e in events),
            "total_fines_inr": sum(e["fine_inr"] for e in events),
            "patrol_dispatches": sum(1 for e in events if e["patrol_dispatch"] is not None),
            "fleet_alerts": sum(1 for e in events if e["fleet_alert"] is not None),
        },
        "events": events,
        "ssm_conflicts": ssm_conflict_log,
        "heatmap_points": heatmap_points,
        "timeline": timeline_series,
    }

    jd = lambda o: o.item() if hasattr(o, "item") else str(o)
    with open(os.path.join("outputs", "telemetry_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=jd)
    with open(os.path.join("outputs", "telemetry_data.js"), "w", encoding="utf-8") as f:
        f.write("window.REAL_TELEMETRY_DATA = ")
        json.dump(report, f, default=jd)
        f.write(";\n")

    print("\n================ v2.1 6-LANE ANALYSIS COMPLETE ================")
    print(f"Annotated Video       : {final_mp4}")
    print(f"Tracked Vehicles      : {len(events)} | Per-Lane: {lane_counts}")
    print(f"Persistent SSM Events : {len(ssm_conflict_log)}")
    print(f"Enforcement Breakdown : {tier_counts}")
    print(f"Evidence Crops Saved  : outputs/evidence/")
    print("===============================================================\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--calib", default="config/calibration.json")
    p.add_argument("--weights", default="yolov8n.pt")
    p.add_argument("--weather", choices=["DRY", "MONSOON"], default="DRY")
    p.add_argument("--max-sec", type=float, default=45.0)
    p.add_argument("--live", action="store_true")
    a = p.parse_args()
    run_analysis(a.video, a.calib, a.weights, a.weather, a.max_sec, a.live)
