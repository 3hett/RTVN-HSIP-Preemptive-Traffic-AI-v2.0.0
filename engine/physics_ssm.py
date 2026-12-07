"""
Production 6-Lane Divided Highway Kinematics & Surrogate Safety Measure (SSM) Engine (v2.1)
Core Engineering Fixes:
1. True 6-Lane Divided Geometry: CW-A (L1-L3: 0..10.5m) | Central Median (10.5..12.5m) | CW-B (L4-L6: 12.5..23.0m)
2. 2D Alpha-Beta Kinematic Filter + OLS Regression Velocity (eliminates far-field pixel-jitter speed spikes)
3. Detrended Residual SDLP + Lateral Oscillation Count (distinguishes smooth legal lane changes from true DUI weaving)
4. Class-Specific Physical Lengths (Bike 2.1m, Car 4.3m, Truck 9.0m, Bus 10.5m) & Direction-Aware Bumper Gap
5. Temporally Persistent Inter-Vehicle SSMs: TTC, DRAC, Time Headway (THW), Aggressive Cut-In & IRC:73 Wet/Dry SSD
"""

import hashlib
import json
import math
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


VEHICLE_LENGTH_M = {
    "motorcycle": 2.1,
    "car": 4.3,
    "truck": 9.0,
    "bus": 10.5,
    "vehicle": 4.3,
}

VEHICLE_WIDTH_M = {
    "motorcycle": 0.8,
    "car": 1.85,
    "truck": 2.45,
    "bus": 2.50,
    "vehicle": 1.85,
}


class KinematicFilter2D:
    """
    Lightweight 2D Constant-Velocity Alpha-Beta Filter in ground-plane meters.
    Rejects single-frame YOLO bounding-box jitter and clamps non-physical teleportation.
    """

    def __init__(self, x0: float, y0: float, t0: float, alpha: float = 0.42, beta: float = 0.14):
        self.x = float(x0)
        self.y = float(y0)
        self.vx = 0.0
        self.vy = 0.0
        self.t = float(t0)
        self.alpha = alpha
        self.beta = beta
        self.updates = 1

    def update(self, meas_x: float, meas_y: float, t_now: float) -> Tuple[float, float, float, float]:
        dt = float(t_now - self.t)
        if dt <= 1e-4:
            return self.x, self.y, self.vx, self.vy

        # Predict step
        pred_x = self.x + self.vx * dt
        pred_y = self.y + self.vy * dt

        # Residual with physical jump guard (max 50 m/s = 180 km/h)
        rx = float(meas_x) - pred_x
        ry = float(meas_y) - pred_y
        max_step = max(2.8, 50.0 * dt)
        r_mag = math.hypot(rx, ry)
        if r_mag > max_step and self.updates >= 4:
            scale = max_step / r_mag
            rx *= scale
            ry *= scale

        # Adaptive gain: slightly faster convergence on first 5 frames
        a = 0.65 if self.updates < 5 else self.alpha
        b = 0.25 if self.updates < 5 else self.beta

        self.x = pred_x + a * rx
        self.y = pred_y + a * ry
        new_vx = self.vx + (b / dt) * rx
        new_vy = self.vy + (b / dt) * ry

        # Physical acceleration clamp (<= 9.5 m/s^2 longitudinal, <= 6.0 m/s^2 lateral)
        if self.updates >= 4:
            dvx = np.clip(new_vx - self.vx, -6.0 * dt, 6.0 * dt)
            dvy = np.clip(new_vy - self.vy, -9.5 * dt, 9.5 * dt)
            self.vx += float(dvx)
            self.vy += float(dvy)
        else:
            self.vx = float(np.clip(new_vx, -12.0, 12.0))
            self.vy = float(np.clip(new_vy, -48.0, 48.0))

        self.t = float(t_now)
        self.updates += 1
        return self.x, self.y, self.vx, self.vy


class IRCPhysicsSSMEngine:
    def __init__(
        self,
        src_pixels: List[List[float]],
        road_width_m: float = 23.0,
        road_length_m: float = 60.0,
        num_lanes: int = 6,
        median_width_m: float = 2.0,
        posted_speed_limit_kmh: float = 70.0,
        heavy_vehicle_limit_kmh: float = 60.0,
        weather_mode: str = "DRY",
    ):
        self.src_poly = np.array(src_pixels, dtype=np.float32)
        self.road_width_m = float(road_width_m)
        self.road_length_m = float(road_length_m)
        self.num_lanes = int(num_lanes)
        self.median_width_m = float(median_width_m) if self.num_lanes >= 4 else 0.0
        self.lane_width_m = (self.road_width_m - self.median_width_m) / max(1, self.num_lanes)
        self.posted_speed_limit_kmh = float(posted_speed_limit_kmh)
        self.heavy_vehicle_limit_kmh = float(heavy_vehicle_limit_kmh)
        self.reaction_time_s = 2.5
        self.legal_tolerance_kmh = 6.0

        dst_meters = np.array(
            [
                [0.0, 0.0],
                [self.road_width_m, 0.0],
                [self.road_width_m, self.road_length_m],
                [0.0, self.road_length_m],
            ],
            dtype=np.float32,
        )
        self.H = cv2.getPerspectiveTransform(self.src_poly, dst_meters)
        self.H_inv = np.linalg.inv(self.H)
        self.homography_sha256 = hashlib.sha256(
            json.dumps(self.H.tolist(), separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        self.set_weather_mode(weather_mode)

    def set_weather_mode(self, mode: str) -> None:
        self.weather_mode = mode.upper()
        if self.weather_mode == "MONSOON":
            self.friction_f = 0.18
            self.advisory_speed_limit_kmh = round(self.posted_speed_limit_kmh * 0.70, 0)
        else:
            self.friction_f = 0.35
            self.advisory_speed_limit_kmh = self.posted_speed_limit_kmh

    def get_speed_limit_for_class(self, cls_name: str) -> float:
        if cls_name in ("bus", "truck"):
            return min(self.posted_speed_limit_kmh, self.heavy_vehicle_limit_kmh)
        return self.posted_speed_limit_kmh

    @property
    def enforcement_trigger_kmh(self) -> float:
        return self.posted_speed_limit_kmh + self.legal_tolerance_kmh

    def is_inside_roi(self, px_x: float, px_y: float) -> bool:
        return cv2.pointPolygonTest(self.src_poly, (float(px_x), float(px_y)), False) >= 0

    def pixel_to_meters(self, px_x: float, px_y: float) -> Tuple[float, float]:
        pt = np.array([[[px_x, px_y]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, self.H)
        return float(mapped[0][0][0]), float(mapped[0][0][1])

    def meters_to_pixel(self, xm: float, ym: float) -> Tuple[int, int]:
        pt = np.array([[[xm, ym]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, self.H_inv)
        return int(round(mapped[0][0][0])), int(round(mapped[0][0][1]))

    def get_lane_boundaries_m(self) -> List[Tuple[float, float, str]]:
        """Returns exact (x_start_m, x_end_m, label) for L1..L3, MEDIAN, L4..L6."""
        half = self.num_lanes // 2
        lw = self.lane_width_m
        bounds: List[Tuple[float, float, str]] = []
        cursor = 0.0
        for i in range(half):
            bounds.append((cursor, cursor + lw, f"L{i+1}"))
            cursor += lw
        if self.median_width_m > 0:
            bounds.append((cursor, cursor + self.median_width_m, "MEDIAN"))
            cursor += self.median_width_m
        for i in range(half, self.num_lanes):
            bounds.append((cursor, cursor + lw, f"L{i+1}"))
            cursor += lw
        return bounds

    def get_lane_info(self, xm: float) -> Tuple[str, str]:
        """Maps lateral coordinate X to exact lane (L1-L3 CW-A | MEDIAN | L4-L6 CW-B)."""
        half = self.num_lanes // 2
        cw_a_width = half * self.lane_width_m
        med_end = cw_a_width + self.median_width_m

        if xm < 0.0:
            return "L1", "CW-A"
        if xm < cw_a_width:
            idx = min(half, int(xm / max(0.5, self.lane_width_m)) + 1)
            return f"L{idx}", "CW-A"
        if self.median_width_m > 0 and xm < med_end:
            return "MEDIAN", "MEDIAN"
        rel_b = max(0.0, xm - med_end)
        idx = half + min(self.num_lanes - half, int(rel_b / max(0.5, self.lane_width_m)) + 1)
        return f"L{idx}", "CW-B"

    def compute_irc73_ssd(self, speed_kmh: float, friction_override: Optional[float] = None) -> float:
        f = friction_override if friction_override is not None else self.friction_f
        v = max(0.0, float(speed_kmh))
        return round(0.278 * v * self.reaction_time_s + (v ** 2) / (254.0 * max(0.08, f)), 2)

    @staticmethod
    def compute_ols_velocity(history: List[Tuple[float, float, float]]) -> Tuple[float, float, float]:
        """
        Computes noise-resistant (vx_ms, vy_ms, speed_kmh) using Ordinary Least Squares linear regression
        over recent ground-plane coordinates [(t, x, y), ...]. Far more accurate than 2-point differencing.
        """
        if len(history) < 6:
            return 0.0, 0.0, 0.0
        arr = np.array(history, dtype=np.float64)
        t = arr[:, 0] - arr[0, 0]
        if t[-1] < 0.25:
            return 0.0, 0.0, 0.0
        t_mean = np.mean(t)
        denom = float(np.sum((t - t_mean) ** 2))
        if denom < 1e-6:
            return 0.0, 0.0, 0.0
        vx = float(np.sum((t - t_mean) * (arr[:, 1] - np.mean(arr[:, 1]))) / denom)
        vy = float(np.sum((t - t_mean) * (arr[:, 2] - np.mean(arr[:, 2]))) / denom)
        speed_kmh = math.hypot(vx, vy) * 3.6
        return vx, vy, speed_kmh

    @staticmethod
    def compute_weaving_metrics(t_history: List[float], x_history_m: List[float]) -> Dict[str, float]:
        """
        Distinguishes TRUE erratic/DUI weaving from a smooth legal lane change:
        - raw_sdlp_m: standard lateral spread
        - detrended_sdlp_m: lateral deviation around the linear path x(t) = a*t + b
          (A smooth lane change has high raw_sdlp but LOW detrended_sdlp!)
        - reversals: number of meaningful left<->right lateral direction reversals
        - is_true_weaving: True ONLY when vehicle oscillates erratically, not on a single clean lane change.
        """
        n = len(x_history_m)
        if n < 10:
            return {"raw_sdlp_m": 0.0, "detrended_sdlp_m": 0.0, "reversals": 0, "is_true_weaving": False}

        t = np.array(t_history, dtype=np.float64)
        t = t - t[0]
        x = np.array(x_history_m, dtype=np.float64)
        raw_sdlp = float(np.std(x, ddof=1))

        if t[-1] < 0.5:
            return {"raw_sdlp_m": round(raw_sdlp, 3), "detrended_sdlp_m": 0.0, "reversals": 0, "is_true_weaving": False}

        # Fit linear trajectory x_hat = slope * t + intercept
        slope, intercept = np.polyfit(t, x, 1)
        residuals = x - (slope * t + intercept)
        detrended_sdlp = float(np.std(residuals, ddof=1))

        # Count real lateral reversals using 0.35m hysteresis to ignore tiny pixel jitter
        reversals = 0
        last_dir = 0
        anchor_x = x[0]
        for val in x[1:]:
            diff = val - anchor_x
            if abs(diff) >= 0.42:
                cur_dir = 1 if diff > 0 else -1
                if last_dir != 0 and cur_dir != last_dir:
                    reversals += 1
                last_dir = cur_dir
                anchor_x = val

        # True erratic weaving requires BOTH significant residual oscillation AND >=1 reversal (or very large residual)
        is_weaving = (detrended_sdlp >= 0.38 and reversals >= 1) or (detrended_sdlp >= 0.52 and n >= 16)
        return {
            "raw_sdlp_m": round(raw_sdlp, 3),
            "detrended_sdlp_m": round(detrended_sdlp, 3),
            "reversals": int(reversals),
            "is_true_weaving": bool(is_weaving),
        }

    @staticmethod
    def compute_inter_vehicle_ssms(active_vehicles: List[Dict]) -> List[Dict]:
        """
        Computes physically accurate inter-vehicle SSMs across all 6 lanes:
        - Uses class-specific vehicle lengths (Bike 2.1m, Car 4.3m, Truck 9.0m, Bus 10.5m)
        - Direction-aware bumper gap based on camera bottom-edge anchor (y2)
        - Evaluates TTC (<2.0s), DRAC (>3.4 m/s2), Time Headway THW (<0.75s at >=40 km/h), and Aggressive Cut-Ins
        """
        conflicts: List[Dict] = []
        n = len(active_vehicles)

        for i in range(n):
            for j in range(i + 1, n):
                a, b = active_vehicles[i], active_vehicles[j]
                if a["carriageway"] != b["carriageway"] or a["carriageway"] == "MEDIAN":
                    continue
                # Must move in the same longitudinal direction with meaningful velocity
                if a["vy_ms"] * b["vy_ms"] <= 1.0:
                    continue

                w_tol = 0.5 * (VEHICLE_WIDTH_M.get(a["cls_name"], 1.85) + VEHICLE_WIDTH_M.get(b["cls_name"], 1.85)) + 0.35
                dx = abs(a["xm"] - b["xm"])
                if dx > w_tol + 0.5:
                    continue

                moving_toward_cam = a["vy_ms"] > 0
                if moving_toward_cam:
                    leader, follower = (a, b) if a["ym"] > b["ym"] else (b, a)
                    # Moving toward camera: bottom edge y2 is near front bumper -> subtract leader's full length
                    occ_len = VEHICLE_LENGTH_M.get(leader["cls_name"], 4.3)
                else:
                    leader, follower = (a, b) if a["ym"] < b["ym"] else (b, a)
                    # Moving away from camera: bottom edge y2 is near rear bumper -> subtract follower's full length
                    occ_len = VEHICLE_LENGTH_M.get(follower["cls_name"], 4.3)

                v_fol = abs(follower["vy_ms"])
                v_lead = abs(leader["vy_ms"])
                center_dist = abs(leader["ym"] - follower["ym"])
                bumper_gap = center_dist - occ_len

                # Reject overlapping/occluded bounding-box artifacts (< 0.4m) and distant pairs (> 38m)
                if bumper_gap < 0.4 or bumper_gap > 38.0 or v_fol < 6.0:
                    continue

                rel_v = v_fol - v_lead
                thw = round(bumper_gap / max(1.0, v_fol), 2)
                ttc = round(bumper_gap / rel_v, 2) if rel_v > 1.4 else 99.9
                drac = round((rel_v ** 2) / (2.0 * bumper_gap), 2) if rel_v > 1.4 else 0.0

                same_lane_overlap = dx <= w_tol
                is_closing = same_lane_overlap and (ttc < 2.0 or drac > 3.4)
                is_tailgate = same_lane_overlap and (thw < 0.75) and (follower["speed_kmh"] >= 40.0)
                is_cut_in = (
                    (bumper_gap < 9.0)
                    and (dx <= w_tol + 0.4)
                    and (max(abs(follower["vx_ms"]), abs(leader["vx_ms"])) >= 1.65)
                    and (follower["speed_kmh"] >= 35.0)
                )

                if is_closing or is_tailgate or is_cut_in:
                    if ttc < 1.2 or drac > 5.0 or thw < 0.45:
                        severity = "CRITICAL_NEAR_MISS"
                    elif is_cut_in:
                        severity = "AGGRESSIVE_CUT_IN"
                    else:
                        severity = "SSM_CONFLICT"

                    conflicts.append({
                        "follower_id": follower["id"],
                        "leader_id": leader["id"],
                        "follower_cls": follower["cls_name"],
                        "leader_cls": leader["cls_name"],
                        "lane": follower["lane"],
                        "carriageway": follower["carriageway"],
                        "ttc_s": ttc,
                        "drac_ms2": drac,
                        "thw_s": thw,
                        "gap_m": round(bumper_gap, 1),
                        "severity": severity,
                        "mid_xm": round((follower["xm"] + leader["xm"]) / 2.0, 2),
                        "mid_ym": round((follower["ym"] + leader["ym"]) / 2.0, 2),
                        "p1": (int(follower["px"]), int(follower["py"])),
                        "p2": (int(leader["px"]), int(leader["py"])),
                    })

        return conflicts
