"""
Interactive 6-Lane Divided Highway Homography Calibrator (v2.1)
Draws exact L1-L3 (Carriageway A) | Central Median (2.0m) | L4-L6 (Carriageway B)
plus Zone 1 / Zone 2 split so you can verify exact alignment on your Ahmedabad footage before saving.
"""

import argparse
import json
import os
import cv2
import numpy as np

clicked_points = []
display_frame = None
clean_frame = None
ARGS = None
WIN = "6-Lane Divided Calibration: 1:Far-L1 -> 2:Far-L6 -> 3:Near-L6 -> 4:Near-L1 | ENTER Save | R Reset"


def draw_lane_preview(img, pts, width_m, length_m, num_lanes, median_m):
    src = np.array(pts, dtype=np.float32)
    dst = np.array([[0.0, 0.0], [width_m, 0.0], [width_m, length_m], [0.0, length_m]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    H_inv = np.linalg.inv(H)

    def m2p(xm, ym):
        p = cv2.perspectiveTransform(np.array([[[xm, ym]]], dtype=np.float32), H_inv)
        return int(round(p[0][0][0])), int(round(p[0][0][1]))

    half = num_lanes // 2
    lw = (width_m - median_m) / max(1, num_lanes)

    # Shade central median clearly in amber
    med_x1 = half * lw
    med_x2 = med_x1 + median_m
    med_poly = np.array([m2p(med_x1, 0), m2p(med_x2, 0), m2p(med_x2, length_m), m2p(med_x1, length_m)], dtype=np.int32)
    overlay = img.copy()
    cv2.fillPoly(overlay, [med_poly], (25, 110, 210))
    cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)

    # Draw CW-A lanes (L1..L3)
    for i in range(half + 1):
        xm = i * lw
        col = (0, 215, 255) if i == 0 else ((30, 145, 255) if i == half else (140, 220, 150))
        thick = 2 if i in (0, half) else 1
        cv2.line(img, m2p(xm, 0), m2p(xm, length_m), col, thick)
        if i < half:
            px, py = m2p((i + 0.5) * lw, length_m * 0.85)
            cv2.putText(img, f"L{i+1}", (px - 12, py), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

    # Draw CW-B lanes (L4..L6)
    for i in range(half + 1):
        xm = med_x2 + i * lw
        col = (0, 215, 255) if i == half else ((30, 145, 255) if i == 0 else (140, 220, 150))
        thick = 2 if i in (0, half) else 1
        cv2.line(img, m2p(xm, 0), m2p(xm, length_m), col, thick)
        if i < half:
            px, py = m2p(med_x2 + (i + 0.5) * lw, length_m * 0.85)
            cv2.putText(img, f"L{half+i+1}", (px - 12, py), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

    # Zone 1 <-> Zone 2 split
    cv2.line(img, m2p(0, length_m * 0.5), m2p(width_m, length_m * 0.5), (0, 200, 255), 2)
    cv2.rectangle(img, (0, 0), (1280, 46), (20, 110, 50), -1)
    cv2.putText(
        img,
        "CHECK: ORANGE BAND = MEDIAN | L1-L3 LEFT | L4-L6 RIGHT -> [ENTER] SAVE | [R] RE-CLICK",
        (18, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.64,
        (255, 255, 255),
        2,
    )


def mouse_callback(event, x, y, flags, param):
    global clicked_points, display_frame
    if event == cv2.EVENT_LBUTTONDOWN and len(clicked_points) < 4:
        clicked_points.append([float(x), float(y)])
        print(f"  Corner {len(clicked_points)}/4 at ({x}, {y})")
        cv2.circle(display_frame, (x, y), 6, (0, 255, 255), -1)
        labels = ["1:Far-L1", "2:Far-L6", "3:Near-L6", "4:Near-L1"]
        cv2.putText(display_frame, labels[len(clicked_points) - 1], (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        if len(clicked_points) > 1:
            cv2.line(display_frame, tuple(map(int, clicked_points[-2])),
                     tuple(map(int, clicked_points[-1])), (0, 255, 0), 2)
        if len(clicked_points) == 4:
            cv2.line(display_frame, tuple(map(int, clicked_points[3])),
                     tuple(map(int, clicked_points[0])), (0, 255, 0), 2)
            draw_lane_preview(display_frame, clicked_points, ARGS.width_m, ARGS.length_m, ARGS.lanes, ARGS.median_m)
        cv2.imshow(WIN, display_frame)


def main():
    global clicked_points, display_frame, clean_frame, ARGS
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--width-m", type=float, default=23.0, help="Full 6-lane span incl. median (6*3.5 + 2.0 = 23.0m)")
    parser.add_argument("--median-m", type=float, default=2.0, help="Central divider/median width in meters")
    parser.add_argument("--length-m", type=float, default=60.0, help="Visible straight road span length in meters")
    parser.add_argument("--lanes", type=int, default=6)
    parser.add_argument("--limit", type=float, default=70.0, help="LMV speed limit km/h")
    parser.add_argument("--heavy-limit", type=float, default=60.0, help="Bus/Truck speed limit km/h")
    parser.add_argument("--corridor", default="Ahmedabad 6-Lane Highway Corridor (Night)")
    parser.add_argument("--out", default="config/calibration.json")
    ARGS = parser.parse_args()

    cap = cv2.VideoCapture(ARGS.video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {ARGS.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(fps * 2))
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError("Failed to read video frame.")

    frame = cv2.resize(frame, (1280, 720))
    clean_frame, display_frame = frame.copy(), frame.copy()
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1152, 648)
    cv2.setMouseCallback(WIN, mouse_callback)
    cv2.imshow(WIN, display_frame)

    print("\n=== 6-LANE DIVIDED HIGHWAY CALIBRATION (v2.1) ===")
    print("Click 4 OUTER asphalt corners covering ALL 6 lanes + central divider:")
    print("  1: Far-Left (outer edge of L1)")
    print("  2: Far-Right (outer edge of L6)")
    print("  3: Near-Right (outer edge of L6)")
    print("  4: Near-Left (outer edge of L1)")
    print("Confirm the ORANGE band sits on the central divider, then press ENTER.\n")

    while True:
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("r"), ord("R")):
            clicked_points = []
            display_frame = clean_frame.copy()
            cv2.imshow(WIN, display_frame)
            print("  Reset points.")
        elif key in (ord("s"), ord("S"), 13, 32):
            if len(clicked_points) != 4:
                print(f"  Click all 4 corners first ({len(clicked_points)}/4).")
                continue
            os.makedirs(os.path.dirname(ARGS.out), exist_ok=True)
            cfg = {
                "corridor_name": ARGS.corridor,
                "frame_width": 1280,
                "frame_height": 720,
                "src_pixels": clicked_points,
                "road_width_m": ARGS.width_m,
                "median_width_m": ARGS.median_m,
                "road_length_m": ARGS.length_m,
                "num_lanes": ARGS.lanes,
                "posted_speed_limit_kmh": ARGS.limit,
                "heavy_vehicle_limit_kmh": ARGS.heavy_limit,
            }
            with open(ARGS.out, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2)
            print(f"[SAVED] 6-lane divided calibration written to {ARGS.out}")
            break
        elif key in (ord("q"), ord("Q"), 27):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
