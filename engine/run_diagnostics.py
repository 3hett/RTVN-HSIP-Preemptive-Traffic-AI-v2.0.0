"""
v2.1 Physics Stress-Test & Diagnostic Suite (No Video Required)
Verifies:
1. Divided 6-Lane + Central Median geometry (L1-L3 | MEDIAN | L4-L6)
2. Smooth Legal Lane Change (NOT flagged as DUI weave!) vs. True Oscillating Weave (flagged!)
3. Alpha-Beta Filter + OLS Speed stability under +/- 0.8m jitter spikes
4. Class-Length-Aware Inter-Vehicle SSMs (Bus 10.5m vs Car 4.3m)
5. Class-Specific Speed Limits (Truck 60 km/h vs Car 70 km/h) & BSA 2023 Certificate Bundle
"""

import numpy as np
from engine.physics_ssm import IRCPhysicsSSMEngine, KinematicFilter2D
from engine.enforcement_core import CorridorEnforcementEngine


def main() -> None:
    poly = [[320.0, 150.0], [960.0, 150.0], [1220.0, 700.0], [60.0, 700.0]]
    physics = IRCPhysicsSSMEngine(src_pixels=poly, road_width_m=23.0, median_width_m=2.0, road_length_m=60.0, num_lanes=6, posted_speed_limit_kmh=70.0, heavy_vehicle_limit_kmh=60.0)
    enforcer = CorridorEnforcementEngine(homography_sha256=physics.homography_sha256, posted_limit_kmh=70.0, heavy_vehicle_limit_kmh=60.0)

    # Test 1: Divided 6-lane + median mapping
    assert physics.get_lane_info(1.5) == ("L1", "CW-A")
    assert physics.get_lane_info(11.5) == ("MEDIAN", "MEDIAN")
    assert physics.get_lane_info(14.0) == ("L4", "CW-B")
    assert physics.get_lane_info(21.5) == ("L6", "CW-B")
    print("[PASS] 1. 6-Lane Divided Highway + Central Median Geometry verified.")

    # Test 2: Smooth legal lane change MUST NOT trigger DUI weave; true oscillation MUST trigger!
    t = list(np.linspace(0, 2.0, 24))
    smooth_change_x = list(np.linspace(2.0, 5.5, 24))
    smooth_res = physics.compute_weaving_metrics(t, smooth_change_x)
    assert smooth_res["is_true_weaving"] is False, f"False weave alarm on smooth change: {smooth_res}"

    weave_x = [3.5 + 1.05 * np.sin(2 * np.pi * ti) for ti in t]
    weave_res = physics.compute_weaving_metrics(t, weave_x)
    assert weave_res["is_true_weaving"] is True, f"Missed true weave: {weave_res}"
    print(f"[PASS] 2. Weaving Discrimination verified (Smooth detrended={smooth_res['detrended_sdlp_m']}m vs Weave={weave_res['detrended_sdlp_m']}m, {weave_res['reversals']} rev).")

    # Test 3: Alpha-Beta + OLS velocity accuracy on 72 km/h (20 m/s) car with noisy jitter
    kf = KinematicFilter2D(5.0, 0.0, 0.0)
    hist = []
    rng = np.random.default_rng(42)
    for k in range(1, 21):
        tk = k / 30.0
        noisy_y = 20.0 * tk + float(rng.normal(0, 0.25))
        fx, fy, _, _ = kf.update(5.0, noisy_y, tk)
        hist.append((tk, fx, fy))
    _, _, est_kmh = physics.compute_ols_velocity(hist[-15:])
    assert abs(est_kmh - 72.0) < 4.5, f"OLS speed error too high: {est_kmh:.1f} km/h"
    print(f"[PASS] 3. Filtered OLS Speed Accuracy verified (True: 72.0 km/h | Measured: {est_kmh:.1f} km/h).")

    # Test 4: Class-length-aware SSM (car approaching 10.5m bus)
    vehicles = [
        {"id": 14, "xm": 5.2, "ym": 18.0, "lane": "L2", "carriageway": "CW-A", "vx_ms": 0.0, "vy_ms": 25.0, "speed_kmh": 90.0, "px": 500, "py": 420, "cls_name": "car"},
        {"id": 19, "xm": 5.4, "ym": 38.0, "lane": "L2", "carriageway": "CW-A", "vx_ms": 0.0, "vy_ms": 14.0, "speed_kmh": 50.4, "px": 510, "py": 290, "cls_name": "bus"},
    ]
    ssms = physics.compute_inter_vehicle_ssms(vehicles)
    assert len(ssms) == 1 and ssms[0]["gap_m"] == 9.5 and ssms[0]["ttc_s"] < 1.0
    print(f"[PASS] 4. Class-Length-Aware SSM verified (Bus 10.5m -> Bumper Gap: {ssms[0]['gap_m']}m, TTC: {ssms[0]['ttc_s']}s, DRAC: {ssms[0]['drac_ms2']}).")

    # Test 5: Truck class limit (60 km/h) vs Tier-B night gate + BSA Sec. 63 Bundle
    ev_truck = enforcer.evaluate_vehicle(
        track_id=22, cls_name="truck", lane="L3", carriageway="CW-A", timestamp_s=18.2,
        zone1_speed=72.0, zone2_speed=71.5, sustained_speed=71.8, detrended_sdlp_m=0.08, raw_sdlp_m=0.11,
        lateral_reversals=0, is_true_weaving=False, max_lat_vel_ms=0.2, lane_changes=0,
        min_ttc_s=99.9, max_drac_ms2=0.0, min_thw_s=99.9, ssm_conflict_frames=0, wrong_way=False,
        mean_yolo_conf=0.76, night_clarity=0.86, track_frames=28, near_field_ratio=0.9,
        xm=8.8, ym=40.0, ssd_dry_m=108.0, ssd_wet_m=162.0,
    )
    assert ev_truck["tier"] == "LEVEL_2_ECHALLAN" and ev_truck["fleet_alert"] is not None
    assert "camera_device_id" in ev_truck["bsa_sec63_bundle"]
    print(f"[PASS] 5. HCV 60 km/h Limit + AIS-140 Fleet Alert + BSA Sec. 63 Bundle verified (Tier: {ev_truck['tier']}, Risk: {ev_truck['risk_score']}/100).")
    print("\nALL v2.1 PHYSICS & ENFORCEMENT STRESS TESTS PASSED!")


if __name__ == "__main__":
    main()
