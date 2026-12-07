"""
ATMS Corridor Enforcement, Risk Scoring, Demerit Points & Upstream Patrol Dispatch (v2.1)
Upgrades:
- Sustained Speed Enforcement (85th percentile sustained speed, never single-frame spikes)
- Class-Specific Statutory Speed Limits (LMV vs. Bus/HCV)
- True Erratic Weaving (detrended SDLP + reversals) separated from legal lane changes
- Composite Vehicle Risk Score (0-100) for operator triage
- Full BSA 2023 Sec. 63 Certificate Bundle (camera ID, homography hash, UTC timestamp, SHA-256 digest)
"""

import hashlib
import json
from datetime import datetime, timezone
from typing import Dict, List, Optional


def compute_sha256_hex(payload: Dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class CorridorEnforcementEngine:
    def __init__(
        self,
        corridor_name: str = "Ahmedabad 6-Lane Highway Corridor",
        camera_device_id: str = "AMC-SASA-CAM-SGH04",
        homography_sha256: str = "",
        posted_limit_kmh: float = 70.0,
        heavy_vehicle_limit_kmh: float = 60.0,
        tier_a_confidence_min: float = 0.80,
        legal_tolerance_kmh: float = 6.0,
    ):
        self.corridor_name = corridor_name
        self.camera_device_id = camera_device_id
        self.homography_sha256 = homography_sha256
        self.posted_limit_kmh = float(posted_limit_kmh)
        self.heavy_vehicle_limit_kmh = float(heavy_vehicle_limit_kmh)
        self.tier_a_confidence_min = float(tier_a_confidence_min)
        self.legal_tolerance_kmh = float(legal_tolerance_kmh)

    def _class_limit(self, cls_name: str) -> float:
        if cls_name in ("bus", "truck"):
            return min(self.posted_limit_kmh, self.heavy_vehicle_limit_kmh)
        return self.posted_limit_kmh

    def evaluate_vehicle(
        self,
        track_id: int,
        cls_name: str,
        lane: str,
        carriageway: str,
        timestamp_s: float,
        zone1_speed: float,
        zone2_speed: Optional[float],
        sustained_speed: float,
        detrended_sdlp_m: float,
        raw_sdlp_m: float,
        lateral_reversals: int,
        is_true_weaving: bool,
        max_lat_vel_ms: float,
        lane_changes: int,
        min_ttc_s: float,
        max_drac_ms2: float,
        min_thw_s: float,
        ssm_conflict_frames: int,
        wrong_way: bool,
        mean_yolo_conf: float,
        night_clarity: float,
        track_frames: int,
        near_field_ratio: float,
        xm: float,
        ym: float,
        ssd_dry_m: float,
        ssd_wet_m: float,
        snapshot_path: Optional[str] = None,
    ) -> Dict:
        two_zone_verified = zone2_speed is not None
        class_limit = self._class_limit(cls_name)
        trigger_speed = class_limit + self.legal_tolerance_kmh
        extreme_speed = class_limit + 25.0

        # Composite Nighttime Certainty Score (includes perspective near-field optical quality!)
        det_score = min(1.0, float(mean_yolo_conf) / 0.65)
        stability_score = min(1.0, float(track_frames) / 20.0)
        optical_score = 0.75 + 0.25 * min(1.0, max(0.0, float(near_field_ratio)))
        zone_factor = 1.0 if two_zone_verified else 0.72
        confidence = round(
            min(
                0.98,
                (0.40 * det_score + 0.25 * float(night_clarity) + 0.20 * stability_score + 0.15 * optical_score)
                * zone_factor,
            ),
            3,
        )

        # Violation flags (strict physical criteria — no noisy false alarms)
        is_speeding = sustained_speed > trigger_speed
        is_persistent_speeding = two_zone_verified and (zone1_speed > trigger_speed) and (zone2_speed > trigger_speed)
        is_weaving = bool(is_true_weaving) and (sustained_speed >= 35.0)
        # Only flag lane change as aggressive if rapid lateral speed AND close conflict or multi-lane darting
        is_aggressive_cut = (
            (lane_changes >= 2 and max_lat_vel_ms >= 1.7 and sustained_speed >= 40.0)
            or (lane_changes >= 1 and max_lat_vel_ms >= 1.9 and ssm_conflict_frames >= 3)
        )
        is_persistent_ssm = (ssm_conflict_frames >= 3) and (
            (min_ttc_s < 2.0) or (max_drac_ms2 > 3.4) or (min_thw_s < 0.75)
        )

        is_hsip_threat = (
            wrong_way
            or (sustained_speed >= extreme_speed and two_zone_verified)
            or (is_weaving and sustained_speed >= 55.0)
            or (ssm_conflict_frames >= 3 and min_ttc_s < 1.2 and sustained_speed >= 45.0)
        )

        # Quantified Vehicle Risk Score (0-100) for operator prioritization
        risk_score = 0
        if is_speeding:
            risk_score += min(45, int((sustained_speed - class_limit) * 1.4))
        if is_weaving:
            risk_score += 35
        if is_aggressive_cut:
            risk_score += 22
        if is_persistent_ssm:
            risk_score += 35 if min_ttc_s < 1.2 else 20
        if wrong_way:
            risk_score += 80
        risk_score = min(100, risk_score)

        anpr_ref = f"IR-ANPR-SLOT-T{int(track_id):03d}"

        behaviors: List[str] = []
        if wrong_way:
            behaviors.append(f"Wrong-Way Travel ({carriageway})")
        if is_speeding:
            behaviors.append(f"Over-Speeding ({sustained_speed:.1f} vs {class_limit:.0f} km/h limit)")
        if is_weaving:
            behaviors.append(f"Erratic Weaving (Residual SDLP {detrended_sdlp_m:.2f}m, {lateral_reversals} reversals)")
        if is_aggressive_cut:
            behaviors.append(f"Aggressive Lane Cut ({lane_changes} shifts @ {max_lat_vel_ms:.1f} m/s)")
        if is_persistent_ssm:
            if min_ttc_s < 90.0:
                behaviors.append(f"Near-Miss SSM (TTC {min_ttc_s:.2f}s | DRAC {max_drac_ms2:.1f} m/s2)")
            else:
                behaviors.append(f"Unsafe Tailgating (THW {min_thw_s:.2f}s)")

        self_rectified = (
            two_zone_verified
            and (zone1_speed > trigger_speed)
            and (zone2_speed <= class_limit)
            and not is_weaving
            and not wrong_way
            and not is_hsip_threat
            and not is_aggressive_cut
        )

        fine_inr, demerit_pts = 0, 0
        vms_message, patrol_dispatch, fleet_alert = None, None, None

        if not behaviors:
            tier = "COMPLIANT"
            disposition = "Compliant corridor traversal; logged to 6-lane traffic baseline."
        elif self_rectified:
            tier = "LEVEL_1_RECTIFIED"
            disposition = f"Zone-1 speeding reduced to {zone2_speed:.1f} km/h by Zone-2. Case closed (Rs. 0 fine, 0 demerit points)."
            vms_message = f"LANE {lane} | SPEED COMPLIANT ({zone2_speed:.0f} KM/H) | THANK YOU"
        elif is_hsip_threat:
            if confidence >= 0.74:
                tier = "LEVEL_3_HSIP_PATROL"
                if confidence >= self.tier_a_confidence_min:
                    fine_inr, demerit_pts = 5000, 6
                disposition = (
                    "Upstream Patrol Unit notified (3.2 km ahead) with lane, vehicle class, behavioral flags & ETA. "
                    + ("Rs. 5,000 citation + 6 demerit points queued." if fine_inr > 0 else "Advisory intercept only; citation deferred to officer verification.")
                )
                vms_message = f"CAUTION {lane} | HIGH-RISK {cls_name.upper()} {sustained_speed:.0f} KM/H | KEEP LANE CLEAR"
                patrol_unit = "PCR-UNIT-04 (Northbound, 3.2 km)" if carriageway == "CW-A" else "PCR-UNIT-09 (Southbound, 3.4 km)"
                patrol_dispatch = {
                    "unit_id": patrol_unit,
                    "distance_km": 3.2 if carriageway == "CW-A" else 3.4,
                    "lane": lane,
                    "carriageway": carriageway,
                    "vehicle_class": cls_name.upper(),
                    "track_ref": anpr_ref,
                    "speed_kmh": round(sustained_speed, 1),
                    "risk_score": risk_score,
                    "behaviors": behaviors,
                    "eta_seconds": round(3200.0 / max(12.0, sustained_speed / 3.6)),
                    "status": "DISPATCHED",
                }
            else:
                tier = "TIER_B_ANALYTICS_ONLY"
                disposition = "Nighttime optical certainty below enforcement gate (Rs. 0 fine). Plotted on 6-lane Conflict Map."
                vms_message = f"CORRIDOR ADVISORY | REDUCE SPEED | LIMIT {class_limit:.0f} KM/H"
        elif (is_persistent_speeding or is_aggressive_cut or is_weaving) and two_zone_verified and confidence >= self.tier_a_confidence_min:
            tier = "LEVEL_2_ECHALLAN"
            fine_inr, demerit_pts = 2000, 3
            disposition = "Dual-zone verified violation auto-queued to municipal RLVD e-Challan portal (Rs. 2,000 + 3 MoRTH demerit points)."
            vms_message = f"SLOW DOWN {lane} | {cls_name.upper()} AT {sustained_speed:.0f} KM/H | LIMIT {class_limit:.0f}"
        else:
            tier = "TIER_B_ANALYTICS_ONLY"
            disposition = "Tier-B Certainty Gate (<80% night certainty, single-zone, or SSM-only). Rs. 0 fine; mapped to Black-Spot Analytics."
            vms_message = f"CONFLICT ZONE {lane} | MAINTAIN SAFE FOLLOWING GAP"

        if cls_name in ("bus", "truck") and behaviors:
            fleet_cat = "Public Transit / School Bus" if cls_name == "bus" else "Commercial Freight / Heavy Vehicle"
            fleet_alert = {
                "category": fleet_cat,
                "track_ref": anpr_ref,
                "lane": lane,
                "speed_limit_applied": class_limit,
                "summary": f"{fleet_cat} flagged in {lane}: {', '.join(behaviors)}",
                "channel": "AIS-140 Fleet Depot Webhook + Opt-In Cabin Alert Unit",
            }

        capture_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        record = {
            "event_id": f"ATMS-{int(track_id):04d}",
            "track_id": int(track_id),
            "anpr_ref": anpr_ref,
            "vehicle_class": cls_name.upper(),
            "class_speed_limit_kmh": class_limit,
            "lane": lane,
            "carriageway": carriageway,
            "timestamp_s": round(float(timestamp_s), 2),
            "zone1_speed_kmh": round(float(zone1_speed), 1),
            "zone2_speed_kmh": round(float(zone2_speed), 1) if zone2_speed is not None else None,
            "peak_speed_kmh": round(float(sustained_speed), 1),
            "sdlp_m": float(detrended_sdlp_m),
            "raw_sdlp_m": float(raw_sdlp_m),
            "lateral_reversals": int(lateral_reversals),
            "max_lat_vel_ms": round(float(max_lat_vel_ms), 2),
            "lane_changes": int(lane_changes),
            "min_ttc_s": float(min_ttc_s),
            "max_drac_ms2": float(max_drac_ms2),
            "min_thw_s": float(min_thw_s),
            "ssm_conflict_frames": int(ssm_conflict_frames),
            "wrong_way": bool(wrong_way),
            "risk_score": int(risk_score),
            "ssd_dry_m": float(ssd_dry_m),
            "ssd_wet_m": float(ssd_wet_m),
            "confidence": float(confidence),
            "track_frames": int(track_frames),
            "two_zone_verified": bool(two_zone_verified),
            "tier": tier,
            "behaviors": behaviors,
            "fine_inr": int(fine_inr),
            "demerit_points": int(demerit_pts),
            "disposition": disposition,
            "vms_payload": vms_message,
            "patrol_dispatch": patrol_dispatch,
            "fleet_alert": fleet_alert,
            "snapshot_file": snapshot_path,
            "spatial_m": {"x": round(float(xm), 2), "y": round(float(ym), 2)},
            "corridor": self.corridor_name,
        }

        hash_input = {
            "event_id": record["event_id"],
            "camera_device_id": self.camera_device_id,
            "homography_sha256": self.homography_sha256,
            "capture_utc": capture_utc,
            "anpr_ref": record["anpr_ref"],
            "lane": record["lane"],
            "timestamp_s": record["timestamp_s"],
            "sustained_speed_kmh": record["peak_speed_kmh"],
            "tier": record["tier"],
            "fine_inr": record["fine_inr"],
            "demerit_points": record["demerit_points"],
            "confidence": record["confidence"],
        }
        digest = compute_sha256_hex(hash_input)
        record["bsa_sec63_sha256"] = digest
        record["bsa_sec63_bundle"] = {
            "camera_device_id": self.camera_device_id,
            "homography_matrix_sha256": self.homography_sha256[:24] + "...",
            "capture_utc": capture_utc,
            "evidence_sha256": digest,
            "statutory_status": "BSA-2023 Sec. 63 Ready (Pending Certifying Officer Digital Signature)",
        }
        return record
