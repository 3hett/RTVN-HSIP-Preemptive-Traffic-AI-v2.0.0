# RTVN & HSIP (v2.0)

### Real-Time Violation Notification & High-Speed Interception Protocol — ATMS 6-Lane Corridor Plug-In

**Live Console:** https://3hett.github.io/RTVN-HSIP-Preemptive-Traffic-AI/

RTVN & HSIP v2.0 is a zero-hardware software plug-in designed to extend existing municipal RLVD/ANPR e-Challan cameras from passive, post-hoc ticketing into proactive 6-lane corridor safety analytics, nighttime near-miss mapping, and targeted upstream enforcement.

## Core Engineering Capabilities

- **Full 6-Lane Bidirectional Kinematics (`L1–L3` | Median | `L4–L6`):** Uses one-time static IRC:35 projective homography (`engine/physics_ssm.py`) to map camera pixels to ground-plane meters across both carriageways without deploying new radar hardware.
- **Real Inter-Vehicle Surrogate Safety Measures (SSMs):** Evaluates every tracked vehicle across all 6 lanes for Time-to-Collision (`TTC`), Deceleration Rate to Avoid a Crash (`DRAC`), Time Headway (`THW`), lateral weaving (`SDLP`), aggressive lane cuts, and wrong-way movement.
- **Nighttime Low-Light Safeguard & Two-Tier Certainty Gate (`engine/night_enhance.py`, `engine/enforcement_core.py`):**
  - **Level 1 (Self-Rectified):** Drivers who reduce speed between Zone 1 and Zone 2 close with a Rs. 0 fine and 0 demerit points.
  - **Level 2 (Tier-A Automated e-Challan):** Dual-zone verified violations above the `+6 km/h` statutory tolerance buffer with high nighttime certainty auto-queue into the existing RLVD citation pipeline (Rs. 2,000 + 3 MoRTH demerit points) with zero additional police staffing.
  - **Tier-B Night Certainty Gate (Rs. 0 Fine):** Lower-certainty nighttime or single-zone detections are blocked from issuing fines and plotted directly onto the 6-lane Spatial Conflict Map.
  - **Level 3 (HSIP Upstream Patrol Dispatch):** Extreme speeds, erratic weaving, critical near-misses, or wrong-way vehicles immediately notify upstream patrol units `3.2–3.4 km` ahead with lane, class, speed, behavioral flags, and ETA.
- **Zero-App Preemptive Channels:** Integrates with existing Smart City Roadside VMS LED gantries (100% vehicle coverage including two-wheelers), AIS-140 Public Transport / School Bus / Commercial Freight depot alerts, and supports optional Phase-3 V2I broadcast expansion.
- **IRC:73 Weather Physics & BSA 2023 Sec. 63 Integrity:** Dynamically computes Dry (`f=0.35`) vs. Monsoon Wet (`f=0.18`) Stopping Sight Distance and seals flagged telemetry digests with SHA-256.

## Quick Start

```bash
pip install -r requirements.txt
python -m engine.calibrate_homography --video raw_video/ahmedabad_night.mp4 --width-m 23.0 --length-m 60.0 --lanes 6 --limit 70
python -m engine.analyze_video --video raw_video/ahmedabad_night.mp4 --weights yolov8n.pt --max-sec 45
python -m http.server 8000 --bind 127.0.0.1
```

## Field Validation & Technical Boundaries

- **Speed Calibration Tolerance:** Monocular perspective homography carries expected +/-4 to 6 km/h bounding-box jitter; a +6.0 km/h statutory buffer is enforced prior to any Tier-A citation trigger.
- **ANPR Optical Integration:** Wide-angle mobile footage validates full 6-lane kinematics; municipal deployment ingests dedicated IR-illuminated telephoto ANPR gantry feeds for license plate extraction.
- **Phase-1 Pilot Protocol (90-Day Shadow Mode):** Read-only deployment on existing municipal RLVD cameras to benchmark speed MAE against certified Doppler radar guns and audit nighttime false-positive rates before live enforcement.

## Project Credits

- **Core System Architect & Principal Developer:** Het Prajapati *(System architecture, IRC:35/IRC:73 physics modeling, computer vision pipeline, and ATMS console)*
- **Research & Policy Co-Lead:** Dhruv Thumar *(Traffic safety data synthesis, corridor policy framing, and field research)*
- **Affiliation:** Department of Civil Engineering, Silver Oak University, Ahmedabad

## License

Distributed under the MIT License. Copyright (c) 2026 Het Prajapati. See [LICENSE](LICENSE) for full terms.
