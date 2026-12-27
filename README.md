# 6-DOF SO-101 Vision-Guided Pick-and-Place & Multi-Layer Stacking

**Competition:** 2026-2 CHIRO × Hyundai Mobis Robothon (Hosted by CHIRO, CAU; Sponsored by Hyundai Mobis)  
**Award:** Excellence Award (최우수상), Team 8 (Nov 29, 2026)  
**Platform:** 6-DOF `SO-101` Manipulator (`LeRobot`), `1280×720` Camera (`CAP_DSHOW`), Python, OpenCV, NumPy

---

## Overview
An end-to-end vision-guided manipulation and control system built for the **2026-2 CHIRO × Hyundai Mobis Robothon**. The pipeline executes two autonomous tasks on a 6-DOF `SO-101` robotic arm under a 180-second match limit:
- **Mission A (`mission_a.py`):** Autonomous multi-layer block stacking (up to 8–9 layers) following a 3-color repeating sequence, using layer-adaptive tool pitch, repose/relocation recovery, and closed-loop layer nudging.
- **Mission B (`mission_b.py`):** Priority-based color sorting into target basket slots (`B → G → R` by score weight) while avoiding wooden obstacle blocks (`W`) and arena pillars.

Rather than relying purely on nominal CAD/URDF kinematics, this codebase focuses on **empirical hardware calibration, structural deflection compensation, and field failure recovery**.

---

## Demo Videos
- **Mission A (Pre-Competition Test Run):** `[https://youtube.com/shorts/6NFqcSzPXUU?feature=share]` — Practice test run demonstrating pitched multi-layer grasping, structural sag compensation (`SAG_Z_MM`), and post-placement alignment nudging.
- **Mission B (Competition Run):** `[https://youtube.com/shorts/a34PK2ONh5Y?feature=share]` — Live competition run demonstrating `B → G → R` priority sorting, slot-specific release heights, and board-state verification.
---


<img width="3503" height="2399" alt="20261129_204444" src="https://github.com/user-attachments/assets/fcccbba6-964d-41e2-ba8c-2c6eeeb53671" />
<img width="3000" height="4000" alt="1795960953523" src="https://github.com/user-attachments/assets/1bdad483-3583-4e97-bb39-4ef8f97a8b30" />
<img width="1080" height="1306" alt="Screenshot_20261130_003850_Instagram" src="https://github.com/user-attachments/assets/e84ba1a6-825a-4d11-ad45-0f6ae40419f4" />

## Repository Structure
```text
so101-robothon-pick-and-place/
├── README.md                    # Project documentation and engineering log
├── .gitignore                   # Excludes local logs, cache, and raw video files
├── config.py                    # Empirical calibration tables, physical limits, and mission parameters
├── mission_a.py                 # Mission A: Multi-layer stacking, repose/relocate, and nudge control
├── mission_b.py                 # Mission B: Priority basket sorting and board-state verification
├── so101_common.py              # Kinematics solver, joint limit enforcement, and LeRobot arm I/O
└── so101_forward_kinematics.py  # URDF-derived forward kinematics for the 6-DOF SO-101 arm
```

---

## Key Engineering & Hardware Compensation (`config.py`, `so101_common.py`)

### 1. Kinematics & Physical Workspace Modeling
- **URDF-Grounded Forward & Inverse Kinematics (`so101_forward_kinematics.py`, `so101_common.py`):** Computes tool offsets (`tool_offset`) accounting for wrist roll axis inclination and end-effector eccentricity, enforcing calibrated motor spans and safety margins (`ARM_MARGIN_DEG`).
- **Actuator Saturation Guard (`WRIST_ROLL_MIN_DEG = -78.0`, `WRIST_ROLL_MAX_DEG = 105.0`):** Bench testing showed `wrist_roll` stalled around `-80°` when commanded to `-90°` (`+10.2°` tracking lag), while `+90°` tracked accurately. Grasp planning exploits 90°/180° block symmetry to remap grasps into the reliable mechanical range.
- **Isolated Calibration Profiles (`DATA_PROFILE`):** Separates competition board calibration (`17.5 mm` board height) from floor practice (`0.0 mm`) to prevent parameter overwrites during rapid testing.

### 2. Empirical Gripper & Structural Deflection Compensation
- **Non-Linear Gripper Gap Lookup (`GRIP_GAP_TABLE`):** Replaced linear opening approximations with tape-measured finger-pad distances (`16 → 30 mm`, `26 → 47 mm`, `62 → 109 mm`) and jaw clearance offsets (`JAW_CLEAR_MM = 8.0 mm`) to prevent neighboring block collisions.
- **Gravity Sag & Layer-Wise Z Compensation (`Z_TRIM_MM`, `SAG_Z_MM`):** Measured vertical droop (`Z_TRIM_MM = -7.0 mm`) and tuned per-layer height offsets (`SAG_Z_MM`) so pitched grasps release cleanly without compressing lower layers.
- **Online Placement Bias Learning (`PLACE_BIAS_BY_PITCH_A`, `learn_bias`):** Tracks radial/tangential landing errors across tool pitches (`90°` down to `25°`) and updates command offsets online (`PLACE_BIAS_LEARN = 0.4`).

### 3. Autonomous Recovery & Verification (`mission_a.py`, `mission_b.py`)
- **Layer-Adaptive Pitch & Pre-Grasp Manipulation (`mission_a.py`):** Transitions from vertical grasps (`90°`, layers 1–2) to pitched grasps (`65° → 30°`, layers 3–8). When target blocks are misaligned or out of reach at low pitch, the arm executes vertical **re-pose** (in-place orientation alignment) or **relocation** into reachable radial bands (`RELOCATE_BAND_BY_PITCH`).
- **Closed-Loop Alignment Nudging (`nudge`):** Re-grasps and re-centers newly placed blocks whenever inter-layer offset (`NUDGE_MM`) or cumulative tower axis drift (`NUDGE_AXIS_MM`) exceeds threshold.
- **Board-State Verification (`mission_b.py`):** Because basket floor liners share colors with blocks, placement success is verified by comparing remaining target blocks on the arena board (`n_before` vs. `n_after`) before advancing basket slots (`B_SLOTS_POLAR`).

---

## Field Troubleshooting & Lessons Learned
- **Mid-Event Gripper Fracture & Repair:** When the gripper tip suffered structural damage during event runs and required emergency reinforcement with tape and adhesive, empirical finger-gap parameters (`GRIP_GAP_TABLE`, `JAW_CLEAR_MM`) and conservative clearance fallbacks allowed continued operation without mechanical jamming.
- **Elevation-Dependent Drift in Basket Drops:** Releasing blocks above basket walls (`63 mm` travel height, `45 mm` blue drop height) introduced a `4–5°` angular drift toward the arena edge compared to ground-level calibration. Tuned polar slot targets (`B_SLOTS_POLAR`), added pre-release stabilization (`B_STOP_BEFORE_RELEASE_S`), and implemented open-gripper retreat (`B_OPEN_RETREAT`) to avoid disturbing placed blocks.
- **Collapse Detection & Rebuild Strategy:** Implemented multi-criteria tower verification (top area ratio, under-layer visibility check, and free-block count delta) so partial collapses resume from the highest intact layer while full collapses relocate to a safe candidate site (`TOWER_ALT_CANDIDATES`).

---

## Usage
```bash
# Mission A: Multi-layer stacking (3-color repeating sequence)
python mission_a.py RBG
python mission_a.py RBG --fake   # Live camera + simulated robot
python mission_a.py RBG --sim    # Simulated camera + robot

# Mission B: Priority basket sorting
python mission_b.py
python mission_b.py --fake       # Live camera + simulated robot
python mission_b.py --sim        # Simulated camera + robot
```
