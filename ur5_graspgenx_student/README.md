# UR5 GraspGenX (Student Client)

RealSense D435 + UR5 (`ur-rtde`) + OnRobot RG2/RG6 client that offloads GraspGenX GPU inference over the lab `Robotica` Wi-Fi.

## 1. Install

Requires Python 3.10–3.12 (no GPU required on the student laptop):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

## 2. Configure Your Station

Connect your laptop to the **`Robotica`** Wi-Fi, then edit `config/robot.yaml`:

- `server.host`: instructor relay IP (default `"10.23.9.60"`, port `5556`).
- `robot.ip` and `gripper.compute_box.host`: your UR5 station's IP address.

## 3. Test Connectivity (No Robot / Camera Required)

```bash
python scripts/smoke_test_server.py --host 10.23.9.60 --port 5556
```

## 4. Calibrate Your Camera & Table (Once per Station)

```bash
python scripts/calibrate_eye_to_hand.py
python scripts/calibrate_table.py
python scripts/verify_calibration.py
```

*(If your camera is already calibrated for a shared station, replace `config/calibration.yaml` with that station's calibration file.)*

## 5. Run Grasping

Dry-run first (no robot motion, Open3D grasp preview):

```bash
python scripts/run_grasp_loop.py --dry-run
```

Live grasping loop:

```bash
python scripts/run_grasp_loop.py --auto --select-object --park-first --no-preview
```

Optional viewer to check your RealSense D435 stream:

```bash
python realsense_viewer/view_rgbd.py
```
