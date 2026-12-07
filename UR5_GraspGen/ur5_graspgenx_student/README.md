# UR5 GraspGenX (Student Client)

RealSense D435 + UR5 (`ur-rtde`) + OnRobot RG2/RG6 client that offloads GraspGenX GPU inference over the lab `Robotica` Wi-Fi.

## 1. Install (Windows)

Requires **Python 3.10, 3.11, or 3.12** (64-bit; no GPU required on the student laptop). Plug the Intel RealSense D435 into a **USB 3.0** port.

Open **PowerShell** inside the cloned repository folder and run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

If PowerShell blocks `Activate.ps1` with an execution-policy error, run this once and retry:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

*(If you use Command Prompt `cmd.exe` instead of PowerShell, activate with `.venv\Scripts\activate.bat`.)*

## 2. Configure Your Station

Connect your laptop to the **`Robotica`** Wi-Fi, then edit `config\robot.yaml`:

- `server.host`: instructor relay IP (default `"10.23.9.60"`, port `5556`).
- `robot.ip` and `gripper.compute_box.host`: your UR5 station's IP address.

## 3. Test Connectivity (No Robot / Camera Required)

```powershell
python scripts\smoke_test_server.py --host 10.23.9.60 --port 5556
```

## 4. Calibrate Your Camera & Table (Once per Station)

```powershell
python scripts\calibrate_eye_to_hand.py
python scripts\calibrate_table.py
python scripts\verify_calibration.py
```

*(If your camera is already calibrated for a shared station, replace `config\calibration.yaml` with that station's calibration file.)*

## 5. Run Grasping

Dry-run first (no robot motion, Open3D grasp preview):

```powershell
python scripts\run_grasp_loop.py --dry-run
```

Live grasping loop:

```powershell
python scripts\run_grasp_loop.py --auto --select-object --park-first --no-preview
```

Optional viewer to check your RealSense D435 stream:

```powershell
python realsense_viewer\view_rgbd.py
```

python -c "import rtde_receive; r = rtde_receive.RTDEReceiveInterface('10.23.9.110'); print('place_above_joints_rad:', [round(q, 4) for q in r.getActualQ()])"