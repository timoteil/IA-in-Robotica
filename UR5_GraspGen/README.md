# UR5 GraspGenX

RealSense D435 + Universal Robots UR5 (`ur-rtde`) + OnRobot RG2/RG6 grasping client powered by remote GPU GraspGenX (`GraspMoE` / diffusion) inference over ZeroMQ.

No local GPU or PyTorch installation is required on the control laptop—depth capture, tabletop segmentation, grasp filtering/ranking, and UR5 motion control run locally while grasp generation is offloaded over SSH (or a lab Wi-Fi relay) to an H200 server.

## Quick Start

1. **Start the remote GraspGenX server** on the H200 host:

   ```bash
   bash server/start_server.sh
   ```

2. **Open the SSH tunnel** from your laptop:

   ```bash
   ssh -N -L 5556:127.0.0.1:5556 ai@100.111.12.103
   ```

3. **Run GraspGenX** (assuming calibration and `config/robot.yaml` are already set up):

   ```bash
   python scripts/run_grasp_loop.py --auto --select-object --park-first --no-preview
   ```

---

## How It Works

1. **Capture & Segment (`ur5_graspgenx/camera.py`, `ur5_graspgenx/segmentation.py`)**  
   Captures an aligned RGB-D frame from an Intel RealSense D435, deprojects it into 3D, transforms the point cloud into the UR5 base frame using `T_base_cam`, crops to `workspace_bounds_m`, removes the tabletop plane (RANSAC), and clusters objects with DBSCAN.
2. **Remote Inference (`ur5_graspgenx/client.py`)**  
   Sends the selected object point cloud over ZMQ + `msgpack` to the remote GraspGenX server (`graspmoe` or `diffusion` planner) using OnRobot RG2/RG6 sweep-volume presets.
3. **Filtering & Ranking (`ur5_graspgenx/grasp_selector.py`)**  
   Evaluates candidate grasps in the UR5 base frame for score threshold, height-dependent approach tilt, table clearance & backoff, jaw width, fingertip band, neighboring obstacle collisions, behind-approach rejection, optional top-down grasp synthesis for flat objects, and UR5 IK feasibility.
4. **Execution (`ur5_graspgenx/ur5_controller.py`)**  
   Moves the UR5 through `pre-grasp → grasp → close gripper → lift → place → park` via `ur-rtde`, driving the OnRobot RG2/RG6 through `rg_grip` URScript commands (`ur_rtde_script` backend).

---

## Installation

Requires **Python 3.10, 3.11, or 3.12** and an Intel RealSense D435 connected over **USB 3.0**.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

For development/tests:

```bash
pip install -e ".[dev]"
```

Verify connectivity to the remote GraspGenX server without needing a camera or robot:

```bash
python scripts/smoke_test_server.py --host 127.0.0.1 --port 5556 --gripper onrobot_RG2
```

---

## Configuration

- **`config/robot.yaml`** — Main runtime configuration:
  - `server`: ZMQ `host`, `port`, `planner` (`"graspmoe"` or `"diffusion"`), `num_grasps`, `grasp_threshold`, and GraspMoE OBB parameters.
  - `camera`: RealSense D435 resolution (`848x480`), FPS, depth limits, and optional `serial_number`.
  - `robot`: UR5 `ip`, `moveL`/`moveJ` speeds & accelerations, reach limits, and joint waypoints (`park_joints_rad`, `place_above_joints_rad`, `place_joints_rad`).
  - `gripper`: `model` (`onrobot_RG2` or `onrobot_RG6`), mounting offsets, fingertip depths, `backend` (`ur_rtde_script`), and Compute Box settings.
  - `grasp` & `segmentation`: clearance margins, tilt limits, ranking weights, voxel downsampling, and DBSCAN clustering parameters.
- **`config/calibration.yaml`** — Stores the calibrated eye-to-hand transform (`T_base_cam`), fitted table plane (`z_table_m`, `normal`, `d`), and `workspace_bounds_m`.

To read the UR5's current joint angles for `park_joints_rad` or `place_*_joints_rad`:

```bash
python -c "import rtde_receive; r = rtde_receive.RTDEReceiveInterface('10.23.9.116'); print([round(q, 4) for q in r.getActualQ()])"
```

---

## Calibration (Once per Station)

Run these three steps whenever the camera or table setup changes:

1. **Eye-to-Hand Calibration (`T_base_cam`)**  
   Optionally generate a printable 5x7 ChArUco board, mount it rigidly to the UR5 flange/gripper with the UR5 TCP zeroed, and collect 15–25 diverse poses:

   ```bash
   python scripts/calibrate_eye_to_hand.py --generate-board charuco_5x7.png
   python scripts/calibrate_eye_to_hand.py \
       --robot-config config/robot.yaml \
       --calibration-out config/calibration.yaml \
       --square-size-m 0.030 --marker-size-m 0.022
   ```

2. **Table Plane Calibration**  
   Park the UR5 out of the camera view, clear the table, and fit the tabletop plane:

   ```bash
   python scripts/calibrate_table.py --visualize
   ```

3. **Physical Hover Verification**  
   Place a printed ArUco marker flat on the table and verify XY/Z alignment before live grasping:

   ```bash
   python scripts/verify_calibration.py --marker-size-m 0.050 --dry-run
   # Remove --dry-run to hover the closed fingertips above the marker
   ```

---

## Running GraspGenX

### Live Continuous Grasping

```bash
python scripts/run_grasp_loop.py --auto --select-object --park-first --no-preview
```

### Other Useful Modes

```bash
# Dry-run with Open3D 3D grasp preview (no robot motion)
python scripts/run_grasp_loop.py --dry-run

# Camera + server test without connecting to the UR5
python scripts/run_grasp_loop.py --offline-ur5 --select-object

# Single-cycle live run with step-by-step confirmation at 50% speed
python scripts/run_grasp_loop.py --confirm --speed 0.5

# Interactively inspect and choose from the top ranked grasps
python scripts/run_grasp_loop.py --select-object --pick-grasp
```

### Key CLI Flags (`scripts/run_grasp_loop.py`)

| Flag | Description |
| --- | --- |
| `--auto` | Loop continuously without per-cycle execution prompts |
| `--select-object` | Click the target object in an RGB window before planning |
| `--park-first` | Move the UR5 to `park_joints_rad` before capturing a frame |
| `--no-preview` | Skip the interactive Open3D 3D grasp visualization window |
| `--dry-run` | Plan and preview without moving the UR5 or actuating the gripper |
| `--offline-ur5` | Skip connecting to UR5 RTDE completely (implies `--dry-run`) |
| `--confirm` | Prompt `[y/N]` before each robot motion step |
| `--pick-grasp` | Interactively select or inspect any grasp `#1..#K` from the ranked list |
| `--no-place` | Stop after lifting the object (skip moving to the place pose) |
| `--speed <float>` | Scale robot motion speed in `(0.05, 1.0]` |
| `--preview-topk <N>` | Number of feasible grasps to display in Open3D (default: `15`) |
| `--preview-raw <N>` | Overlay top-N unfiltered GraspGenX proposals in red |
| `--robot-config <path>` | Path to robot YAML config (default: `config/robot.yaml`) |
| `--calibration <path>` | Path to calibration YAML (default: `config/calibration.yaml`) |

---

## Additional Tools

### RealSense RGB-D Viewer

Inspect the live D435 color and depth streams:

```bash
python realsense_viewer/view_rgbd.py
```

### Multi-Station Lab Wi-Fi Relay (`wifi_relay/`)

To share a single H200 SSH tunnel with multiple student laptops on the lab Wi-Fi (`Robotica`):

```bash
# Open firewall port once (default: TCP 5556 on wlo1 for 10.23.9.0/24)
bash wifi_relay/setup_firewall.sh

# Start the relay (auto-manages SSH tunnel to the H200)
python wifi_relay/run_relay.py
```

Student laptops can use the standalone package in `ur5_graspgenx_student/` and `wifi_relay/student_config.yaml` pointing `server.host` at the relay machine's IP.

---

## Repository Structure

```text
ur5_graspgenx/
├── config/
│   ├── robot.yaml                # Server, camera, UR5, gripper, grasp, and segmentation config
│   └── calibration.yaml          # Eye-to-hand transform, table plane, and workspace bounds
├── scripts/
│   ├── run_grasp_loop.py         # Main end-to-end grasping runner
│   ├── calibrate_eye_to_hand.py  # ChArUco eye-to-hand calibration
│   ├── calibrate_table.py        # RANSAC tabletop plane calibration
│   ├── verify_calibration.py     # ArUco hover alignment check
│   └── smoke_test_server.py      # Hardware-free ZMQ server + selector smoke test
├── ur5_graspgenx/
│   ├── camera.py                 # RealSense D435 capture & point cloud deprojection
│   ├── client.py                 # Torch-free ZMQ/msgpack GraspGenX client & gripper presets
│   ├── config.py                 # YAML loading & SE(3) / UR pose utilities
│   ├── segmentation.py           # Workspace cropping, RANSAC table removal, DBSCAN clustering
│   ├── grasp_selector.py         # Grasp filtering, ranking, collision checks, flange waypoints
│   └── ur5_controller.py         # UR5 RTDE motion control & OnRobot RG2/RG6 actuation
├── server/
│   └── start_server.sh           # Launches GraspGenX ZMQ server on the H200 host
├── wifi_relay/                   # ZMQ relay & firewall script for lab student stations
├── realsense_viewer/             # Standalone RealSense D435 RGB + Depth viewer
├── ur5_graspgenx_student/        # Packaged student client distribution
├── charuco_5x7.png               # Printable 5x7 ChArUco calibration board
└── pyproject.toml                # Package metadata and dependencies
```
