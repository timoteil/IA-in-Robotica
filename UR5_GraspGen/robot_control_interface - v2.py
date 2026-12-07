#!/usr/bin/env python3
"""
Robot Control GUI with OAK-D Camera Vision
Simple interface to connect to a Universal Robots arm (UR3/UR5e/UR10e),
jog joints or TCP position, and visualize red cube detection using an OAK-D camera.

Main features:
- RTDE connection to robot
- Joint jogging (moveJ)
- Cartesian jogging (moveL) — only X/Y/Z offsets, orientation fixed
- Home position support
- Real-time red object detection + depth + stability filtering
- Camera feed + mask + depth visualization
- Basic voice command jogging (very simple grammar)
- Save / replay recorded movements

Camera 3D coordinates are in camera frame — not transformed to robot base.
No automatic pick/place — vision is only for display.

Requirements:
- Python 3.8+
- pip install tkinter numpy opencv-python pillow depthai ur_rtde speechrecognition

Author note (Jan 2026): Rotation control intentionally removed for simplicity and safety.

"""

import tkinter as tk
from tkinter import ttk, messagebox
import math
import threading
import time
import socket
import json
import os
import re
from typing import Optional, Dict, List, Tuple
from collections import deque
import cv2
import numpy as np
from PIL import Image, ImageTk

# Robot RTDE communication
from rtde_control import RTDEControlInterface
from rtde_receive import RTDEReceiveInterface
from rtde_io import RTDEIOInterface

# Google Speech-to-Text wrapper
import speech_recognition as sr

# DepthAI / OAK-D library
import depthai as dai


# -----------------------------------------------------------------------------
#  ROMANIAN VOICE SUPPORT
#  Google Speech (ro-RO) returns Romanian words, but the command logic below is
#  written against English tokens. Rather than duplicate every branch, Romanian
#  speech is normalised into those same English tokens, so one pipeline serves
#  both languages. Vocabulary ported from voice_commander_ro.py.
# -----------------------------------------------------------------------------

# Spoken number words -> digits ("inainte zece" -> "inainte 10")
RO_NUMBERS = {
    u'zero': 0, u'unu': 1, u'una': 1, u'doua': 2, u'două': 2, u'doi': 2,
    u'trei': 3, u'patru': 4, u'cinci': 5,
    u'șase': 6, u'sase': 6, u'șapte': 7, u'sapte': 7,
    u'opt': 8, u'nouă': 9, u'noua': 9, u'zece': 10,
    u'unsprezece': 11, u'doisprezece': 12, u'treisprezece': 13,
    u'paisprezece': 14, u'cincisprezece': 15,
    u'șaisprezece': 16, u'saisprezece': 16,
    u'șaptesprezece': 17, u'saptesprezece': 17,
    u'optsprezece': 18, u'nouăsprezece': 19, u'nouasprezece': 19,
    u'douăzeci': 20, u'douazeci': 20, u'treizeci': 30, u'patruzeci': 40,
    u'cincizeci': 50, u'șaizeci': 60, u'saizeci': 60,
    u'șaptezeci': 70, u'saptezeci': 70, u'optzeci': 80,
    u'nouăzeci': 90, u'nouazeci': 90,
    u'o sută': 100, u'o suta': 100,
}

# Diacritic-free / commonly misheard spellings -> canonical Romanian
RO_SPELLING = {
    u'inainte': u'înainte', u'in fata': u'în față',
    u'inapoi': u'înapoi', u'in spate': u'în spate',
    u'stanga': u'stânga', u'stinga': u'stânga',
    u'in sus': u'în sus', u'ridica': u'ridică',
    u'in jos': u'în jos', u'coboara': u'coboară',
    u'acasa': u'acasă', u'pozitie initiala': u'poziție inițială',
    u'reseteaza pozitia': u'resetează poziția',
    u'intoarce te': u'întoarce-te', u'intoarce-te': u'întoarce-te',
    u'salveaza': u'salvează', u'inregistreaza': u'înregistrează',
    u'memoreaza': u'memorează',
    u'roteste': u'rotește', u'de-roteaza': u'de-rotează',
    u'rotire inversa': u'rotire inversă',
    u'inchide': u'închide', u'clestele': u'clește', u'cleste': u'clește',
    u'porneste': u'pornește', u'executa': u'execută', u'ruleaza': u'rulează',
    u'incepe': u'începe',
    u'opreste': u'oprește', u'pausa': u'pauză',
    u'activeaza': u'activează', u'dezactiveaza': u'dezactivează',
    u'termina': u'termină', u'exporta': u'exportă',
    u'finalizeaza': u'finalizează', u'banda': u'bandă',
    u'verifica': u'verifică',
}

# Canonical Romanian -> the English token the command logic already matches.
# Applied longest-first so "salveaza liniar" wins over "salveaza".
RO_KEYWORDS = {
    u'salvează liniar': u'save linear', u'salvează articular': u'save point',
    u'salvează punct': u'save point', u'înregistrează': u'save point',
    u'memorează': u'save point', u'salvează': u'save point',
    u'exportă': u'export', u'finalizează': u'export',
    u'termină': u'export', u'gata': u'export',
    u'înainte': u'forward', u'în față': u'forward',
    u'față': u'forward',
    u'înapoi': u'back', u'în spate': u'back', u'spate': u'back',
    u'stânga': u'left', u'dreapta': u'right', u'dreaptă': u'right',
    u'în sus': u'up', u'ridică': u'up', u'sus': u'up',
    u'în jos': u'down', u'coboară': u'down', u'jos': u'down',
    u'poziție inițială': u'home', u'poziție de start': u'home',
    u'resetează poziția': u'home', u'întoarce-te': u'home',
    u'acasă': u'home',
    u'deschide': u'open', u'eliberează': u'open',
    u'închide': u'close', u'prinde': u'close', u'apucă': u'close',
    u'rotire inversă': u'unrotate', u'rotește invers': u'unrotate',
    u'de-rotează': u'unrotate', u'rotesc invers': u'unrotate',
    u'rotește': u'rotate', u'rotire': u'rotate', u'rotesc': u'rotate',
    # pencil writing
    u'scrie': u'write', u'scrieți': u'write', u'desenează': u'write',
    # camera
    u'cameră': u'camera', u'cub': u'cube', u'cubul': u'cube', u'cuburi': u'cube',
    u'detectează': u'cube',
    u'mergi la': u'go to', u'du-te la': u'go to', u'du te la': u'go to',
    u'verifică': u'check',          # 'verifică cubul' -> one-touch check of the Home rule
    u'pornește': u'start', u'execută': u'start', u'rulează': u'start',
    u'începe': u'start',
    u'buclă': u'loop', u'bucla': u'loop', u'repetă': u'repeat', u'repeta': u'repeat',
    u'la nesfârșit': u'loop', u'o dată': u'once', u'o data': u'once',
    # step size by voice: 'pas 1 mm', 'pas 5 grade'
    u'pas': u'step', u'grade': u'degrees', u'milimetri': u'mm', u'centimetri': u'cm',
    u'redă': u'start', u'reluare': u'start',
    u'oprește': u'stop', u'pauză': u'stop', u'stai': u'stop',
}

# Words naming a digital output. Their presence flips porneste/opreste from
# "replay/stop" to "turn on/turn off", so "porneste banda" is not heard as replay.
RO_IO_TARGETS = (u'led', u'bandă', u'banda', u'transportor', u'conveyor', u'camera', u'cameră')
RO_IO_ON = (u'pornește', u'aprinde', u'activează')
RO_IO_OFF = (u'oprește', u'stinge', u'dezactivează')

# Romanian letter names for the rotation axes
RO_AXIS = {u'ics': u'x', u'igrec': u'y', u'zet': u'z', u'zed': u'z'}


def _ro_numbers_to_digits(text):
    """Replace spoken Romanian numbers with digits, two-word forms first."""
    words = text.split()
    out = []
    i = 0
    while i < len(words):
        pair = u' '.join(words[i:i + 2]) if i + 1 < len(words) else u''
        if pair in RO_NUMBERS:
            out.append(str(RO_NUMBERS[pair])); i += 2
        elif words[i] in RO_NUMBERS:
            out.append(str(RO_NUMBERS[words[i]])); i += 1
        else:
            out.append(words[i]); i += 1
    return u' '.join(out)


def normalize_romanian(text):
    """Turn Romanian speech into the English tokens voice_callback matches on.

    Word boundaries are used throughout so short keywords ('sus', 'jos') cannot
    fire from inside a longer word.
    """
    text = re.sub(r"\s+", u" ", text.lower().strip())

    for wrong, right in sorted(RO_SPELLING.items(), key=lambda kv: -len(kv[0])):
        text = re.sub(r"\b%s\b" % re.escape(wrong), right, text)

    text = _ro_numbers_to_digits(text)

    # Digital-output phrasing must be resolved before porneste -> start.
    if any(t in text for t in RO_IO_TARGETS):
        for w in RO_IO_ON:
            text = re.sub(r"\b%s\b" % re.escape(w), u"turn on", text)
        for w in RO_IO_OFF:
            text = re.sub(r"\b%s\b" % re.escape(w), u"turn off", text)
        for w in (u"bandă", u"banda", u"transportor"):
            text = re.sub(r"\b%s\b" % re.escape(w), u"conveyor", text)

    for ro, en in sorted(RO_KEYWORDS.items(), key=lambda kv: -len(kv[0])):
        text = re.sub(r"\b%s\b" % re.escape(ro), en, text)

    for ro, en in RO_AXIS.items():
        text = re.sub(r"\b%s\b" % re.escape(ro), en, text)

    return re.sub(r"\s+", u" ", text).strip()


# -----------------------------------------------------------------------------
#  PENCIL WRITING - GLYPH GEOMETRY
#  Strokes are polylines in a normalised [0,1] box, y=0 at the baseline.
#  A glyph is a LIST OF STROKES; the pen lifts between strokes, so
#  stroke count == pen lifts. Geometry is pure data - no robot involved -
#  which keeps the whole layout path testable offline.
# -----------------------------------------------------------------------------

GLYPHS = {
    # Single continuous stroke: left stem down, round the bowl, right stem up.
    "U": [[
        (0.150, 1.000), (0.150, 0.350), (0.162, 0.259), (0.197, 0.175),
        (0.253, 0.102), (0.325, 0.047), (0.409, 0.012), (0.500, 0.000),
        (0.591, 0.012), (0.675, 0.047), (0.748, 0.102), (0.803, 0.175),
        (0.838, 0.259), (0.850, 0.350), (0.850, 1.000),
    ]],
    # Stem, then the upper bowl back to mid-stem. Two strokes = one pen lift.
    "P": [
        [(0.180, 1.000), (0.180, 0.000)],
        [
            (0.180, 1.000), (0.420, 1.000), (0.498, 0.992), (0.570, 0.968),
            (0.632, 0.930), (0.680, 0.880), (0.710, 0.822), (0.720, 0.760),
            (0.710, 0.698), (0.680, 0.640), (0.632, 0.590), (0.570, 0.552),
            (0.498, 0.528), (0.420, 0.520), (0.180, 0.520),
        ],
    ],
    # Top bar, then centre stem.
    "T": [
        [(0.150, 1.000), (0.850, 1.000)],
        [(0.500, 1.000), (0.500, 0.000)],
    ],
    # Closed, symmetric about x=0.5, point at bottom centre.
    "HEART": [[
        (0.500, 0.855), (0.487, 0.883), (0.467, 0.908), (0.441, 0.929),
        (0.410, 0.947), (0.376, 0.960), (0.339, 0.968), (0.300, 0.971),
        (0.261, 0.968), (0.222, 0.959), (0.184, 0.944), (0.149, 0.922),
        (0.117, 0.892), (0.090, 0.855), (0.068, 0.809), (0.052, 0.755),
        (0.052, 0.708), (0.060, 0.661), (0.075, 0.614), (0.097, 0.567),
        (0.125, 0.520), (0.157, 0.472), (0.193, 0.425), (0.231, 0.376),
        (0.272, 0.328), (0.313, 0.278), (0.354, 0.228), (0.394, 0.178),
        (0.433, 0.126), (0.468, 0.073), (0.500, 0.020), (0.532, 0.073),
        (0.567, 0.126), (0.606, 0.178), (0.646, 0.228), (0.687, 0.278),
        (0.729, 0.328), (0.769, 0.376), (0.807, 0.425), (0.843, 0.472),
        (0.875, 0.520), (0.903, 0.567), (0.925, 0.614), (0.940, 0.661),
        (0.948, 0.708), (0.948, 0.755), (0.932, 0.809), (0.910, 0.855),
        (0.883, 0.892), (0.851, 0.922), (0.816, 0.944), (0.778, 0.959),
        (0.739, 0.968), (0.700, 0.971), (0.661, 0.968), (0.624, 0.960),
        (0.590, 0.947), (0.559, 0.929), (0.533, 0.908), (0.513, 0.883),
        (0.500, 0.855),
    ]],
}

# What the "write" / "scrie" command draws.
WRITE_TOKENS = ["U", "P", "T", "HEART"]

# UR3 working envelope, horizontal distance from the base column.
# Max is pulled in from the nominal 500 mm reach to leave margin for the wrist
# and to stay away from the fully-extended region where the arm deflects most.
UR3_REACH_MAX = 0.46
UR3_REACH_MIN = 0.15      # inside this the arm is over its own base column


def layout_text(tokens, height_m, gap_frac=0.25):
    """Scale glyphs to height_m and lay them left to right.

    Returns a flat list of strokes; each stroke is a list of (x, y) in METRES,
    relative to the word's bottom-left corner. Pure geometry - the caller maps
    this into the robot frame.
    """
    strokes = []
    advance = height_m * (1.0 + gap_frac)
    x_off = 0.0
    for tok in tokens:
        for stroke in GLYPHS[tok]:
            strokes.append([(x_off + px * height_m, py * height_m) for px, py in stroke])
        x_off += advance
    return strokes


def preflight_write(strokes, origin_xy, max_reach=UR3_REACH_MAX,
                    min_reach=UR3_REACH_MIN, area=(0.30, 0.20), angle_deg=0.0):
    """Validate a whole word BEFORE any motion. Returns a list of problems.

    An empty list means every point is reachable and inside the drawing area.
    This runs entirely offline: the alternative is discovering an unreachable
    point half way through a stroke, with the pen down.
    """
    problems = []
    ox, oy = origin_xy
    area_w, area_h = area
    worst_far = worst_near = None

    for stroke in strokes:
        for px, py in stroke:
            if not (-1e-9 <= px <= area_w + 1e-9) or not (-1e-9 <= py <= area_h + 1e-9):
                problems.append(
                    "point (%.3f, %.3f) falls outside the %.0fx%.0f mm drawing area"
                    % (px, py, area_w * 1000, area_h * 1000))
                break
            a = math.radians(angle_deg)          # the word is turned to the paper's direction
            r = math.hypot(ox + px * math.cos(a) - py * math.sin(a), oy + px * math.sin(a) + py * math.cos(a))
            if r > max_reach and (worst_far is None or r > worst_far):
                worst_far = r
            if r < min_reach and (worst_near is None or r < worst_near):
                worst_near = r

    if worst_far is not None:
        problems.append(
            "point at %.3f m exceeds the UR3 reach limit of %.3f m - move the paper closer"
            % (worst_far, max_reach))
    if worst_near is not None:
        problems.append(
            "point at %.3f m is inside the %.3f m base column keep-out - move the paper away"
            % (worst_near, min_reach))
    return problems


def safe_blend_radius(stroke, requested):
    """Clamp a blend radius to something the controller will accept.

    A blend radius at or above half the shortest segment makes the controller
    reject the ENTIRE path, not just that corner - so this is a hard clamp, and
    a stroke with no interior corner gets 0.
    """
    if len(stroke) < 3:
        return 0.0
    segs = [math.hypot(stroke[i + 1][0] - stroke[i][0],
                       stroke[i + 1][1] - stroke[i][1])
            for i in range(len(stroke) - 1)]
    positive = [d for d in segs if d > 1e-9]
    if not positive:
        return 0.0
    return max(0.0, min(requested, min(positive) * 0.49))



# -----------------------------------------------------------------------------
#  EYE-IN-HAND CAMERA CALIBRATION
#  The OAK-D rides on the arm. A rigid transform camera->tool is fitted from
#  touched points; at runtime the live tool pose folds it into the base frame.
# -----------------------------------------------------------------------------

def fit_rigid_transform(P, Q):
    """Kabsch: find R, t with Q ~= R P + t. Returns (R 3x3, t 3, rms_mm).

    Raises ValueError for fewer than 3 pairs or collinear points - both leave
    the rotation undetermined, and a silently wrong answer would send the arm
    somewhere unexpected.
    """
    P = np.asarray(P, float); Q = np.asarray(Q, float)
    if len(P) < 3 or len(Q) != len(P):
        raise ValueError("need at least 3 point pairs")
    Pc, Qc = P.mean(0), Q.mean(0)
    X, Y = P - Pc, Q - Qc
    if np.linalg.svd(X, compute_uv=False)[1] < 1e-3:          # < 1 mm spread off a line
        raise ValueError("calibration points are collinear - spread them out in 2D/3D")
    U, _, Vt = np.linalg.svd(X.T @ Y)
    d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = Qc - R @ Pc
    res = (R @ P.T).T + t - Q
    return R, t, float(np.sqrt((res ** 2).sum(1).mean())) * 1000.0


def pose_to_matrix(pose):
    """UR pose [x, y, z, rx, ry, rz] (rotation vector) -> 4x4 homogeneous matrix."""
    R, _ = cv2.Rodrigues(np.asarray(pose[3:6], float))
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = pose[:3]
    return T


def cam_point_to_base(p_cam, R_ct, t_ct, tcp_pose):
    """Camera-frame point -> base frame, via camera->tool (R_ct, t_ct) and the live tool pose."""
    p_t = np.asarray(R_ct, float) @ np.asarray(p_cam, float) + np.asarray(t_ct, float)
    return (pose_to_matrix(tcp_pose) @ np.array([p_t[0], p_t[1], p_t[2], 1.0]))[:3]


# The ROS project's cube rule, valid ONLY with the arm at Home (90,-90,90,-90,-90,0)
# and the camera looking straight down. Source: Downloads/voice - ros_detect.py
# publishes x = -y_cam + 0.125, y = -x_cam; the ACTIVE tracker.py (second copy in
# the file, the first is commented out) moves to home + (x, +y). ROS worked in
# base_link, which is the RTDE base frame rotated 180 deg about Z, so both
# components change sign: dx = y_cam - 0.125, dy = +x_cam.
HOME_RULE_X_OFFSET_M = 0.125        # the hand-tuned constant from ros_detect.py
HOME_RULE_Z_DOWN_M = 0.25           # how far below Home the arm ends (user-chosen, 2026-10-03)


def cube_target_home_rule(cube_cam_m, home_tcp_pose, x_offset_m=HOME_RULE_X_OFFSET_M,
                          z_down_m=HOME_RULE_Z_DOWN_M):
    """Target above the cube from the Home pose, ROS rule in the RTDE base frame.

    cube_cam_m: (x, y, z) metres in the camera frame (x right, y down in the image).
    Returns [x, y, z, rx, ry, rz]: Home XY shifted by the camera offset, Home Z
    lowered by z_down_m (0 = stay at Home height).
    """
    xc, yc, _ = cube_cam_m
    hx, hy, hz = home_tcp_pose[:3]
    return [hx + (yc - x_offset_m), hy + xc, hz - z_down_m] + list(home_tcp_pose[3:6])


class CubeTracker:
    # Maintains short history of detections and identifies stable (repeatedly seen) cubes

    def __init__(self, history_size=5, min_detections=3):
        # Rolling buffer — oldest detections automatically dropped
        self.history = deque(maxlen=history_size)
        # Minimum number of frames a cube must appear in to be considered stable
        self.min_detections = min_detections
        # Currently accepted stable cubes (averaged properties)
        self.stable_cubes = []

    def update(self, detections):
        # Process new frame detections and update stable list
        self.history.append(detections)

        # Not enough history → nothing is stable yet
        if len(self.history) < self.min_detections:
            self.stable_cubes = []
            return

        # No detections this frame → reset stable list
        if not detections:
            self.stable_cubes = []
            return

        stable = []
        for det in detections:
            matching = []
            # Compare current detection to all previous frames
            for frame_dets in self.history:
                for d in frame_dets:
                    # Euclidean distance in image pixels
                    dist = np.sqrt((det['center'][0] - d['center'][0])**2 +
                                   (det['center'][1] - d['center'][1])**2)
                    # 50 px ≈ reasonable match threshold for same object
                    if dist < 50:
                        matching.append(d)

            # Seen often enough → create averaged representation
            if len(matching) >= self.min_detections:
                avg_x = int(np.mean([m['center'][0] for m in matching]))
                avg_y = int(np.mean([m['center'][1] for m in matching]))
                avg_bbox = (
                    int(np.mean([m['bbox'][0] for m in matching])),
                    int(np.mean([m['bbox'][1] for m in matching])),
                    int(np.mean([m['bbox'][2] for m in matching])),
                    int(np.mean([m['bbox'][3] for m in matching]))
                )

                # Average only valid depth measurements
                depths = [m['depth_mm'] for m in matching if m['depth_mm'] is not None]
                avg_depth = np.mean(depths) if depths else None

                stable.append({
                    'center': (avg_x, avg_y),
                    'bbox': avg_bbox,
                    'depth_mm': avg_depth,
                    'z_mm': avg_depth,
                    # 3D coordinates averaged only when available
                    'x_mm': np.mean([m['x_mm'] for m in matching if m['x_mm'] is not None]) if any(m['x_mm'] is not None for m in matching) else None,
                    'y_mm': np.mean([m['y_mm'] for m in matching if m['y_mm'] is not None]) if any(m['y_mm'] is not None for m in matching) else None,
                })

        # Remove near-duplicates from stable list
        self.stable_cubes = self._remove_duplicates(stable)

    def _remove_duplicates(self, cubes):
        # Keep only one detection if two are very close (simple NMS)
        if not cubes:
            return []

        unique = [cubes[0]]
        for cube in cubes[1:]:
            is_dup = False
            for u in unique:
                dist = np.sqrt((cube['center'][0] - u['center'][0])**2 +
                               (cube['center'][1] - u['center'][1])**2)
                # 30 px — stricter than matching threshold
                if dist < 30:
                    is_dup = True
                    break
            if not is_dup:
                unique.append(cube)
        return unique


class CameraModule:
    # Manages OAK-D camera pipeline, red detection, depth estimation and visualization

    def __init__(self):
        self.device = None
        self.pipeline = None
        self.intrinsics = None                  # RGB camera calibration matrix
        self.tracker = CubeTracker()
        self.running = False
        # Latest images for GUI thread
        self.latest_rgb = None
        self.latest_mask = None
        self.latest_depth = None
        self.latest_depth_raw = None            # raw uint16 depth map

    def start(self):
        # Initialize and start RGB + stereo depth pipeline
        try:
            self.device = dai.Device()

            calibData = self.device.readCalibration()
            # Intrinsics for 640×480 RGB resolution
            self.intrinsics = calibData.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, 640, 480)

            self.pipeline = dai.Pipeline(self.device)

            # RGB camera
            cam_rgb = self.pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
            rgb_out = cam_rgb.requestOutput((640, 480), dai.ImgFrame.Type.BGR888p)
            self.q_rgb = rgb_out.createOutputQueue()

            # Mono left & right for stereo
            mono_left = self.pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
            mono_right = self.pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)

            left_out = mono_left.requestOutput((640, 400), dai.ImgFrame.Type.GRAY8)
            right_out = mono_right.requestOutput((640, 400), dai.ImgFrame.Type.GRAY8)

            # Stereo depth node
            stereo = self.pipeline.create(dai.node.StereoDepth)
            stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.DEFAULT)
            # Align depth output to RGB camera viewpoint
            stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
            stereo.setOutputSize(640, 480)

            left_out.link(stereo.left)
            right_out.link(stereo.right)

            self.q_depth = stereo.depth.createOutputQueue()

            self.pipeline.start()
            self.running = True
            return True

        except Exception as e:
            print(f"Camera start error: {e}")
            return False

    def stop(self):
        # Gracefully stop camera and release resources
        self.running = False
        if self.pipeline:
            self.pipeline.stop()
        if self.device:
            self.device.close()

    def get_frame(self):
        # Main processing loop: get frames → detect → track → annotate → return images
        if not self.running:
            return None, None, None

        try:
            # Attempt to get new RGB frame
            in_rgb = self.q_rgb.tryGet()

            # Try to update depth (keep previous if failed this cycle)
            try:
                in_depth = self.q_depth.tryGet()
                if in_depth is not None and hasattr(in_depth, 'getFrame'):
                    self.latest_depth_raw = in_depth.getFrame()  # type: ignore # uint16 depth in mm
            except:
                pass

            # No new RGB → return cached images
            if in_rgb is None:
                return self.latest_rgb, self.latest_mask, self.latest_depth

            frame = in_rgb.getCvFrame() # type: ignore
            depth_frame = self.latest_depth_raw

            # Segment red regions
            red_mask = self.detect_red_mask(frame)

            # Extract contours
            contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            raw_detections = []

            for contour in contours:
                is_cube, bbox = self.is_cube_like(contour)
                if is_cube and bbox:
                    x, y, w, h = bbox
                    center_x = x + w // 2
                    center_y = y + h // 2

                    depth_mm = None
                    x_mm = y_mm = z_mm = None

                    if depth_frame is not None:
                        depth_mm = self.get_depth_at_region(depth_frame, x, y, w, h)
                        if depth_mm is not None:
                            x_mm, y_mm, z_mm = self.pixel_to_3d(center_x, center_y, depth_mm)

                    raw_detections.append({
                        'bbox': bbox,
                        'center': (center_x, center_y),
                        'depth_mm': depth_mm,
                        'x_mm': x_mm,
                        'y_mm': y_mm,
                        'z_mm': z_mm
                    })

            # Filter detections over time
            self.tracker.update(raw_detections)

            # Annotate stable detections on RGB copy
            annotated_frame = frame.copy()
            for cube in self.tracker.stable_cubes:
                x, y, w, h = cube['bbox']
                center_x, center_y = cube['center']

                x_mm = cube.get('x_mm')
                y_mm = cube.get('y_mm')
                z_mm = cube.get('z_mm')

                # Draw bounding box, center dot, crosshair
                cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.circle(annotated_frame, (center_x, center_y), 5, (0, 0, 255), -1)
                cv2.line(annotated_frame, (center_x - 15, center_y), (center_x + 15, center_y), (0, 255, 255), 1)
                cv2.line(annotated_frame, (center_x, center_y - 15), (center_x, center_y + 15), (0, 255, 255), 1)

                if z_mm is not None:
                    # 3D position label
                    label1 = f"X:{x_mm:+.0f} Y:{y_mm:+.0f} Z:{z_mm:.0f} mm"
                    cv2.putText(annotated_frame, label1, (x, y - 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                    # Depth in meters
                    label2 = f"Depth: {z_mm/1000:.2f} m"
                    cv2.putText(annotated_frame, label2, (x, y - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)

            # Small status text on top-left
            depth_status = "OK" if depth_frame is not None else "NO DEPTH"
            info_text = f"Cubes: {len(self.tracker.stable_cubes)} | Depth: {depth_status}"
            cv2.putText(annotated_frame, info_text, (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Jet colormap visualization of depth
            depth_colormap = None
            if depth_frame is not None:
                # Scale raw depth for better visualization contrast
                depth_colormap = cv2.applyColorMap(
                    cv2.convertScaleAbs(depth_frame, alpha=0.03),
                    cv2.COLORMAP_JET
                )

            # Update cache for GUI
            self.latest_rgb = annotated_frame
            self.latest_mask = red_mask
            self.latest_depth = depth_colormap

            return annotated_frame, red_mask, depth_colormap

        except Exception as e:
            print(f"Frame processing error: {e}")
            # On error return last known good images
            return self.latest_rgb, self.latest_mask, self.latest_depth

    def detect_red_mask(self, frame):
        # Generate binary mask of red regions using HSV color space
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        # Red wraps around hue circle → two ranges needed
        lower_red1 = np.array([0, 120, 70])
        upper_red1 = np.array([10, 255, 255])

        lower_red2 = np.array([170, 120, 70])
        upper_red2 = np.array([180, 255, 255])

        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        mask = cv2.bitwise_or(mask1, mask2)

        kernel = np.ones((7, 7), np.uint8)
        # Remove small noise blobs
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        # Close small gaps inside objects
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        # Slightly expand regions to connect close fragments
        mask = cv2.dilate(mask, kernel, iterations=1)

        return mask

    def is_cube_like(self, contour, min_area=1000, aspect_ratio_tolerance=0.5):
        # Determine if contour resembles a cube (square + convex)
        area = cv2.contourArea(contour)
        if area < min_area:
            return False, None

        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = float(w) / h if h > 0 else 0

        # Aspect ratio close to 1 (±50%)
        if not (1 - aspect_ratio_tolerance < aspect_ratio < 1 + aspect_ratio_tolerance):
            return False, None

        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0

        # Reject shapes with large concavities
        if solidity < 0.6:
            return False, None

        return True, (x, y, w, h)

    def get_depth_at_region(self, depth_frame, x, y, w, h):
        # Estimate depth using median of central region (avoids edges)
        h_frame, w_frame = depth_frame.shape[:2]

        # Use inner 50% of bounding box
        margin_x = w // 4
        margin_y = h // 4

        x1 = max(0, min(x + margin_x, w_frame - 1))
        y1 = max(0, min(y + margin_y, h_frame - 1))
        x2 = max(0, min(x + w - margin_x, w_frame))
        y2 = max(0, min(y + h - margin_y, h_frame))

        roi = depth_frame[y1:y2, x1:x2]
        # Reasonable depth range for most indoor scenes (mm)
        valid_depths = roi[(roi > 100) & (roi < 10000)]

        if len(valid_depths) > 10:
            return np.median(valid_depths)
        return None

    def pixel_to_3d(self, pixel_x, pixel_y, depth_mm):
        # Back-project pixel + depth to 3D point in camera coordinate system (mm)
        if depth_mm is None or self.intrinsics is None:
            return None, None, None

        fx = self.intrinsics[0][0]
        fy = self.intrinsics[1][1]
        cx = self.intrinsics[0][2]
        cy = self.intrinsics[1][2]

        z_mm = depth_mm
        x_mm = (pixel_x - cx) * z_mm / fx
        y_mm = (pixel_y - cy) * z_mm / fy

        return x_mm, y_mm, z_mm


class RobotControlGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Robot Control with Vision")
        self.root.geometry("1600x920")
        self.root.configure(bg="#f5f5f7")

        # Select platform-appropriate fonts
        if self.root.tk.call("tk", "windowingsystem") == "aqua":
            self.default_font = ("SF Pro Text", 11)
            self.title_font = ("SF Pro Display", 20, "bold")
            self.section_font = ("SF Pro Display", 13, "bold")
            self.label_font = ("SF Pro Text", 10)
            self.small_font = ("SF Pro Text", 9)
        else:
            self.default_font = ("Segoe UI", 10)
            self.title_font = ("Segoe UI", 18, "bold")
            self.section_font = ("Segoe UI", 12, "bold")
            self.label_font = ("Segoe UI", 9)
            self.small_font = ("Segoe UI", 8)

        # Predefined robot models and their home joint positions (radians)
        self.robots: Dict[str, Dict] = {
            "UR5e #1": {
                "ip": "", "home": [-1.41, -1.57, -1.57, -1.57, 1.57, 0], "type": "UR5e",
                "outputs": {0: {"name": "LED 1", "state": False}, 1: {"name": "LED 2", "state": False}, 3: {"name": "Conveyor", "state": False}},
                "inputs": {0: {"name": "Toggle Switch 1", "state": False}, 1: {"name": "Toggle Switch 2", "state": False}, 4: {"name": "Sensor", "state": False}}
            },
            "UR5e #2": {
                "ip": "", "home": [-1.48, -1.57, -1.57, -1.57, 1.57, 0], "type": "UR5e",
                "outputs": {0: {"name": "LED 1", "state": False}, 1: {"name": "LED 2", "state": False}, 3: {"name": "Conveyor", "state": False}},
                "inputs": {0: {"name": "Toggle Switch 1", "state": False}, 1: {"name": "Toggle Switch 2", "state": False}, 4: {"name": "Sensor", "state": False}}
            },
            "UR5e #3": {
                "ip": "", "home": [-1.57, -1.57, -1.57, -1.57, 1.57, 0], "type": "UR5e",
                "outputs": {0: {"name": "LED 1", "state": False}, 1: {"name": "LED 2", "state": False}, 3: {"name": "Conveyor", "state": False}},
                "inputs": {0: {"name": "Toggle Switch 1", "state": False}, 1: {"name": "Toggle Switch 2", "state": False}, 4: {"name": "Sensor", "state": False}}
            },
            "UR5e #4": {
                "ip": "", "home": [-1.48, -1.57, -1.57, -1.57, 1.57, 0], "type": "UR5e",
                "outputs": {0: {"name": "LED 1", "state": False}, 1: {"name": "LED 2", "state": False}, 3: {"name": "Conveyor", "state": False}},
                "inputs": {0: {"name": "Toggle Switch 1", "state": False}, 1: {"name": "Toggle Switch 2", "state": False}, 4: {"name": "Sensor", "state": False}}
            },
            "UR10e": {
                "ip": "10.23.9.188", "home": [1.57, -1.57, 1.57, -1.57, -1.57, 0], "type": "UR10e",
                "outputs": {0: {"name": "LED 1", "state": False}, 1: {"name": "LED 2", "state": False}, 3: {"name": "Conveyor", "state": False}},
                "inputs": {0: {"name": "Toggle Switch 1", "state": False}, 1: {"name": "Toggle Switch 2", "state": False}, 4: {"name": "Sensor", "state": False}}
            },
            "UR3": {
                # Base pose in degrees: (-21.8, -88.66, -88.62, -91.84, 90.5, 7.28)
                # NOTE: CB3-series robot (PolyScope 3.15), unlike the e-Series above.
                # 192.168.1.40 = direct Ethernet cable to the laptop (static, set on the
                # pendant 2026-09-22). On the lab Wi-Fi network it was 10.23.9.111.
                "ip": "192.168.1.40", "home": [-0.3805, -1.5474, -1.5467, -1.6029, 1.5795, 0.1271], "type": "UR3",
                # OnRobot RG2: 0-110 mm stroke, 3-40 N grip force (the RG6 on the
                # e-Series arms is 0-160 mm / 25-120 N - do not mix the two up).
                "gripper": {"model": "RG2", "max_mm": 110.0, "max_force_n": 40.0},
                # Paper on the -X side of the base, measured and written on 2026-11-11
                # (see ur3_paper_setup.json). Pen-tip pose (275 mm TCP) at the word's
                # bottom-left, 25 mm ABOVE the paper: a safe hover. The paper's long
                # edge points 98 deg in the base frame, so the word is rotated by that.
                # The old +X-side origin (0.2235, -0.1424) ran off the table - into a
                # chair on 2026-11-11 - do not go back to it.
                "paper_origin": [-0.2960, -0.0888, -0.0392, 1.132, 2.890, 0.143],
                "paper_angle_deg": 98.0,
                "outputs": {0: {"name": "LED 1", "state": False}, 1: {"name": "LED 2", "state": False}, 3: {"name": "Conveyor", "state": False}},
                "inputs": {0: {"name": "Toggle Switch 1", "state": False}, 1: {"name": "Toggle Switch 2", "state": False}, 4: {"name": "Sensor", "state": False}}
            }
        }

        # Soft workspace limits — used to block dangerous moves
        # Jog limits, as an offset from tcp_reference. These are per-robot: the
        # original +/-0.45 m box is wider than a UR3's entire 500 mm reach, so it
        # could never actually block anything on this arm. The e-Series entries
        # keep their historical values so their behaviour is unchanged.
        self.DEFAULT_WORKSPACE = {
            'x_min': -0.45, 'x_max': 0.45,
            'y_min': -0.45, 'y_max': 0.45,
            'z_min': -0.38, 'z_max': 0.38
        }
        self.UR3_WORKSPACE = {
            'x_min': -0.25, 'x_max': 0.25,
            'y_min': -0.25, 'y_max': 0.25,
            'z_min': -0.20, 'z_max': 0.20
        }
        self.workspace_limits = dict(self.DEFAULT_WORKSPACE)
        self.safety_margin = 0.05           # extra safety buffer around limits

        # Connection & robot state
        self.current_robot: Optional[str] = None
        self.connected = False
        self.rtde_control: Optional[RTDEControlInterface] = None
        self.rtde_receive: Optional[RTDEReceiveInterface] = None
        self.rtde_io: Optional[RTDEIOInterface] = None

        # GUI slider groups
        self.joint_sliders: List[Dict] = []
        self.tcp_sliders: List[Dict] = []
        
        # I/O widget dictionaries
        self.output_widgets: Dict = {}
        self.input_widgets: Dict = {}

        # Rate limiting for command sending
        self.last_joint_update = 0.0
        self.last_tcp_update = 0.0
        self.update_interval = 0.1          # seconds — smoother than 0.8 s

        # TCP pose used as zero/reference point (set after homing)
        self.tcp_reference: Optional[List[float]] = None

        # Speed scaling factor (0.05–0.3)
        self.speed_multiplier = 0.15

        # Step sizes for increment buttons
        self.tcp_increment = 0.01           # 1 cm
        self.joint_increment = 0.01         # ~0.57°

        # ── Voice control ────────────────────────────────────────
        self.voice_active = False
        # Speech-recognition language. Romanian results are normalised into the
        # English command tokens by normalize_romanian(); English passes through.
        # Defaults to ENGLISH, exactly like the original recognize_google(audio).
        # Romanian is one press of the RO/EN button away. Defaulting to ro-RO
        # made every English command unrecognisable - "up" never matched.
        self.voice_language = "en-US"     # "en-US" or "ro-RO", toggled in the UI
        self.saved_points: List[str] = []
        self.recognizer = sr.Recognizer()
        self.recognizer.energy_threshold = 150
        self.mic: Optional[sr.Microphone] = None
        self.voice_thread: Optional[threading.Thread] = None
        self.update_position_flag = False
        self.position_thread: Optional[threading.Thread] = None
        
        # I/O polling thread
        self.io_update_flag = False
        self.io_thread: Optional[threading.Thread] = None

        # ── Teach & replay feature ───────────────────────────────
        self.saved_movements: List[Dict] = []   # list of {'type': 'movel'/'movej', 'data': [...]}
        self.is_replaying = False
        self.replay_loop = False           # repeat the saved movements until STOP

        # ── Gripper (OnRobot RG, fired via RTDE sendCustomScript) ─
        # Limits differ per gripper model, so they live per-robot in self.robots
        # under "gripper". Robots without that key keep the historical values, so
        # nothing changes for the arms whose gripper model has not been confirmed.
        self.DEFAULT_GRIPPER = {"model": "RG", "max_mm": 120.0, "max_force_n": 120.0}
        self.GRIPPER_OPEN_MM = self.DEFAULT_GRIPPER["max_mm"]      # max width (mm), for clamping
        self.GRIPPER_MAX_FORCE_N = self.DEFAULT_GRIPPER["max_force_n"]   # max grip force (N)
        self.saved_grip = {'open': 80.0, 'close': 30.0, 'force': 40.0}  # session-only; used by voice
        self.gripper_open_slider = None
        self.gripper_close_slider = None
        self.gripper_force_entry = None
        self.gripper_saved_label = None
        self.gripper_widgets: List = []                    # interactive widgets locked in voice mode

        # Voice keyword → axis & direction mapping
        # Standard UR robot base frame: X=forward/back, Y=left/right, Z=up/down
        # Axes are ROBOT-RELATIVE, resolved against wherever the arm is currently
        # pointing - NOT the fixed base frame. Hardcoding base X/Y only ever matched
        # the operator's sense of direction while the base joint sat near -90 deg
        # (the UR5e homes); the UR3 homes at -21.8 deg, which put "forward" ~47 deg
        # off from where the arm actually points.
        #   'radial'     = horizontal, along the line from the base column to the TCP
        #   'tangential' = horizontal, perpendicular to radial (+1 = operator's left)
        #   'z'          = world Z, unaffected by base rotation
        self.axis_map: Dict[str, Tuple[str, int]] = {
            "forward": ("radial", 1),        # away from the base column
            "backward": ("radial", -1),      # toward the base column
            "back": ("radial", -1),
            "left": ("tangential", 1),
            "right": ("tangential", -1),
            # NOTE: "write" was here as a mis-transcription alias for "right".
            # It is deliberately gone - "write" is now the pencil command, and a
            # jog fall-through would drag the pen across the paper. Use "right".
            "up": ("z", 1),
            "down": ("z", -1)
        }

        # Below this radius (m) the TCP is too near the base axis for the heading
        # to be meaningful, so radial/tangential commands are refused.
        self.min_heading_radius = 0.05

        # -- Pencil writing --------------------------------------
        # The paper frame is deliberately SEPARATE from tcp_reference.
        # tcp_reference is re-captured on every home, so anchoring the paper to
        # it would silently move the drawing plane under the pen. None means
        # "not calibrated" and blocks writing outright.
        self.paper_origin: Optional[List[float]] = None
        self.paper_angle_deg = 0.0         # direction of the written line in the base frame (0 = +X)
        self.pen_length_m = 0.275         # flange -> pencil tip (measured: 27.5 cm), for setTcp
        self.pen_payload_kg = 0.30         # pencil + spring holder
        self.letter_height_m = 0.040
        self.pen_lift_m = 0.005            # travel height between strokes
        self.rehearse_lift_m = 0.025       # dry-run height above the paper
        self.write_speed = 0.05            # m/s while inking - NOT the jog slider,
        self.write_accel = 0.30            # which would give ~4.5 mm/s
        self.write_blend_m = 0.002
        self.write_area = (0.30, 0.20)

        # One RTDEControlInterface is shared by jog, replay, gripper and write,
        # and it is not thread-safe. Every motion producer must hold this lock.
        self.motion_lock = threading.Lock()
        self.abort_flag = threading.Event()
        self.write_thread: Optional[threading.Thread] = None

        # -- Jog engine (v2) ---------------------------------------
        # v1 spawned a thread per slider tick, each firing an async move that
        # preempted the last, and after every move called .set() on the OTHER
        # sliders - which in Tk fires their handlers, so every TCP move was
        # answered by a moveJ back toward where it started. One worker that only
        # ever executes the latest target, plus a sync guard, fix both.
        self._syncing_sliders = False           # True while code (not the user) sets a slider
        self._last_user_slider_touch = 0.0
        self._last_q: Optional[List[float]] = None      # cached by the position loop
        self._last_tcp: Optional[List[float]] = None
        self.max_joint_jump_rad = math.radians(30)      # leash: one command may not ask
        self.max_tcp_jump_m = 0.10                       # for more than this from where the arm IS
        self._jog_target = None
        self._jog_cv = threading.Condition()
        self._jog_thread: Optional[threading.Thread] = None
        self._closing = False                   # set by on_close; workers must stop
        self.jog_pace_s = 0.20                  # min gap between jog moves during a drag
        self._last_sent_target = None           # (kind, values) - deadband reference
        # Jog dynamics in the order ur_rtde takes them: (speed, acceleration).
        # v1 passed the two the other way round, so these are the values the
        # robot has ALWAYS received. Behaviour is unchanged; the code is now honest.
        self.JOG_TCP_SPEED, self.JOG_TCP_ACCEL = 0.08, 0.03        # m/s, m/s^2   (x multiplier)
        self.JOG_JOINT_SPEED, self.JOG_JOINT_ACCEL = 0.5, 0.8      # rad/s, rad/s^2
        self.tcp_step_options = {"1 mm": 0.001, "5 mm": 0.005, "10 mm": 0.010, "5 cm": 0.050}
        self.joint_step_options = {"0.5°": math.radians(0.5), "1°": math.radians(1.0),
                                   "5°": math.radians(5.0)}
        self.joint_increment = math.radians(1.0)         # 1 deg default (was 0.01 rad = 0.57 deg)

        # Camera handler instance
        self.camera = CameraModule()

        # Eye-in-hand calibration (camera->tool), fitted from touched points and
        # persisted next to the app. go_to_cube hovers this far above the cube.
        self.cube_hover_m = 0.08
        self.camera_calib = {"R": None, "t": None, "rms_mm": None, "samples": []}
        self._cube_snapshot = None
        self._load_camera_calib()
        self.camera_active = False
        self.camera_thread: Optional[threading.Thread] = None

        # UI styling colors (light macOS-like theme)
        self.colors = {
            'bg': '#f5f5f7',
            'card_bg': '#ffffff',
            'border': '#d1d1d6',
            'text': '#1d1d1f',
            'text_secondary': '#86868b',
            'accent': '#007aff',
            'accent_hover': '#0051d5',
            'success': '#34c759',
            'danger': '#ff3b30',
            'warning': '#ff9500',
            'slider_track': '#e5e5ea',
            'slider_fill': '#007aff'
        }

        # Build entire GUI
        self.create_interface()
        self.root.bind("<Escape>", lambda e: self.abort_motion())
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._ensure_jog_worker()

    # ────────────────────────────────────────────────────────────────
    #                  GUI Construction Methods
    # ────────────────────────────────────────────────────────────────

    def create_interface(self):
        # Create main window layout: header + connection bar + 3-column content
        main = tk.Frame(self.root, bg=self.colors['bg'])
        main.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)

        self.create_header(main)
        self.create_connection_card(main)

        # Three-column layout
        content_container = tk.Frame(main, bg=self.colors['bg'])
        content_container.pack(fill=tk.BOTH, expand=True, pady=(10, 0))

        # Left: Joint jogging
        left_panel = tk.Frame(content_container, bg=self.colors['bg'])
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        self.create_joint_control(left_panel)

        # Center: TCP jogging + save/replay
        middle_panel = tk.Frame(content_container, bg=self.colors['bg'])
        middle_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(5, 5))
        self.create_tcp_control(middle_panel)

        # Right: Camera displays (smaller)
        right_panel = tk.Frame(content_container, bg=self.colors['bg'], width=300)
        right_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=False, padx=(5, 5))
        right_panel.pack_propagate(False)  # Maintain fixed width
        self.create_camera_panel(right_panel)
        
        # Far Right: Digital I/O (larger)
        io_panel = tk.Frame(content_container, bg=self.colors['bg'])
        io_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(5, 0))
        self.create_io_panel(io_panel)

    def create_header(self, parent: tk.Frame):
        # Top bar with title and connection status dot + text
        header = tk.Frame(parent, bg=self.colors['bg'])
        header.pack(fill=tk.X, pady=(0, 10))

        tk.Label(header, text="Robot Control with Vision",
                 font=self.title_font,
                 fg=self.colors['text'],
                 bg=self.colors['bg']).pack(side=tk.LEFT)

        status_frame = tk.Frame(header, bg=self.colors['bg'])
        status_frame.pack(side=tk.RIGHT)

        # Small colored dot showing connection state
        self.status_dot = tk.Canvas(status_frame, width=10, height=10,
                                    bg=self.colors['bg'], highlightthickness=0)
        self.status_dot.pack(side=tk.LEFT, padx=(0, 6))
        self.status_dot.create_oval(1, 1, 9, 9, fill=self.colors['text_secondary'], outline="")

        self.status_text = tk.Label(status_frame, text="Disconnected",
                                    font=self.small_font,
                                    fg=self.colors['text_secondary'],
                                    bg=self.colors['bg'])
        self.status_text.pack(side=tk.LEFT)

    def create_connection_card(self, parent: tk.Frame):
        # Horizontal bar with robot selection, IP, connect button, toggles, speed
        card = tk.Frame(parent, bg=self.colors['card_bg'],
                        highlightbackground=self.colors['border'],
                        highlightthickness=1)
        card.pack(fill=tk.X, pady=(0, 10))

        inner = tk.Frame(card, bg=self.colors['card_bg'])
        inner.pack(fill=tk.X, padx=15, pady=12)

        row = tk.Frame(inner, bg=self.colors['card_bg'])
        row.pack(fill=tk.X, pady=(0, 8))

        # Robot model dropdown
        robot_frame = tk.Frame(row, bg=self.colors['card_bg'])
        robot_frame.pack(side=tk.LEFT, padx=(0, 15))

        tk.Label(robot_frame, text="Robot", font=self.label_font,
                 fg=self.colors['text'], bg=self.colors['card_bg']).pack(anchor=tk.W, pady=(0, 4))

        self.robot_var = tk.StringVar()
        self.robot_menu = ttk.Combobox(robot_frame, textvariable=self.robot_var,
                                       values=list(self.robots.keys()),
                                       state="readonly", width=12, font=self.default_font)
        self.robot_menu.pack()
        self.robot_menu.bind("<<ComboboxSelected>>", self.on_robot_selected)

        # Open ready for the UR3 - it is the arm this build is aimed at. The
        # other robots stay in the list, they are just not the default.
        # Deferred to the event loop: on_robot_selected touches the IP entry and
        # the gripper widgets, which are built later in create_interface().
        if "UR3" in self.robots:
            self.robot_var.set("UR3")
            self.root.after(0, lambda: self.on_robot_selected(None))

        # IP address input
        ip_frame = tk.Frame(row, bg=self.colors['card_bg'])
        ip_frame.pack(side=tk.LEFT, padx=(0, 15))

        tk.Label(ip_frame, text="IP Address", font=self.label_font,
                 fg=self.colors['text'], bg=self.colors['card_bg']).pack(anchor=tk.W, pady=(0, 4))

        self.ip_entry = tk.Entry(ip_frame, width=15, font=self.default_font,
                                 bg='white', fg=self.colors['text'],
                                 relief=tk.SOLID, borderwidth=1,
                                 highlightbackground=self.colors['border'],
                                 highlightcolor=self.colors['accent'],
                                 highlightthickness=1)
        self.ip_entry.pack(ipady=4, ipadx=6)
        self.ip_entry.config(state="disabled")

        # Connect / Disconnect button
        btn_frame = tk.Frame(row, bg=self.colors['card_bg'])
        btn_frame.pack(side=tk.LEFT, padx=(0, 15))

        tk.Label(btn_frame, text=" ", font=self.label_font,
                 bg=self.colors['card_bg']).pack(pady=(0, 4))

        self.connect_btn = tk.Button(btn_frame, text="Connect",
                                     font=self.label_font,
                                     bg=self.colors['accent'],
                                     fg='white',
                                     activebackground=self.colors['accent_hover'],
                                     activeforeground='white',
                                     relief=tk.FLAT,
                                     cursor='hand2',
                                     state='disabled',
                                     command=self.toggle_connection)
        self.connect_btn.pack(ipadx=15, ipady=5)

        # Camera on/off toggle
        camera_frame = tk.Frame(row, bg=self.colors['card_bg'])
        camera_frame.pack(side=tk.LEFT, padx=(0, 15))

        tk.Label(camera_frame, text="Camera", font=self.label_font,
                 fg=self.colors['text'], bg=self.colors['card_bg']).pack(anchor=tk.W, pady=(0, 4))

        self.camera_toggle = tk.Button(camera_frame, text="OFF",
                                       font=self.label_font,
                                       bg=self.colors['text_secondary'],
                                       fg='white',
                                       activebackground=self.colors['text_secondary'],
                                       activeforeground='white',
                                       relief=tk.FLAT,
                                       cursor='hand2',
                                       width=8,
                                       command=self.toggle_camera)
        self.camera_toggle.pack(ipady=5)

        # Voice control toggle (disabled until connected)
        voice_frame = tk.Frame(row, bg=self.colors['card_bg'])
        voice_frame.pack(side=tk.LEFT, padx=(0, 15))

        tk.Label(voice_frame, text="Voice Control", font=self.label_font,
                 fg=self.colors['text'], bg=self.colors['card_bg']).pack(anchor=tk.W, pady=(0, 4))

        voice_row = tk.Frame(voice_frame, bg=self.colors['card_bg'])
        voice_row.pack()

        self.voice_toggle = tk.Button(voice_row, text="OFF",
                                      font=self.label_font,
                                      bg=self.colors['text_secondary'],
                                      fg='white',
                                      activebackground=self.colors['text_secondary'],
                                      activeforeground='white',
                                      relief=tk.FLAT,
                                      cursor='hand2',
                                      state='disabled',
                                      width=8,
                                      command=self.toggle_voice_control)
        self.voice_toggle.pack(side=tk.LEFT, ipady=5)

        # Recognition language. Romanian is the default; EN keeps the original
        # English grammar working unchanged.
        self.voice_lang_btn = tk.Button(voice_row, text="EN",
                                        font=self.label_font,
                                        bg=self.colors['accent'],
                                        fg='white',
                                        activebackground=self.colors['accent_hover'],
                                        activeforeground='white',
                                        relief=tk.FLAT,
                                        cursor='hand2',
                                        width=4,
                                        command=self.toggle_voice_language)
        self.voice_lang_btn.pack(side=tk.LEFT, padx=(4, 0), ipady=5)

        # STOP + jog step sizes, far right of the header. STOP has no preconditions:
        # a stop button that needs a state to be pressable is not a stop button.
        stop_frame = tk.Frame(row, bg=self.colors['card_bg'])
        stop_frame.pack(side=tk.RIGHT, padx=(15, 0))
        self.stop_btn = tk.Button(stop_frame, text="STOP", font=self.section_font,
                                  bg=self.colors['danger'], fg='white',
                                  activebackground='#cc0000', activeforeground='white',
                                  relief=tk.FLAT, cursor='hand2', width=8,
                                  command=self.abort_motion)
        self.stop_btn.pack(ipady=6)
        tk.Label(stop_frame, text="Esc", font=self.small_font,
                 fg=self.colors['text_secondary'], bg=self.colors['card_bg']).pack()

        step_frame = tk.Frame(row, bg=self.colors['card_bg'])
        step_frame.pack(side=tk.RIGHT, padx=(15, 0))
        tk.Label(step_frame, text="Step", font=self.label_font,
                 fg=self.colors['text'], bg=self.colors['card_bg']).pack(anchor=tk.W, pady=(0, 4))
        step_row = tk.Frame(step_frame, bg=self.colors['card_bg'])
        step_row.pack()
        self.tcp_step_box = ttk.Combobox(step_row, values=list(self.tcp_step_options),
                                         state="readonly", width=6, font=self.small_font)
        self.tcp_step_box.set("10 mm")
        self.tcp_step_box.bind("<<ComboboxSelected>>",
                               lambda e: self.set_tcp_step(self.tcp_step_box.get()))
        self.tcp_step_box.pack(side=tk.LEFT)
        self.joint_step_box = ttk.Combobox(step_row, values=list(self.joint_step_options),
                                           state="readonly", width=5, font=self.small_font)
        self.joint_step_box.set("1°")
        self.joint_step_box.bind("<<ComboboxSelected>>",
                                 lambda e: self.set_joint_step(self.joint_step_box.get()))
        self.joint_step_box.pack(side=tk.LEFT, padx=(4, 0))

        # Speed slider (affects acceleration & velocity scaling)
        speed_frame = tk.Frame(row, bg=self.colors['card_bg'])
        speed_frame.pack(side=tk.LEFT)

        tk.Label(speed_frame, text="Speed", font=self.label_font,
                 fg=self.colors['text'], bg=self.colors['card_bg']).pack(anchor=tk.W, pady=(0, 4))

        speed_container = tk.Frame(speed_frame, bg=self.colors['card_bg'])
        speed_container.pack()

        self.speed_slider = tk.Scale(speed_container, from_=0.05, to=0.3, resolution=0.05,
                                     orient=tk.HORIZONTAL,
                                     font=self.small_font,
                                     bg=self.colors['card_bg'],
                                     fg=self.colors['text_secondary'],
                                     troughcolor=self.colors['slider_track'],
                                     activebackground=self.colors['accent'],
                                     highlightthickness=0,
                                     relief=tk.FLAT,
                                     borderwidth=0,
                                     showvalue=False,
                                     length=100,
                                     sliderlength=12,
                                     sliderrelief=tk.FLAT,
                                     command=self.update_speed)
        self.speed_slider.set(0.15)
        self.speed_slider.pack(side=tk.LEFT)

        self.speed_label = tk.Label(speed_container, text="15%",
                                    font=self.small_font,
                                    fg=self.colors['text_secondary'],
                                    bg=self.colors['card_bg'],
                                    width=4)
        self.speed_label.pack(side=tk.LEFT, padx=(3, 0))
        # What the percentage actually means at the tool and at the joints.
        self.speed_readout = tk.Label(speed_container,
                                      text=self.speed_readout_text(self.speed_multiplier),
                                      font=self.small_font,
                                      fg=self.colors['text_secondary'],
                                      bg=self.colors['card_bg'])
        self.speed_readout.pack(anchor=tk.W)

        # Small instruction text below controls
        self.info_label = tk.Label(inner, text="Select a robot to begin",
                                   font=self.small_font,
                                   fg=self.colors['text_secondary'],
                                   bg=self.colors['card_bg'])
        self.info_label.pack(anchor=tk.W)

    # ────────────────────────────────────────────────────────────────
    #                  Joint Control Panel
    # ────────────────────────────────────────────────────────────────

    def create_joint_control(self, parent: tk.Frame):
        # Build left panel with joint position sliders and Home button
        card = tk.Frame(parent, bg=self.colors['card_bg'],
                        highlightbackground=self.colors['border'],
                        highlightthickness=1)
        card.pack(fill=tk.BOTH, expand=True)

        inner = tk.Frame(card, bg=self.colors['card_bg'])
        inner.pack(fill=tk.BOTH, expand=True, padx=15, pady=12)

        header = tk.Frame(inner, bg=self.colors['card_bg'])
        header.pack(fill=tk.X, pady=(0, 10))

        tk.Label(header, text="Joint Control", font=self.section_font,
                 fg=self.colors['text'], bg=self.colors['card_bg']).pack(side=tk.LEFT)

        self.home_btn = tk.Button(header, text="⌂ Home",
                                  font=self.label_font,
                                  bg=self.colors['success'],
                                  fg='white',
                                  activebackground='#28a745',
                                  activeforeground='white',
                                  relief=tk.FLAT,
                                  cursor='hand2',
                                  command=self.go_to_home)
        self.home_btn.pack(side=tk.RIGHT, ipadx=10, ipady=4)

        sliders_frame = tk.Frame(inner, bg=self.colors['card_bg'])
        sliders_frame.pack(fill=tk.BOTH, expand=True)

        joint_names = ["Base", "Shoulder", "Elbow", "Wrist 1", "Wrist 2", "Wrist 3"]
        for i, name in enumerate(joint_names):
            self.create_slider(sliders_frame, i, name)

    def create_slider(self, parent: tk.Frame, joint_num: int, joint_name: str):
        # Single joint slider with ± buttons, value display, and ±180° marks
        container = tk.Frame(parent, bg=self.colors['card_bg'])
        container.pack(fill=tk.X, pady=4)

        label_row = tk.Frame(container, bg=self.colors['card_bg'])
        label_row.pack(fill=tk.X, pady=(0, 3))

        tk.Label(label_row, text=f"{joint_name}",
                 font=self.label_font, fg=self.colors['text'],
                 bg=self.colors['card_bg']).pack(side=tk.LEFT)

        value_label = tk.Label(label_row, text="0.0° (0.00 rad)",
                               font=self.small_font,
                               fg=self.colors['text_secondary'],
                               bg=self.colors['card_bg'])
        value_label.pack(side=tk.RIGHT)

        slider_row = tk.Frame(container, bg=self.colors['card_bg'])
        slider_row.pack(fill=tk.X)

        # − button (small step decrement)
        dec_btn = tk.Button(slider_row, text="◀",
                            font=self.small_font,
                            bg=self.colors['card_bg'],
                            fg=self.colors['accent'],
                            relief=tk.FLAT,
                            cursor='hand2',
                            width=2,
                            command=lambda: self.increment_joint(joint_num, -self.joint_increment))
        dec_btn.pack(side=tk.LEFT, padx=(0, 5))

        slider = tk.Scale(slider_row, from_=-6.28, to=6.28, resolution=0.01,
                          orient=tk.HORIZONTAL,
                          font=self.small_font,
                          bg=self.colors['card_bg'],
                          fg=self.colors['text_secondary'],
                          troughcolor=self.colors['slider_track'],
                          activebackground=self.colors['accent'],
                          highlightthickness=0,
                          relief=tk.FLAT,
                          borderwidth=0,
                          showvalue=False,
                          length=200,
                          sliderlength=16,
                          sliderrelief=tk.FLAT,
                          command=lambda v: self.update_joint_value(joint_num, v, value_label))
        slider.set(0)
        slider.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # + button (small step increment)
        inc_btn = tk.Button(slider_row, text="▶",
                            font=self.small_font,
                            bg=self.colors['card_bg'],
                            fg=self.colors['accent'],
                            relief=tk.FLAT,
                            cursor='hand2',
                            width=2,
                            command=lambda: self.increment_joint(joint_num, self.joint_increment))
        inc_btn.pack(side=tk.LEFT, padx=(5, 0))

        limit_row = tk.Frame(container, bg=self.colors['card_bg'])
        limit_row.pack(fill=tk.X, pady=(1, 0))

        tk.Label(limit_row, text="-360°", font=("Segoe UI", 7),
                 fg=self.colors['text_secondary'],
                 bg=self.colors['card_bg']).pack(side=tk.LEFT, padx=(25, 0))

        tk.Label(limit_row, text="360°", font=("Segoe UI", 7),
                 fg=self.colors['text_secondary'],
                 bg=self.colors['card_bg']).pack(side=tk.RIGHT, padx=(0, 25))

        # Store slider components for later access
        self.joint_sliders.append({
            'slider': slider,
            'label': value_label,
            'dec_btn': dec_btn,
            'inc_btn': inc_btn
        })

    def increment_joint(self, joint_num: int, delta: float):
        # Small-step adjustment of joint slider via ± buttons
        current = self.joint_sliders[joint_num]['slider'].get()
        new_value = max(-6.28, min(6.28, current + delta))
        self.joint_sliders[joint_num]['slider'].set(new_value)

    # ────────────────────────────────────────────────────────────────
    #                  TCP Control Panel
    # ────────────────────────────────────────────────────────────────

    def create_tcp_control(self, parent: tk.Frame):
        # Middle panel: TCP offset sliders, current pose display, save/replay buttons
        card = tk.Frame(parent, bg=self.colors['card_bg'],
                        highlightbackground=self.colors['border'],
                        highlightthickness=1)
        card.pack(fill=tk.BOTH, expand=True)

        inner = tk.Frame(card, bg=self.colors['card_bg'])
        inner.pack(fill=tk.BOTH, expand=True, padx=15, pady=12)

        header = tk.Frame(inner, bg=self.colors['card_bg'])
        header.pack(fill=tk.X, pady=(0, 10))

        tk.Label(header, text="TCP Position & Rotation", font=self.section_font,
                 fg=self.colors['text'], bg=self.colors['card_bg']).pack(side=tk.LEFT)

        # Save / Replay / Clear controls
        save_replay_frame = tk.Frame(header, bg=self.colors['card_bg'])
        save_replay_frame.pack(side=tk.RIGHT)

        # Choose moveL or moveJ when saving
        self.movement_type_var = tk.StringVar(value="movel")
        movement_dropdown = ttk.Combobox(save_replay_frame, textvariable=self.movement_type_var,
                                         values=["movel", "movej"],
                                         state="readonly", width=6, font=self.small_font)
        movement_dropdown.pack(side=tk.LEFT, padx=(0, 5))

        self.save_point_btn = tk.Button(save_replay_frame, text="💾 Save",
                                        font=self.small_font,
                                        bg=self.colors['accent'],
                                        fg='white',
                                        activebackground=self.colors['accent_hover'],
                                        activeforeground='white',
                                        relief=tk.FLAT,
                                        cursor='hand2',
                                        state='disabled',
                                        command=self.save_current_position)
        self.save_point_btn.pack(side=tk.LEFT, ipadx=8, ipady=3, padx=(0, 5))

        self.replay_btn = tk.Button(save_replay_frame, text="▶ Replay",
                                    font=self.small_font,
                                    bg=self.colors['success'],
                                    fg='white',
                                    activebackground='#28a745',
                                    activeforeground='white',
                                    relief=tk.FLAT,
                                    cursor='hand2',
                                    state='disabled',
                                    command=self.replay_movements)
        self.replay_btn.pack(side=tk.LEFT, ipadx=8, ipady=3, padx=(0, 5))

        # Loop: replay the saved movements again and again until STOP.
        self.replay_loop_var = tk.BooleanVar(value=False)
        tk.Checkbutton(save_replay_frame, text="Loop", variable=self.replay_loop_var,
                       font=self.label_font, fg=self.colors['text'], bg=self.colors['card_bg'],
                       activebackground=self.colors['card_bg'], selectcolor='white',
                       command=lambda: self.set_replay_loop(self.replay_loop_var.get())
                       ).pack(side=tk.LEFT, padx=(0, 5))

        self.clear_points_btn = tk.Button(save_replay_frame, text="🗑",
                                          font=self.small_font,
                                          bg=self.colors['danger'],
                                          fg='white',
                                          activebackground='#cc0000',
                                          activeforeground='white',
                                          relief=tk.FLAT,
                                          cursor='hand2',
                                          state='disabled',
                                          command=self.clear_saved_movements)
        self.clear_points_btn.pack(side=tk.LEFT, ipadx=8, ipady=3)

        sliders_frame = tk.Frame(inner, bg=self.colors['card_bg'])
        sliders_frame.pack(fill=tk.BOTH, expand=True)

        # Only X/Y/Z offsets — rotation is frozen from reference pose
        tcp_params = [
            ("X", "m", -0.4, 0.4, 0.001),
            ("Y", "m", -0.4, 0.4, 0.001),
            ("Z", "m", -0.3, 0.3, 0.001),
        ]

        for param, unit, min_val, max_val, resolution in tcp_params:
            self.create_tcp_slider(sliders_frame, param, unit, min_val, max_val, resolution)

        # Note: rotation sliders intentionally commented out / removed
        # rotation_params = [("RX", "rad", -3.14, 3.14, 0.01), ...]
        # (code was here but is now disabled for safety/simplicity)

        # Display current robot TCP pose
        tk.Label(inner, text="Current Position", font=self.small_font,
                 fg=self.colors['text_secondary'],
                 bg=self.colors['card_bg']).pack(anchor=tk.W, pady=(10, 5))

        self.tcp_display = tk.Text(inner, height=3, font=("Menlo", 8),
                                   bg='#fafafa', fg=self.colors['text'],
                                   relief=tk.SOLID, borderwidth=1,
                                   highlightbackground=self.colors['border'],
                                   highlightthickness=1,
                                   padx=8, pady=6)
        self.tcp_display.pack(fill=tk.X)
        self.tcp_display.insert("1.0", "Not connected")
        self.tcp_display.config(state="disabled")

        # Saved movements list
        tk.Label(inner, text="Saved Movements", font=self.small_font,
                 fg=self.colors['text_secondary'],
                 bg=self.colors['card_bg']).pack(anchor=tk.W, pady=(10, 5))

        self.saved_movements_display = tk.Text(inner, height=4, font=("Menlo", 8),
                                               bg='#fafafa', fg=self.colors['text'],
                                               relief=tk.SOLID, borderwidth=1,
                                               highlightbackground=self.colors['border'],
                                               highlightthickness=1,
                                               padx=8, pady=6)
        self.saved_movements_display.pack(fill=tk.X)
        self.saved_movements_display.insert("1.0", "No movements saved")
        self.saved_movements_display.config(state="disabled")

        # Voice command feedback area
        tk.Label(inner, text="Voice Commands", font=self.small_font,
                 fg=self.colors['text_secondary'],
                 bg=self.colors['card_bg']).pack(anchor=tk.W, pady=(10, 5))

        self.voice_display = tk.Text(inner, height=2, font=("Menlo", 8),
                                     bg='#fafafa', fg=self.colors['text'],
                                     relief=tk.SOLID, borderwidth=1,
                                     highlightbackground=self.colors['border'],
                                     highlightthickness=1,
                                     padx=8, pady=6)
        self.voice_display.pack(fill=tk.X)
        self.voice_display.insert("1.0", "Voice control inactive")
        self.voice_display.config(state="disabled")

    def create_tcp_slider(self, parent: tk.Frame, label: str, unit: str,
                          min_val: float, max_val: float, resolution: float):
        """Create one TCP offset slider (X/Y/Z only) with ± buttons."""
        container = tk.Frame(parent, bg=self.colors['card_bg'])
        container.pack(fill=tk.X, pady=4)

        label_row = tk.Frame(container, bg=self.colors['card_bg'])
        label_row.pack(fill=tk.X, pady=(0, 3))

        tk.Label(label_row, text=f"{label} (from zero)",
                 font=self.label_font, fg=self.colors['text'],
                 bg=self.colors['card_bg']).pack(side=tk.LEFT)

        value_label = tk.Label(label_row, text=f"0.000 {unit}",
                               font=self.small_font,
                               fg=self.colors['text_secondary'],
                               bg=self.colors['card_bg'])
        value_label.pack(side=tk.RIGHT)

        slider_row = tk.Frame(container, bg=self.colors['card_bg'])
        slider_row.pack(fill=tk.X)

        tcp_idx = len(self.tcp_sliders)
        dec_btn = tk.Button(slider_row, text="◀",
                            font=self.small_font,
                            bg=self.colors['card_bg'],
                            fg=self.colors['accent'],
                            relief=tk.FLAT,
                            cursor='hand2',
                            width=2,
                            command=lambda: self.increment_tcp(tcp_idx, -self.tcp_increment))
        dec_btn.pack(side=tk.LEFT, padx=(0, 5))

        slider = tk.Scale(slider_row, from_=min_val, to=max_val, resolution=resolution,
                          orient=tk.HORIZONTAL,
                          font=self.small_font,
                          bg=self.colors['card_bg'],
                          fg=self.colors['text_secondary'],
                          troughcolor=self.colors['slider_track'],
                          activebackground=self.colors['accent'],
                          highlightthickness=0,
                          relief=tk.FLAT,
                          borderwidth=0,
                          showvalue=False,
                          length=200,
                          sliderlength=16,
                          sliderrelief=tk.FLAT,
                          command=lambda v: self.update_tcp_value(label, v, value_label, unit))
        slider.set(0)
        slider.pack(side=tk.LEFT, fill=tk.X, expand=True)

        inc_btn = tk.Button(slider_row, text="▶",
                            font=self.small_font,
                            bg=self.colors['card_bg'],
                            fg=self.colors['accent'],
                            relief=tk.FLAT,
                            cursor='hand2',
                            width=2,
                            command=lambda: self.increment_tcp(tcp_idx, self.tcp_increment))
        inc_btn.pack(side=tk.LEFT, padx=(5, 0))

        limit_row = tk.Frame(container, bg=self.colors['card_bg'])
        limit_row.pack(fill=tk.X, pady=(1, 0))

        tk.Label(limit_row, text=f"{min_val:.2f}{unit}", font=("Segoe UI", 7),
                 fg=self.colors['text_secondary'],
                 bg=self.colors['card_bg']).pack(side=tk.LEFT, padx=(25, 0))
        tk.Label(limit_row, text=f"{max_val:.2f}{unit}", font=("Segoe UI", 7),
                 fg=self.colors['text_secondary'],
                 bg=self.colors['card_bg']).pack(side=tk.RIGHT, padx=(0, 25))

        self.tcp_sliders.append({
            'slider': slider,
            'label': value_label,
            'name': label,
            'dec_btn': dec_btn,
            'inc_btn': inc_btn
        })

    def increment_tcp(self, tcp_idx: int, delta: float):
        """Small-step adjustment of TCP offset slider via ± buttons."""
        if tcp_idx < 3:  # only X/Y/Z sliders
            slider = self.tcp_sliders[tcp_idx]['slider']
            current = slider.get()
            new_value = max(slider['from'], min(slider['to'], current + delta))
            slider.set(new_value)

    # ────────────────────────────────────────────────────────────────
    #                  Camera Display Panel
    # ────────────────────────────────────────────────────────────────

    def create_camera_panel(self, parent: tk.Frame):
        """Right panel: live RGB with annotations, mask, depth map, cube list."""
        card = tk.Frame(parent, bg=self.colors['card_bg'],
                        highlightbackground=self.colors['border'],
                        highlightthickness=1)
        card.pack(fill=tk.BOTH, expand=True)

        inner = tk.Frame(card, bg=self.colors['card_bg'])
        inner.pack(fill=tk.BOTH, expand=True, padx=15, pady=12)

        header = tk.Frame(inner, bg=self.colors['card_bg'])
        header.pack(fill=tk.X, pady=(0, 10))

        tk.Label(header, text="Camera Vision", font=self.section_font,
                 fg=self.colors['text'], bg=self.colors['card_bg']).pack(side=tk.LEFT)

        feeds_container = tk.Frame(inner, bg=self.colors['card_bg'])
        feeds_container.pack(fill=tk.BOTH, expand=True)

        # Large RGB + detection overlay
        rgb_frame = tk.Frame(feeds_container, bg='#000000',
                             highlightbackground=self.colors['border'],
                             highlightthickness=1)
        rgb_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 5))

        tk.Label(rgb_frame, text="Detection", font=self.small_font,
                 fg='white', bg='#000000').pack(anchor=tk.W, padx=5, pady=2)

        self.rgb_label = tk.Label(rgb_frame, bg='#000000')
        self.rgb_label.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Smaller mask & depth views side-by-side
        bottom_row = tk.Frame(feeds_container, bg=self.colors['card_bg'])
        bottom_row.pack(fill=tk.BOTH, expand=True)

        mask_frame = tk.Frame(bottom_row, bg='#000000',
                              highlightbackground=self.colors['border'],
                              highlightthickness=1)
        mask_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 2))

        tk.Label(mask_frame, text="Mask", font=self.small_font,
                 fg='white', bg='#000000').pack(anchor=tk.W, padx=5, pady=2)

        self.mask_label = tk.Label(mask_frame, bg='#000000')
        self.mask_label.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        depth_frame = tk.Frame(bottom_row, bg='#000000',
                               highlightbackground=self.colors['border'],
                               highlightthickness=1)
        depth_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(2, 0))

        tk.Label(depth_frame, text="Depth", font=self.small_font,
                 fg='white', bg='#000000').pack(anchor=tk.W, padx=5, pady=2)

        self.depth_label = tk.Label(depth_frame, bg='#000000')
        self.depth_label.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Text area showing detected stable cube positions
        # Eye-in-hand calibration + go-to-cube. Placed ABOVE the detections box so
        # it stays on screen - this column already reaches the bottom edge.
        calib_row = tk.Frame(inner, bg=self.colors['card_bg'])
        calib_row.pack(fill=tk.X, pady=(6, 2))
        for txt, cmd in (("Snapshot", self.camera_snapshot),
                         ("Add point", self.add_camera_calib_point),
                         ("Check", self.check_cube_rule),
                         ("Go to cube", self.go_to_cube)):
            tk.Button(calib_row, text=txt, font=self.small_font,
                      bg=self.colors['accent'], fg='white',
                      activebackground=self.colors['accent_hover'], activeforeground='white',
                      relief=tk.FLAT, cursor='hand2', command=cmd
                      ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1, ipady=3)
        self.camera_calib_label = tk.Label(inner, text="Camera calib: 0 points", font=self.small_font,
                                           fg=self.colors['text_secondary'], bg=self.colors['card_bg'],
                                           anchor=tk.W)
        self.camera_calib_label.pack(fill=tk.X)
        self.update_camera_calib_label()

        tk.Label(inner, text="Detected Cubes", font=self.small_font,
                 fg=self.colors['text_secondary'],
                 bg=self.colors['card_bg']).pack(anchor=tk.W, pady=(10, 5))

        self.cubes_display = tk.Text(inner, height=2, font=("Menlo", 8),
                                     bg='#fafafa', fg=self.colors['text'],
                                     relief=tk.SOLID, borderwidth=1,
                                     highlightbackground=self.colors['border'],
                                     highlightthickness=1,
                                     padx=8, pady=6)
        self.cubes_display.pack(fill=tk.X)
        self.cubes_display.insert("1.0", "Camera inactive")
        self.cubes_display.config(state="disabled")

    def create_io_panel(self, parent: tk.Frame):
        """Digital I/O control panel - 4th column."""
        card = tk.Frame(parent, bg=self.colors['card_bg'],
                       highlightbackground=self.colors['border'],
                       highlightthickness=1)
        card.pack(fill=tk.BOTH, expand=True)

        inner = tk.Frame(card, bg=self.colors['card_bg'])
        inner.pack(fill=tk.BOTH, expand=True, padx=20, pady=15)

        # Title
        tk.Label(inner, text="Digital I/O", font=self.section_font,
                fg=self.colors['text'], bg=self.colors['card_bg']).pack(pady=(0, 20), anchor=tk.W)

        # Outputs section
        outputs_frame = tk.LabelFrame(inner, text="Outputs", font=self.label_font,
                                     bg=self.colors['card_bg'], fg=self.colors['text'],
                                     relief=tk.FLAT, borderwidth=0, padx=10, pady=10)
        outputs_frame.pack(fill=tk.X, pady=(0, 20))

        self.output_widgets = {}
        output_pins = [(0, "LED 1"), (1, "LED 2"), (3, "Conveyor")]
        
        for pin, name in output_pins:
            pin_frame = tk.Frame(outputs_frame, bg=self.colors['card_bg'])
            pin_frame.pack(fill=tk.X, pady=3)

            tk.Label(pin_frame, text=f"{name} (DO{pin}):",
                    font=self.label_font, fg=self.colors['text'],
                    bg=self.colors['card_bg']).pack(side=tk.LEFT)

            var = tk.BooleanVar(value=False)
            btn = tk.Checkbutton(pin_frame, text="ON", variable=var,
                                font=self.small_font, bg=self.colors['card_bg'],
                                selectcolor=self.colors['success'],
                                activebackground=self.colors['card_bg'],
                                state=tk.DISABLED,
                                command=lambda p=pin, v=var: self.set_digital_output(p, v.get()))
            btn.pack(side=tk.RIGHT)

            self.output_widgets[pin] = {'var': var, 'widget': btn}

        # Inputs section
        inputs_frame = tk.LabelFrame(inner, text="Inputs", font=self.label_font,
                                    bg=self.colors['card_bg'], fg=self.colors['text'],
                                    relief=tk.FLAT, borderwidth=0, padx=10, pady=10)
        inputs_frame.pack(fill=tk.X)

        self.input_widgets = {}
        input_pins = [(0, "Switch 1"), (1, "Switch 2"), (4, "Sensor")]
        
        for pin, name in input_pins:
            pin_frame = tk.Frame(inputs_frame, bg=self.colors['card_bg'])
            pin_frame.pack(fill=tk.X, pady=3)

            tk.Label(pin_frame, text=f"{name} (DI{pin}):",
                    font=self.label_font, fg=self.colors['text'],
                    bg=self.colors['card_bg']).pack(side=tk.LEFT)

            state_label = tk.Label(pin_frame, text="OFF", font=self.label_font,
                                  width=10, bg="gray", fg="white",
                                  relief=tk.SOLID, borderwidth=1, pady=4)
            state_label.pack(side=tk.RIGHT, padx=5)

            self.input_widgets[pin] = {'label': state_label}

        # ONE tool slot. UR3 carries a pencil, the e-Series arms a gripper; the
        # slot shows whichever applies (see _show_tool_panel_for_robot). Stacking
        # both pushed the writing panel below the bottom of the screen.
        self.tool_panel_host = tk.Frame(inner, bg=self.colors['card_bg'])
        self.tool_panel_host.pack(fill=tk.X)
        self.create_gripper_panel(self.tool_panel_host)
        self.create_writing_panel(self.tool_panel_host)
        self._show_tool_panel_for_robot()

        # Credits section
        credits_frame = tk.Frame(inner, bg=self.colors['card_bg'])
        credits_frame.pack(fill=tk.X, pady=(12, 0))

        separator = tk.Frame(credits_frame, height=1, bg=self.colors['border'])
        separator.pack(fill=tk.X, pady=(0, 15))

        tk.Label(credits_frame, text="Robot Control Interface v1.0", 
                font=self.small_font,
                fg=self.colors['text_secondary'],
                bg=self.colors['card_bg']).pack(anchor=tk.CENTER)

        tk.Label(credits_frame, text="© 2026 BASSEM MOHAMED - GHADEER ISMAEL", 
                font=self.small_font,
                fg=self.colors['text_secondary'],
                bg=self.colors['card_bg']).pack(anchor=tk.CENTER, pady=(2, 0))

        tk.Label(credits_frame, text="Polythenic University of Timisoara (UPT) - Robotics Lab", 
                font=self.small_font,
                fg=self.colors['text_secondary'],
                bg=self.colors['card_bg']).pack(anchor=tk.CENTER, pady=(2, 0))

    def set_digital_output(self, pin: int, state: bool):
        """Set digital output pin high or low."""
        if not self.connected or self.rtde_io is None:
            return
        try:
            self.rtde_io.setStandardDigitalOut(pin, state)
            if self.current_robot and "outputs" in self.robots[self.current_robot]:
                self.robots[self.current_robot]["outputs"][pin]["state"] = state
            print(f"Set DO{pin} to {'HIGH' if state else 'LOW'}")
        except Exception as e:
            print(f"Error setting output {pin}: {e}")

    def start_io_updates(self):
        """Launch background thread to poll input states."""
        self.io_update_flag = True
        self.io_thread = threading.Thread(target=self.update_io_loop, daemon=True)
        self.io_thread.start()

    def update_io_loop(self):
        """Continuously poll input pins and update GUI.

        NOTE: Digital inputs must be read via RTDEReceiveInterface, NOT RTDEIOInterface.
        RTDEIOInterface only supports setting outputs. Reading inputs requires
        rtde_receive.getDigitalInState(pin).
        """
        while self.connected and self.io_update_flag:
            try:
                if self.rtde_receive and self.current_robot and "inputs" in self.robots[self.current_robot]:
                    for pin in self.robots[self.current_robot]["inputs"]:
                        state = bool(self.rtde_receive.getDigitalInState(pin))
                        self.robots[self.current_robot]["inputs"][pin]["state"] = state
                        self.root.after(0, self.update_input_display, pin, state)
                time.sleep(0.2)  # Poll at 5 Hz
            except Exception as e:
                print(f"I/O update error: {e}")
                time.sleep(1)

    def update_input_display(self, pin: int, state: bool):
        """Update input indicator widget."""
        if pin in self.input_widgets:
            label = self.input_widgets[pin]['label']
            if state:
                label.config(text="ON", bg=self.colors['success'])
            else:
                label.config(text="OFF", bg="gray")

    # ────────────────────────────────────────────────────────────────
    #                  Gripper (OnRobot RG) Control
    # ────────────────────────────────────────────────────────────────

    def create_writing_panel(self, parent: tk.Frame):
        """Pencil writing: calibrate the paper, rehearse, write, and abort."""
        frame = tk.LabelFrame(parent, text="Pencil Writing", font=self.label_font,
                              bg=self.colors['card_bg'], fg=self.colors['text'],
                              relief=tk.FLAT, borderwidth=0, padx=10, pady=10)
        self.writing_frame = frame          # packed by _show_tool_panel_for_robot

        # Calibration state. Writing stays disabled until the paper is located,
        # because without an origin there is no defined Z for the pen.
        status_row = tk.Frame(frame, bg=self.colors['card_bg'])
        status_row.pack(fill=tk.X)
        tk.Label(status_row, text="Paper", font=self.label_font,
                 fg=self.colors['text'], bg=self.colors['card_bg']).pack(side=tk.LEFT)
        self.write_status_label = tk.Label(status_row, text="Not calibrated",
                                           font=self.small_font,
                                           fg=self.colors['danger'],
                                           bg=self.colors['card_bg'])
        self.write_status_label.pack(side=tk.RIGHT)

        origin_row = tk.Frame(frame, bg=self.colors['card_bg'])
        origin_row.pack(fill=tk.X, pady=(8, 0))
        tk.Button(origin_row, text="Set Paper Origin", font=self.label_font,
                  bg=self.colors['accent'], fg='white',
                  activebackground=self.colors['accent_hover'], activeforeground='white',
                  relief=tk.FLAT, cursor='hand2',
                  command=self.set_paper_origin).pack(side=tk.LEFT, expand=True, fill=tk.X,
                                                      padx=(0, 4), ipady=4)
        # One press instead of jogging to the paper: uses the robot's stored
        # origin. Rehearse first, then put the paper where the pen traced.
        self.preset_origin_btn = tk.Button(origin_row, text="Use Preset", font=self.label_font,
                                           bg=self.colors['accent'], fg='white',
                                           activebackground=self.colors['accent_hover'],
                                           activeforeground='white', relief=tk.FLAT,
                                           cursor='hand2', command=self.use_preset_origin)
        self.preset_origin_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, ipady=4)


        # Letter height
        h_row = tk.Frame(frame, bg=self.colors['card_bg'])
        h_row.pack(fill=tk.X, pady=(8, 0))
        tk.Label(h_row, text="Letter height (mm)", font=self.label_font,
                 fg=self.colors['text'], bg=self.colors['card_bg']).pack(side=tk.LEFT)
        self.letter_height_entry = tk.Entry(h_row, width=6, font=self.default_font,
                                            bg='white', fg=self.colors['text'],
                                            relief=tk.SOLID, borderwidth=1,
                                            justify=tk.CENTER)
        self.letter_height_entry.insert(0, "%.0f" % (self.letter_height_m * 1000))
        self.letter_height_entry.pack(side=tk.RIGHT, ipady=3, ipadx=4)

        # Rehearse runs the whole path 25 mm up, so a bad origin or an
        # unreachable point shows itself without touching the paper.
        btn_row = tk.Frame(frame, bg=self.colors['card_bg'])
        btn_row.pack(fill=tk.X, pady=(10, 0))
        rehearse_btn = tk.Button(btn_row, text="Rehearse", font=self.label_font,
                                 bg=self.colors['warning'], fg='white',
                                 activebackground=self.colors['warning'],
                                 activeforeground='white', relief=tk.FLAT,
                                 cursor='hand2', state='disabled',
                                 command=lambda: self._start_write_from_ui(True))
        rehearse_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4), ipady=4)

        write_btn = tk.Button(btn_row, text="Write UPT", font=self.label_font,
                              bg=self.colors['success'], fg='white',
                              activebackground=self.colors['success'],
                              activeforeground='white', relief=tk.FLAT,
                              cursor='hand2', state='disabled',
                              command=lambda: self._start_write_from_ui(False))
        write_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, ipady=4)

        self.write_buttons = [rehearse_btn, write_btn]

        # Feedback line. The voice box the rest of the app reports into sits
        # below the screen edge on a 1080 px display; this one is always visible.
        self.write_msg_label = tk.Label(frame, text="Press Use Preset, then Rehearse",
                                        font=self.small_font, fg=self.colors['text_secondary'],
                                        bg=self.colors['card_bg'], wraplength=330,
                                        justify=tk.LEFT, anchor=tk.W)
        self.write_msg_label.pack(fill=tk.X, pady=(8, 0))


    def _show_tool_panel_for_robot(self):
        """Show Pencil Writing for the UR3, Gripper for everything else."""
        gf = getattr(self, "gripper_frame", None)
        wf = getattr(self, "writing_frame", None)
        if gf is None or wf is None:
            return
        cfg = self.robots.get(self.current_robot or "", {})
        is_ur3 = cfg.get("type") == "UR3"
        hide, show = (gf, wf) if is_ur3 else (wf, gf)
        hide.pack_forget()
        if show.winfo_manager() != "pack":
            show.pack(fill=tk.X, pady=(0, 8))

    def _start_write_from_ui(self, rehearse: bool):
        """Read the letter height from the UI, then start the write."""
        try:
            mm = float(self.letter_height_entry.get())
        except (ValueError, AttributeError):
            mm = self.letter_height_m * 1000
        # Clamp: too small is unreadable, too large will not fit the drawing area.
        mm = max(10.0, min(80.0, mm))
        self.letter_height_m = mm / 1000.0
        self.letter_height_entry.delete(0, tk.END)
        self.letter_height_entry.insert(0, "%.0f" % mm)
        self.start_write(rehearse=rehearse)

    def create_gripper_panel(self, parent: tk.Frame):
        """Gripper section inside the Digital I/O column: width slider, force, Open/Close/Save."""
        frame = tk.LabelFrame(parent, text="Gripper", font=self.label_font,
                              bg=self.colors['card_bg'], fg=self.colors['text'],
                              relief=tk.FLAT, borderwidth=0, padx=10, pady=10)
        self.gripper_frame = frame          # packed by _show_tool_panel_for_robot

        # Two width targets: an Open-width and a Close-width slider, each spanning
        # the selected gripper's stroke (re-ranged by apply_gripper_profile).
        def make_width_slider(name, default):
            """Build a labelled width slider over the gripper stroke; returns (slider, label)."""
            row = tk.Frame(frame, bg=self.colors['card_bg'])
            row.pack(fill=tk.X)
            tk.Label(row, text=name, font=self.label_font,
                     fg=self.colors['text'], bg=self.colors['card_bg']).pack(side=tk.LEFT)
            value = tk.Label(row, text=f"{default} mm", font=self.small_font,
                             fg=self.colors['text_secondary'], bg=self.colors['card_bg'])
            value.pack(side=tk.RIGHT)
            slider = tk.Scale(frame, from_=0, to=self.GRIPPER_OPEN_MM, resolution=1,
                              orient=tk.HORIZONTAL, font=self.small_font,
                              bg=self.colors['accent'], fg=self.colors['text_secondary'],
                              troughcolor=self.colors['slider_track'],
                              activebackground=self.colors['accent'],
                              highlightthickness=0, relief=tk.FLAT, borderwidth=0,
                              showvalue=False, length=200, sliderlength=16, sliderrelief=tk.FLAT,
                              command=lambda v, lbl=value: lbl.config(text=f"{float(v):.0f} mm"))
            slider.set(default)
            slider.pack(fill=tk.X, pady=(0, 6))
            return slider, value

        self.gripper_open_slider, self.gripper_open_value = make_width_slider("Open width", 80)
        self.gripper_close_slider, self.gripper_close_value = make_width_slider("Close width", 30)

        # Force entry (N)
        force_row = tk.Frame(frame, bg=self.colors['card_bg'])
        force_row.pack(fill=tk.X, pady=(8, 0))
        tk.Label(force_row, text="Force (N)", font=self.label_font,
                 fg=self.colors['text'], bg=self.colors['card_bg']).pack(side=tk.LEFT)
        self.gripper_force_entry = tk.Entry(force_row, width=6, font=self.default_font,
                                            bg='white', fg=self.colors['text'],
                                            relief=tk.SOLID, borderwidth=1,
                                            highlightbackground=self.colors['border'],
                                            highlightcolor=self.colors['accent'],
                                            highlightthickness=1, justify=tk.CENTER)
        self.gripper_force_entry.insert(0, "40")
        self.gripper_force_entry.pack(side=tk.RIGHT, ipady=3, ipadx=4)

        # Open / Close buttons
        btn_row = tk.Frame(frame, bg=self.colors['card_bg'])
        btn_row.pack(fill=tk.X, pady=(10, 0))
        open_btn = tk.Button(btn_row, text="Open", font=self.label_font,
                             bg=self.colors['accent'], fg='white',
                             activebackground=self.colors['accent_hover'], activeforeground='white',
                             relief=tk.FLAT, cursor='hand2', command=self.gripper_open)
        open_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4), ipady=4)
        close_btn = tk.Button(btn_row, text="Close", font=self.label_font,
                              bg=self.colors['accent'], fg='white',
                              activebackground=self.colors['accent_hover'], activeforeground='white',
                              relief=tk.FLAT, cursor='hand2', command=self.gripper_close)
        close_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0), ipady=4)

        # Save (for voice) button
        save_btn = tk.Button(frame, text="Save for voice", font=self.label_font,
                             bg=self.colors['success'], fg='white',
                             activebackground=self.colors['success'], activeforeground='white',
                             relief=tk.FLAT, cursor='hand2', command=self.gripper_save)
        save_btn.pack(fill=tk.X, pady=(8, 0), ipady=4)

        # Saved-value indicator (what voice will use)
        self.gripper_saved_label = tk.Label(
            frame, text=self._gripper_saved_text(),
            font=self.small_font, fg=self.colors['text_secondary'], bg=self.colors['card_bg'])
        self.gripper_saved_label.pack(anchor=tk.W, pady=(6, 0))

        # Track interactive widgets so voice mode + connection lock can disable them
        self.gripper_widgets = [self.gripper_open_slider, self.gripper_close_slider,
                                self.gripper_force_entry, open_btn, close_btn, save_btn]

        # Frozen until the robot is connected (matches the Digital I/O outputs)
        for w in self.gripper_widgets:
            w.config(state=tk.DISABLED)

    def _gripper_saved_text(self) -> str:
        """Text for the saved-value indicator."""
        return (f"Saved: open {self.saved_grip['open']:.0f} / "
                f"close {self.saved_grip['close']:.0f} @ {self.saved_grip['force']:.0f} N")

    def apply_gripper_profile(self, robot_name: str):
        """Re-range the gripper UI for the gripper fitted to the selected robot.

        Stroke and force differ per model (RG2 = 110 mm / 40 N, RG6 = 160 mm / 120 N),
        so sending an RG6 width or force to an RG2 is out of range. Robots with no
        "gripper" entry fall back to DEFAULT_GRIPPER, leaving their behaviour as-is.
        """
        profile = self.robots.get(robot_name, {}).get("gripper", self.DEFAULT_GRIPPER)
        self.GRIPPER_OPEN_MM = float(profile["max_mm"])
        self.GRIPPER_MAX_FORCE_N = float(profile["max_force_n"])

        # Re-range the width sliders and pull any now-out-of-range value back in.
        for slider in (self.gripper_open_slider, self.gripper_close_slider):
            if slider is not None:
                slider.config(to=self.GRIPPER_OPEN_MM)
                if slider.get() > self.GRIPPER_OPEN_MM:
                    slider.set(self.GRIPPER_OPEN_MM)

        # Clamp the force entry to the new maximum.
        if self.gripper_force_entry is not None:
            try:
                f = float(self.gripper_force_entry.get())
            except ValueError:
                f = self.GRIPPER_MAX_FORCE_N
            if f > self.GRIPPER_MAX_FORCE_N:
                self.gripper_force_entry.delete(0, tk.END)
                self.gripper_force_entry.insert(0, f"{self.GRIPPER_MAX_FORCE_N:.0f}")

        # Clamp saved voice values too, so "grip" can't replay an out-of-range width.
        self.saved_grip['open'] = min(self.saved_grip['open'], self.GRIPPER_OPEN_MM)
        self.saved_grip['close'] = min(self.saved_grip['close'], self.GRIPPER_OPEN_MM)
        self.saved_grip['force'] = min(self.saved_grip['force'], self.GRIPPER_MAX_FORCE_N)
        self.update_gripper_saved_label()

    def _read_gripper_force(self) -> float:
        """Read the force entry, clamped to the selected gripper's range; 40 N on bad input."""
        try:
            f = float(self.gripper_force_entry.get())
        except (ValueError, AttributeError):
            f = 40.0
        return max(0.0, min(self.GRIPPER_MAX_FORCE_N, f))

    def _send_gripper(self, width_mm: float, force_n: float):
        """Drive the OnRobot gripper to a width/force, RTDE-safe, on a background thread."""
        if not self.connected or self.rtde_control is None:
            print("Gripper: robot not connected")
            return
        width_mm = max(0.0, min(self.GRIPPER_OPEN_MM, width_mm))
        force_n = max(0.0, min(self.GRIPPER_MAX_FORCE_N, force_n))
        threading.Thread(target=self._gripper_worker, args=(width_mm, force_n), daemon=True).start()

    def _gripper_worker(self, width_mm: float, force_n: float):
        """Run the OnRobot rg_grip on the controller via sendCustomScriptFunction.

        IMPORTANT: use sendCustomScriptFunction, NOT raw sendCustomScript. Raw sendCustomScript
        sends the string verbatim, so a "def gui_grip(): ... end" with no call never executes
        the grip and never signals completion -> ur_rtde busy-waits to a timeout and then does
        NOT re-upload its control script, leaving moveJ/moveL dead. sendCustomScriptFunction
        wraps the BODY in a function, runs it, adds the completion handshake, and on success
        re-uploads/restarts the RTDE control script itself, so motion keeps working. The body
        calls the OnRobot daemon at localhost:41414 (reachable because this runs on the
        controller). Source-verified: ur_rtde rtde_control_interface.cpp.
        """
        body = (
            'rpc = rpc_factory("xmlrpc", "http://localhost:41414")\n'
            "rpc.rg_grip(0, %f, %f)\n"
        ) % (width_mm, force_n)
        try:
            with self.motion_lock:
                ok = self.rtde_control.sendCustomScriptFunction("gui_grip", body)
                try:
                    running = bool(self.rtde_control.isProgramRunning())
                except Exception:
                    running = True
            print(f"Gripper -> {width_mm:.0f} mm @ {force_n:.0f} N (ok={ok}, running={running})")
            # On success ur_rtde re-uploads the control script automatically. Only force a full
            # reconnect (rebuild sockets + restart control script) if it timed out / didn't restart.
            if not ok or not running:
                print("[grip] control script not running -> reconnecting...")
                with self.motion_lock:
                    self.rtde_control.reconnect()
                print("[grip] reconnected")
        except Exception as e:
            print(f"[grip] gripper error: {type(e).__name__}: {e}")
            try:
                with self.motion_lock:
                    self.rtde_control.reconnect()
                print("[grip] reconnected after error")
            except Exception as e2:
                print(f"[grip] reconnect error: {e2}")

    def gripper_open(self):
        """Open button / voice 'open': move to the Open-width at the set force."""
        self._send_gripper(float(self.gripper_open_slider.get()), self._read_gripper_force())

    def gripper_close(self):
        """Close button / voice 'close': move to the Close-width at the set force."""
        self._send_gripper(float(self.gripper_close_slider.get()), self._read_gripper_force())

    def gripper_save(self):
        """Save button: capture both widths + force for voice (session-only)."""
        def clamp(x):
            return max(0.0, min(self.GRIPPER_OPEN_MM, float(x)))
        self.saved_grip = {'open': clamp(self.gripper_open_slider.get()),
                           'close': clamp(self.gripper_close_slider.get()),
                           'force': self._read_gripper_force()}
        self.update_gripper_saved_label()

    def update_gripper_saved_label(self):
        """Refresh the saved-value indicator (thread-safe)."""
        def update():
            if self.gripper_saved_label is not None:
                self.gripper_saved_label.config(text=self._gripper_saved_text())
        self.root.after(0, update)

    # ────────────────────────────────────────────────────────────────
    #                  Camera Thread & Display Update
    # ────────────────────────────────────────────────────────────────

    # ----------------------------------------------------------------
    #                  Eye-in-hand calibration / go to cube
    # ----------------------------------------------------------------
    CAMERA_CALIB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "camera_calib.json")

    def _current_cube_cam_m(self):
        """First stable cube with 3D data, as (x, y, z) in METRES, camera frame; else None."""
        tracker = getattr(self.camera, "tracker", None)
        for c in list(getattr(tracker, "stable_cubes", None) or []):
            x, y, z = c.get("x_mm"), c.get("y_mm"), c.get("z_mm")
            if x is not None and y is not None and z is not None:
                return (x / 1000.0, y / 1000.0, z / 1000.0)
        return None

    def update_camera_calib_label(self):
        def update():
            lbl = getattr(self, "camera_calib_label", None)
            if lbl is None:
                return
            n = len(self.camera_calib["samples"])
            if self.camera_calib["R"] is None:
                txt = f"Camera calib: {n} point(s) - need 3+" if n < 3 else f"Camera calib: {n} points - fit failed"
            else:
                txt = f"Camera calib: {n} points, rms {self.camera_calib['rms_mm']:.1f} mm"
            lbl.config(text=txt)
        root = getattr(self, "root", None)
        if root is not None:
            root.after(0, update)

    def _save_camera_calib(self):
        try:
            with open(self.CAMERA_CALIB_FILE, "w", encoding="utf-8") as f:
                json.dump(self.camera_calib, f, indent=1)
        except OSError as e:
            print(f"[calib] could not save: {e}", flush=True)

    def _load_camera_calib(self):
        try:
            with open(self.CAMERA_CALIB_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            samples = [x for x in data.get("samples", []) if {"p_cam", "tcp_pose", "p_base"} <= set(x)]
            self.camera_calib = {"R": None, "t": None, "rms_mm": None, "samples": samples}
            self._refit_camera_calib()
        except (OSError, ValueError, TypeError):
            self.camera_calib = {"R": None, "t": None, "rms_mm": None, "samples": []}
        self.update_camera_calib_label()

    def _refit_camera_calib(self):
        """Fit camera->tool from the samples. Each sample pairs the cube seen by the
        camera with where the tool tip was when it touched that cube, expressed in
        the tool frame of the moment the picture was taken."""
        samples = self.camera_calib["samples"]
        if len(samples) < 3:
            self.camera_calib.update(R=None, t=None, rms_mm=None)
            return
        P, Q = [], []
        for smp in samples:
            T_bt = pose_to_matrix(smp["tcp_pose"])
            p_t = (np.linalg.inv(T_bt) @ np.array([*smp["p_base"][:3], 1.0]))[:3]
            P.append(smp["p_cam"]); Q.append(p_t)
        try:
            R, t, rms = fit_rigid_transform(P, Q)
        except ValueError as e:
            self.camera_calib.update(R=None, t=None, rms_mm=None)
            self.say(f"Camera calibration failed: {e}")
            return
        self.camera_calib.update(R=R.tolist(), t=t.tolist(), rms_mm=rms)

    def camera_snapshot(self):
        """Step 1: remember the cube the camera sees AND where the arm is right now."""
        if not self.camera_active:
            self.say("Camera is off - say 'camera' first"); return
        cube = self._current_cube_cam_m()
        if cube is None:
            self.say("No cube in view - put the cube in front of the camera"); return
        if not self.connected or self.rtde_receive is None:
            self.say("Not connected"); return
        tcp = list(self.rtde_receive.getActualTCPPose())
        self._cube_snapshot = {"p_cam": list(cube), "tcp_pose": tcp}
        self.say("Snapshot: cube at camera X%+.0f Y%+.0f Z%.0f mm. Now jog the tool tip onto the "
                 "cube and press Add point." % (cube[0] * 1000, cube[1] * 1000, cube[2] * 1000))

    def add_camera_calib_point(self):
        """Step 2: the tool tip is on the cube - pair that with the snapshot."""
        if self._cube_snapshot is None:
            self.say("Take a Snapshot first (with the cube in view), then jog onto it"); return
        if not self.connected or self.rtde_receive is None:
            self.say("Not connected"); return
        touch = list(self.rtde_receive.getActualTCPPose())
        self.camera_calib["samples"].append({"p_cam": self._cube_snapshot["p_cam"],
                                             "tcp_pose": self._cube_snapshot["tcp_pose"],
                                             "p_base": touch[:3]})
        self._cube_snapshot = None
        self._refit_camera_calib()
        self._save_camera_calib()
        self.update_camera_calib_label()
        n = len(self.camera_calib["samples"])
        if self.camera_calib["R"] is None:
            self.say(f"Point {n} added - {max(0, 3 - n)} more needed (spread them out)")
        else:
            self.say(f"Point {n} added - calibrated, rms {self.camera_calib['rms_mm']:.1f} mm. 'Go to cube' is ready.")

    def _at_home(self, tcp_now, tol_m: float = 0.03) -> bool:
        """True when the TCP is within tol_m of the Home reference (XYZ only)."""
        ref = self.tcp_reference
        return ref is not None and all(abs(tcp_now[i] - ref[i]) <= tol_m for i in range(3))

    def check_cube_rule(self):
        """One-touch check of the Home rule: take a Snapshot at Home, jog the tip onto
        the cube, press Check. Reports the XY error of the ROS rule in mm and whether
        it looks like a sign flip (error ~ twice the offset on an axis)."""
        if self._cube_snapshot is None:
            self.say("Check: take a Snapshot at Home first, then jog the tip onto the cube"); return
        if self.tcp_reference is None or not self._at_home(self._cube_snapshot["tcp_pose"]):
            self.say("Check: the Snapshot must be taken with the arm AT HOME"); return
        if not self.connected or self.rtde_receive is None:
            self.say("Not connected"); return
        touch = list(self.rtde_receive.getActualTCPPose())
        pred = cube_target_home_rule(self._cube_snapshot["p_cam"], self.tcp_reference)
        ex, ey = (pred[0] - touch[0]) * 1000, (pred[1] - touch[1]) * 1000
        xc, yc = self._cube_snapshot["p_cam"][0] * 1000, self._cube_snapshot["p_cam"][1] * 1000
        hint = ""
        if abs(abs(ex) - 2 * abs(yc)) < 25:
            hint += " X looks sign-flipped."
        if abs(abs(ey) - 2 * abs(xc)) < 25:
            hint += " Y looks sign-flipped."
        verdict = "GOOD" if max(abs(ex), abs(ey)) < 15 else "OFF"
        self.say("Home-rule check: error X%+.0f Y%+.0f mm -> %s.%s" % (ex, ey, verdict, hint)
                 + ("" if verdict == "GOOD" else " Use Snapshot+Add point x3 for a real calibration."))

    def go_to_cube(self):
        """Hover cube_hover_m above the cube the camera currently sees."""
        if not self.connected or self.rtde_control is None or self.rtde_receive is None:
            self.say("Not connected"); return
        if not self.camera_active:
            self.say("Camera is off - say 'camera' first"); return
        cube = self._current_cube_cam_m()
        if cube is None:
            self.say("No cube in view"); return
        if self.write_thread is not None and self.write_thread.is_alive():
            self.say("Busy - wait for the current move to finish"); return
        tcp_now = list(self.rtde_receive.getActualTCPPose())
        if self.camera_calib["R"] is not None:
            p = cam_point_to_base(cube, self.camera_calib["R"], self.camera_calib["t"], tcp_now)
            target = [float(p[0]), float(p[1]), float(p[2]) + self.cube_hover_m] + tcp_now[3:6]
            waypoints = [target]
            mode = "calibrated"
        else:
            # No touch calibration: the ROS Home rule. It is only meaningful with
            # the arm at Home (camera straight down), so refuse anywhere else.
            if self.tcp_reference is None or not self._at_home(tcp_now):
                self.say("No calibration - the Home rule needs the arm AT HOME. Press Home, then try again"); return
            target = cube_target_home_rule(cube, self.tcp_reference)
            # Two straight moves, like the ROS tracker: XY at Home height first,
            # then straight down - never a diagonal sweep across the table.
            above = target[:2] + [self.tcp_reference[2]] + target[3:6]
            waypoints = [above, target]
            p = target[:3]
            mode = "Home rule, then %.0f mm down" % (HOME_RULE_Z_DOWN_M * 1000)
        for wp in waypoints:
            if not self.check_workspace_limits(wp):
                self.say("Cube target is outside the workspace limits - blocked"); return
        self.say("Cube at base X%.0f Y%.0f Z%.0f mm - moving above it [%s]" % (p[0] * 1000, p[1] * 1000, p[2] * 1000, mode))
        self.abort_flag.clear()
        self.write_thread = threading.Thread(target=self._goto_cube_worker, args=(waypoints,), daemon=True)
        self.write_thread.start()

    def _goto_cube_worker(self, waypoints):
        try:
            ok = True
            with self.motion_lock:
                for wp in waypoints:
                    ok = self._guarded_moveL(wp, self.write_speed, self.write_accel)
                    if not ok:
                        break
            self.say("Above the cube (Z %.0f mm)" % (waypoints[-1][2] * 1000) if ok
                     else "Move to cube stopped")
        except Exception as e:
            self.say(f"Move to cube failed: {type(e).__name__}: {e}")
        finally:
            self.abort_flag.clear()

    def describe_cubes(self) -> str:
        """One line about what the camera currently sees - the reply to 'cube'."""
        if not self.camera_active:
            return "Camera is off - say 'camera' first"
        cubes = list(getattr(getattr(self.camera, "tracker", None), "stable_cubes", None) or [])
        if not cubes:
            return "No cube in view"
        parts = []
        for i, c in enumerate(cubes, 1):
            x, y, z = c.get("x_mm"), c.get("y_mm"), c.get("z_mm")
            if x is not None and y is not None and z is not None:
                parts.append(f"#{i} X{x:+.0f} Y{y:+.0f} Z{z:.0f} mm")
            else:
                cx, cy = c.get("center", (0, 0))
                parts.append(f"#{i} at pixel ({cx:.0f},{cy:.0f})")
        return f"{len(cubes)} cube(s): " + "; ".join(parts)

    def toggle_camera(self):
        """Start or stop the camera processing thread."""
        print(f"[camera] toggle requested (currently {'ON' if self.camera_active else 'OFF'})", flush=True)
        if not self.camera_active:
            if self.camera.start():
                self.camera_active = True
                self.camera_toggle.config(text="ON", bg=self.colors['success'])

                self.camera_thread = threading.Thread(target=self.update_camera_feeds, daemon=True)
                self.camera_thread.start()
            else:
                messagebox.showerror("Camera Error", "Failed to start camera")
        else:
            self.camera_active = False
            self.camera.stop()
            self.camera_toggle.config(text="OFF", bg=self.colors['text_secondary'])

            # Clear all camera display widgets
            self.rgb_label.config(image='')
            self.mask_label.config(image='')
            self.depth_label.config(image='')

            self.cubes_display.config(state="normal")
            self.cubes_display.delete("1.0", tk.END)
            self.cubes_display.insert("1.0", "Camera inactive")
            self.cubes_display.config(state="disabled")

    def update_camera_feeds(self):
        """Background thread — continuously processes camera frames and updates GUI."""
        while self.camera_active:
            try:
                rgb_frame, mask_frame, depth_frame = self.camera.get_frame()

                if rgb_frame is not None:
                    # Resize to fit GUI area (smaller)
                    rgb_display = cv2.resize(rgb_frame, (240, 180))
                    rgb_display = cv2.cvtColor(rgb_display, cv2.COLOR_BGR2RGB)
                    rgb_img = Image.fromarray(rgb_display)
                    rgb_photo = ImageTk.PhotoImage(image=rgb_img)

                    self.root.after(0, self.update_rgb_display, rgb_photo)

                if mask_frame is not None:
                    mask_display = cv2.resize(mask_frame, (120, 90))
                    mask_display = cv2.cvtColor(mask_display, cv2.COLOR_GRAY2RGB)
                    mask_img = Image.fromarray(mask_display)
                    mask_photo = ImageTk.PhotoImage(image=mask_img)

                    self.root.after(0, self.update_mask_display, mask_photo)

                if depth_frame is not None:
                    depth_display = cv2.resize(depth_frame, (120, 90))
                    depth_display = cv2.cvtColor(depth_display, cv2.COLOR_BGR2RGB)
                    depth_img = Image.fromarray(depth_display)
                    depth_photo = ImageTk.PhotoImage(image=depth_img)

                    self.root.after(0, self.update_depth_display, depth_photo)

                # Format list of stable cubes for text widget
                if self.camera.tracker.stable_cubes:
                    cube_text = f"Found {len(self.camera.tracker.stable_cubes)} cube(s):\n"
                    for i, cube in enumerate(self.camera.tracker.stable_cubes):
                        if cube.get('z_mm') is not None:
                            cube_text += f"Cube {i+1}: X={cube.get('x_mm', 0):+.1f} Y={cube.get('y_mm', 0):+.1f} Z={cube.get('z_mm', 0):.1f} mm\n"
                        else:
                            cube_text += f"Cube {i+1}: Position unavailable\n"
                else:
                    cube_text = "No cubes detected"

                self.root.after(0, self.update_cubes_display, cube_text)

                time.sleep(0.033)  # target ~30 fps

            except Exception as e:
                print(f"Camera feed error: {e}")
                time.sleep(0.1)

    def update_rgb_display(self, photo):
        """Thread-safe update of main RGB label."""
        self.rgb_label.config(image=photo)
        self.rgb_label.image = photo  # type: ignore # keep reference

    def update_mask_display(self, photo):
        """Thread-safe update of mask label."""
        self.mask_label.config(image=photo)
        self.mask_label.image = photo # type: ignore

    def update_depth_display(self, photo):
        """Thread-safe update of depth colormap label."""
        self.depth_label.config(image=photo)
        self.depth_label.image = photo # type: ignore

    def update_cubes_display(self, text):
        """Thread-safe update of detected cubes text box."""
        self.cubes_display.config(state="normal")
        self.cubes_display.delete("1.0", tk.END)
        self.cubes_display.insert("1.0", text)
        self.cubes_display.config(state="disabled")

    # ────────────────────────────────────────────────────────────────
    #                  Robot Movement & Slider Logic
    # ────────────────────────────────────────────────────────────────


    def check_workspace_limits(self, target_pose: List[float]) -> bool:
        """Prevent movement if target position is outside defined safe workspace."""
        if self.tcp_reference is None:
            print("No zero reference set")
            return False

        # Compute offsets from reference pose
        rel_x = target_pose[0] - self.tcp_reference[0]
        rel_y = target_pose[1] - self.tcp_reference[1]
        rel_z = target_pose[2] - self.tcp_reference[2]

        # Check each axis against limits + margin
        if not (self.workspace_limits['x_min'] - self.safety_margin <= rel_x <= self.workspace_limits['x_max'] + self.safety_margin):
            print(f"X out of bounds (relative): {rel_x:.3f}")
            return False
        if not (self.workspace_limits['y_min'] - self.safety_margin <= rel_y <= self.workspace_limits['y_max'] + self.safety_margin):
            print(f"Y out of bounds (relative): {rel_y:.3f}")
            return False
        if not (self.workspace_limits['z_min'] - self.safety_margin <= rel_z <= self.workspace_limits['z_max'] + self.safety_margin):
            print(f"Z out of bounds (relative): {rel_z:.3f}")
            return False
        # At the paper the box is centred on the paper, so its floor would be inside
        # the table: the paper height itself is the floor (3 mm press allowed).
        floor = getattr(self, "jog_floor_z", None)
        if floor is not None and target_pose[2] < floor:
            print(f"Below the paper (z {target_pose[2]:.3f} < floor {floor:.3f})")
            return False

        return True

    def _jog_reference_at_paper(self):
        """Make the pose at the paper the jog zero, so the TCP sliders and the jog box
        work there. The box (+/-25 cm on a UR3) is centred on Home otherwise, and the
        paper is ~46 cm from Home, so every TCP move was blocked. Home resets this."""
        if self.rtde_receive is None or self.paper_origin is None:
            return
        self.tcp_reference = list(self.rtde_receive.getActualTCPPose())
        self.jog_floor_z = self.paper_origin[2] - 0.003
        self.root.after(0, self.reset_tcp_sliders_to_zero)
        self.root.after(0, lambda: self.info_label.config(
            text="Zero reference = the paper: TCP moves work here (Home resets it)"))

    def update_tcp_value(self, param: str, value, label: tk.Label, unit: str):
        """TCP offset slider changed. Always update the label; only the USER queues a jog."""
        val = float(value)
        label.config(text=f"{val:.3f} {unit}")
        if self._syncing_sliders:
            return
        self._last_user_slider_touch = time.time()
        if (self.connected and self.rtde_control is not None
                and not self.voice_active and self.tcp_reference is not None):
            offsets = [sd['slider'].get() for sd in self.tcp_sliders[:3]]
            target = [self.tcp_reference[0] + offsets[0],
                      self.tcp_reference[1] + offsets[1],
                      self.tcp_reference[2] + offsets[2],
                      self.tcp_reference[3],      # orientation frozen, as before
                      self.tcp_reference[4],
                      self.tcp_reference[5]]
            if not self.check_workspace_limits(target):
                self.info_label.config(text="Blocked: outside workspace limits")
                return
            self._queue_jog("L", target)

    def update_speed(self, value):
        """Update global speed scaling factor from slider."""
        self.speed_multiplier = float(value)
        percentage = int(self.speed_multiplier * 100)
        self.speed_label.config(text=f"{percentage}%")
        if getattr(self, "speed_readout", None) is not None:
            self.speed_readout.config(text=self.speed_readout_text(self.speed_multiplier))

    # ────────────────────────────────────────────────────────────────
    #                  Connection & Home Sequence
    # ────────────────────────────────────────────────────────────────

    def on_robot_selected(self, event):
        """Enable IP field and connect button when robot is chosen."""
        robot_name = self.robot_var.get()
        if robot_name and robot_name in self.robots:
            self.current_robot = robot_name
            self.ip_entry.config(state="normal")
            self.ip_entry.delete(0, tk.END)
            robot_config = self.robots[robot_name]
            if robot_config["ip"]:
                self.ip_entry.insert(0, robot_config["ip"])
            self.connect_btn.config(state="normal")
            robot_type = robot_config['type']
            # A UR3 needs a much tighter jog box than the e-Series arms.
            self.workspace_limits = dict(
                self.UR3_WORKSPACE if robot_type == 'UR3' else self.DEFAULT_WORKSPACE)
            self.apply_gripper_profile(robot_name)
            self.apply_slider_ranges_for_robot()
            self._show_tool_panel_for_robot()
            gripper = robot_config.get("gripper", self.DEFAULT_GRIPPER)
            self.info_label.config(
                text=f"{robot_name} ({robot_type}) - gripper {gripper['model']} "
                     f"{gripper['max_mm']:.0f} mm / {gripper['max_force_n']:.0f} N")

    # ----------------------------------------------------------------
    #                  RTDE control connection
    # ----------------------------------------------------------------

    @staticmethod
    def _dashboard(ip: str, *cmds: str, timeout: float = 4.0):
        """Send commands to the UR dashboard server (port 29999); return replies."""
        out = []
        with socket.create_connection((ip, 29999), timeout=timeout) as sock:
            sock.settimeout(3.0)
            try:
                sock.recv(4096)                       # welcome banner
            except socket.timeout:
                pass
            for cmd in cmds:
                sock.sendall((cmd + "\n").encode())
                time.sleep(0.35)
                try:
                    out.append(sock.recv(4096).decode(errors="replace").strip())
                except socket.timeout:
                    out.append("")
        return out

    def _clear_stale_control_script(self, ip: str) -> bool:
        """Stop an orphaned control script before connecting, if one is running.

        Observed on a UR10e (PolyScope 5.24, ur_rtde 1.6.2): a control script
        left running by an earlier client - in particular one on the UPPER
        register range - makes every later RTDEControlInterface constructor
        hang indefinitely. Its fingerprint is 'Program running: true' while the
        .urp program is STOPPED: a raw script executing with nobody attached.
        Only that case is stopped, so a program genuinely playing from the
        pendant is left alone.
        """
        try:
            running, state = self._dashboard(ip, "running", "programState")
        except Exception as e:
            print(f"[rtde] dashboard unavailable ({e}); skipping stale-script check")
            return False
        if "true" in running.lower() and state.upper().startswith("STOPPED"):
            try:
                self._dashboard(ip, "stop")
                time.sleep(0.8)
                print("[rtde] stopped an orphaned control script before connecting")
                return True
            except Exception as e:
                print(f"[rtde] could not stop the stale script: {e}")
        return False

    def _construct_control(self, ip: str, flags, timeout_s: float = 12.0):
        """RTDEControlInterface(...) with a hard timeout.

        The constructor can block forever waiting for its control script to
        report in, and it has no timeout of its own - so it runs on a helper
        thread. If it has not returned in time, the half-started script is
        stopped through the dashboard (which unblocks the constructor) and a
        real error is raised instead of a frozen Connect button.
        """
        box = {}

        def build():
            try:
                box["c"] = RTDEControlInterface(ip, flags=flags)
            except Exception as e:
                box["e"] = e

        worker = threading.Thread(target=build, daemon=True)
        worker.start()
        worker.join(timeout_s)
        if worker.is_alive():
            try:
                self._dashboard(ip, "stop")
            except Exception:
                pass
            worker.join(5.0)
            raise RuntimeError(
                f"RTDE control script did not start within {timeout_s:.0f}s. "
                "A stale script was probably blocking it and has been stopped - "
                "press Connect again.")
        if "e" in box:
            raise box["e"]
        return box["c"]

    def _open_rtde_control(self, ip: str) -> RTDEControlInterface:
        """Open the RTDE control interface the way the original app did, safely.

        Order was established on real hardware and matters:
          1. Clear an orphaned control script if one is running.
          2. DEFAULT register range first - identical to the original
             RTDEControlInterface(ip). Every robot this app has ever driven
             connects this way, and a leftover default-range script is harmless.
          3. UPPER register range ONLY when the default range is genuinely taken
             ("already in use" - the OnRobot-on-CB3 case on the UR3). A leftover
             upper-range script blocks all later connections, which is why
             Disconnect now calls stopScript() rather than just closing the socket.
        """
        self._clear_stale_control_script(ip)

        try:
            control = self._construct_control(ip, RTDEControlInterface.FLAG_UPLOAD_SCRIPT)
            print("[rtde] control interface opened on the default register range")
            return control
        except Exception as e:
            first = e

        if "already in use" not in str(first).lower():
            raise first

        print(f"[rtde] default registers in use ({first}); trying the upper range")
        control = self._construct_control(
            ip,
            RTDEControlInterface.FLAG_UPLOAD_SCRIPT
            | RTDEControlInterface.FLAG_UPPER_RANGE_REGISTERS)
        print("[rtde] control interface opened on the UPPER register range")
        return control

    def toggle_connection(self):
        """Connect to robot or disconnect (toggle behavior)."""
        if not self.connected:
            ip = self.ip_entry.get().strip()
            if not ip:
                messagebox.showwarning("Input Required", "Please enter the robot IP address")
                return

            # Basic IP format check
            parts = ip.split('.')
            if len(parts) != 4 or not all(p.isdigit() and 0 <= int(p) <= 255 for p in parts):
                messagebox.showerror("Invalid IP", "Please enter a valid IP address")
                return

            if self.current_robot is None:
                messagebox.showwarning("No Robot Selected", "Please select a robot first")
                return

            try:
                self.rtde_control = self._open_rtde_control(ip)
                self.rtde_receive = RTDEReceiveInterface(ip)
                self.rtde_io = RTDEIOInterface(ip)

                self.connected = True
                self.robots[self.current_robot]["ip"] = ip

                # Update status UI
                self.status_dot.delete("all")
                self.status_dot.create_oval(1, 1, 9, 9, fill=self.colors['success'], outline="")
                self.status_text.config(text="Connected", fg=self.colors['success'])
                self.connect_btn.config(text="Disconnect", bg=self.colors['danger'],
                                        activebackground='#cc0000')
                self.ip_entry.config(state="disabled")
                self.robot_menu.config(state="disabled")

                self.voice_toggle.config(state="normal")

                # Enable I/O controls
                for pin in self.output_widgets:
                    self.output_widgets[pin]['widget'].config(state=tk.NORMAL)

                # Enable gripper controls
                for w in self.gripper_widgets:
                    w.config(state=tk.NORMAL)

                # Start periodic pose polling
                self.start_position_updates()
                
                # Start I/O polling
                self.start_io_updates()

                # Home robot and set zero reference
                self.info_label.config(text=f"Moving {self.current_robot} to home position...")
                threading.Thread(target=self.initialize_robot_position, daemon=True).start()

            except Exception as e:
                messagebox.showerror("Connection Error", f"Failed to connect:\n{str(e)}")
        else:
            try:
                if self.voice_active:
                    self.toggle_voice_control()

                self.update_position_flag = False
                self.io_update_flag = False

                if self.rtde_control:
                    # Stop the control script, not just the socket. A script
                    # left running on the controller (seen with the upper
                    # register range on a UR10e) makes every later connect
                    # hang until a dashboard stop. The original app skipped
                    # this and got away with it only because a default-range
                    # leftover happens to be harmless.
                    with self.motion_lock:
                        try:
                            self.rtde_control.stopScript()
                        except Exception as e:
                            print(f"[rtde] stopScript on disconnect: {e}")
                        self.rtde_control.disconnect()
                if self.rtde_receive:
                    self.rtde_receive.disconnect()
                if self.rtde_io:
                    self.rtde_io.disconnect()

                self.connected = False
                self.rtde_control = None
                self.rtde_receive = None
                self.rtde_io = None
                self.tcp_reference = None
                
                # Disable I/O controls
                for pin in self.output_widgets:
                    self.output_widgets[pin]['widget'].config(state=tk.DISABLED)
                    self.output_widgets[pin]['var'].set(False)

                # Disable gripper controls
                for w in self.gripper_widgets:
                    w.config(state=tk.DISABLED)

                # Reset UI to disconnected state
                self.status_dot.delete("all")
                self.status_dot.create_oval(1, 1, 9, 9, fill=self.colors['text_secondary'], outline="")
                self.status_text.config(text="Disconnected", fg=self.colors['text_secondary'])
                self.connect_btn.config(text="Connect", bg=self.colors['accent'],
                                        activebackground=self.colors['accent_hover'])
                self.ip_entry.config(state="normal")
                self.robot_menu.config(state="readonly")
                self.info_label.config(text="Disconnected")

                self.voice_toggle.config(state="disabled")

                self.tcp_display.config(state="normal")
                self.tcp_display.delete("1.0", tk.END)
                self.tcp_display.insert("1.0", "Not connected")
                self.tcp_display.config(state="disabled")

                if self.current_robot:
                    messagebox.showinfo("Disconnected", f"Disconnected from {self.current_robot}")

            except Exception as e:
                messagebox.showerror("Error", f"Disconnection error:\n{str(e)}")

    def initialize_robot_position(self):
        """Move robot to predefined home pose and set current TCP as zero reference."""
        try:
            if self.current_robot is None or self.rtde_control is None:
                return

            home_pos = self.robots[self.current_robot]["home"]

            # Show status message
            self.root.after(0, lambda: self.info_label.config(
                text=f"Moving {self.current_robot} to home position..."))

            # Update joint sliders to match target home values
            for i in range(len(home_pos)):
                pos = home_pos[i]
                self.root.after(0, lambda idx=i, p=pos:
                                self._set_slider_quietly(self.joint_sliders[idx]['slider'], p))
                self.root.after(0, lambda idx=i, p=pos:
                                self.joint_sliders[idx]['label'].config(
                                    text=f"{math.degrees(p):.1f}° ({p:.2f} rad)"))

            # Execute blocking moveJ to home
            with self.motion_lock:
                self.rtde_control.moveJ(home_pos, 0.5, 0.5, False)

            # Rough wait for movement completion (production code should poll)
            time.sleep(2.0)

            # Read current TCP pose and use it as future zero point
            if self.rtde_receive is not None:
                self.tcp_reference = self.rtde_receive.getActualTCPPose()
                self.jog_floor_z = None
                print(f"TCP Zero Reference Set: {self.tcp_reference}")

                # Finalize UI on main thread
                self.root.after(0, self.finalize_connection_setup)

        except Exception as e:
            print(f"Error initializing robot position: {e}")
            self.root.after(0, lambda: messagebox.showerror("Initialization Error",
                                                            f"Failed to move to home position:\n{str(e)}"))

    def finalize_connection_setup(self):
        """Reset TCP offset sliders to zero after homing completed."""
        for i in range(3):
            self.tcp_sliders[i]['slider'].set(0)
            self.tcp_sliders[i]['label'].config(text="0.000 m")

        # Rotation sliders removed — no need to set RX/RY/RZ

        self.save_point_btn.config(state='normal')
        self.info_label.config(text=f"Connected to {self.current_robot} - Zero position set at home")
        messagebox.showinfo("Ready", "Robot is ready.\nZero reference set at home position.")

    # ────────────────────────────────────────────────────────────────
    #                  Voice Control Section
    # ────────────────────────────────────────────────────────────────

    def toggle_voice_language(self):
        """Switch speech recognition between Romanian and English.

        Blocked while voice control is live: the language is bound to the
        background listener at start, so changing it mid-session would leave the
        recogniser on the old language with no visible sign of it.
        """
        if self.voice_active:
            self.update_voice_display("Turn voice control OFF before changing language")
            return
        if self.voice_language.startswith("ro"):
            self.voice_language = "en-US"
            self.voice_lang_btn.config(text="EN")
        else:
            self.voice_language = "ro-RO"
            self.voice_lang_btn.config(text="RO")
        self.update_voice_display(f"Voice language: {self.voice_language}")

    def toggle_voice_control(self):
        """Enable or disable voice command listening."""
        if not self.voice_active:
            try:
                self.mic = sr.Microphone()

                # Disable manual sliders during voice mode
                self.disable_manual_controls()

                self.voice_toggle.config(text="ON", bg=self.colors['warning'])
                self.voice_active = True

                self.update_voice_display("Calibrating microphone...")

                self.voice_thread = threading.Thread(target=self.start_voice_control, daemon=True)
                self.voice_thread.start()

            except Exception as e:
                messagebox.showerror("Voice Control Error", f"Failed to start voice control:\n{str(e)}")
                self.voice_active = False
        else:
            self.voice_active = False
            self.voice_toggle.config(text="OFF", bg=self.colors['text_secondary'])

            # Re-enable manual controls
            self.enable_manual_controls()

            self.voice_display.config(state="normal")
            self.voice_display.delete("1.0", tk.END)
            self.voice_display.insert("1.0", "Voice control inactive")
            self.voice_display.config(state="disabled")

    def disable_manual_controls(self):
        """Lock all sliders and buttons when voice mode is active."""
        for slider_data in self.joint_sliders:
            slider_data['slider'].config(state='disabled')
            slider_data['dec_btn'].config(state='disabled')
            slider_data['inc_btn'].config(state='disabled')
        for slider_data in self.tcp_sliders:
            slider_data['slider'].config(state='disabled')
            slider_data['dec_btn'].config(state='disabled')
            slider_data['inc_btn'].config(state='disabled')
        self.home_btn.config(state='disabled')
        for w in self.gripper_widgets:
            w.config(state='disabled')

    def enable_manual_controls(self):
        """Re-enable manual jogging controls after voice mode ends."""
        for slider_data in self.joint_sliders:
            slider_data['slider'].config(state='normal')
            slider_data['dec_btn'].config(state='normal')
            slider_data['inc_btn'].config(state='normal')
        for slider_data in self.tcp_sliders:
            slider_data['slider'].config(state='normal')
            slider_data['dec_btn'].config(state='normal')
            slider_data['inc_btn'].config(state='normal')
        self.home_btn.config(state='normal')
        for w in self.gripper_widgets:
            w.config(state='normal')

    def start_voice_control(self):
        """Background setup: calibrate mic and start continuous listening."""
        try:
            if self.mic is not None:
                with self.mic as source:
                    self.recognizer.adjust_for_ambient_noise(source, duration=3)  # type: ignore

                self.update_voice_display("Listening... Say commands")
                # Non-blocking background listener
                self.recognizer.listen_in_background(self.mic, self.voice_callback)

        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Voice Error", f"Microphone error:\n{str(e)}"))
            self.root.after(0, self.toggle_voice_control)

    def voice_callback(self, recognizer, audio):
        """Called whenever speech is captured — tries to recognize and execute command."""
        if not self.voice_active:
            return

        try:
            raw = recognizer.recognize_google(  # type: ignore
                audio, language=self.voice_language).lower()

            # Romanian speech is normalised into the same English tokens every
            # branch below matches on, so one pipeline serves both languages.
            text = normalize_romanian(raw) if self.voice_language.startswith("ro") else raw
            print(f"[voice] heard {raw!r} -> {text!r}", flush=True)
            if text != raw:
                self.update_voice_display(f"Auzit: {raw}  ->  {text}")
            else:
                self.update_voice_display(f"Heard: {text}")

            # Simple keyword-based commands
            if "save point" in text:
                self.save_point_to_point()
                return

            if "save linear" in text:
                self.save_linear()
                return

            if "export" in text or "finish" in text:
                self.export_program()
                self.saved_points.clear()
                return
            
            # I/O control commands
            # Camera by voice. Sits BEFORE the digital-output branch so
            # "turn on camera" is not swallowed by the LED/conveyor path, and
            # before the replay branch so "start camera" does not replay.
            if re.search(r"\bcamera\b", text):
                if re.search(r"\b(off|close)\b", text):
                    want = False
                elif re.search(r"\b(on|open|start)\b", text):
                    want = True
                else:
                    want = not self.camera_active        # bare "camera" toggles
                if want != self.camera_active:
                    self.root.after(0, self.toggle_camera)   # touches Tk: main thread only
                self.say("Camera " + ("ON" if want else "OFF"))
                return

            if re.search(r"\bcheck\b.*\bcubes?\b", text):
                self.check_cube_rule()
                return

            if re.search(r"\b(go to|goto|move to)\b.*\bcubes?\b", text):
                self.go_to_cube()
                return

            if re.search(r"\b(cube|cubes|detect|find)\b", text):     # "cube", "detect cube", "find the cube"
                self.say(self.describe_cubes())
                # "detect cube" also GOES to the cube, exactly like the Go to cube
                # button (user request 2026-10-03). Report only when no robot is
                # connected or nothing is in view.
                if self.connected and self._current_cube_cam_m() is not None:
                    self.go_to_cube()
                return

            if "turn on" in text or "turn off" in text:
                state = "on" in text
                if "led 1" in text or "led one" in text:
                    self.set_digital_output(0, state)
                    self.root.after(0, self.output_widgets[0]['var'].set, state)
                    self.update_voice_display(f"LED 1 turned {'ON' if state else 'OFF'}")
                    return
                elif "led 2" in text or "led two" in text:
                    self.set_digital_output(1, state)
                    self.root.after(0, self.output_widgets[1]['var'].set, state)
                    self.update_voice_display(f"LED 2 turned {'ON' if state else 'OFF'}")
                    return
                elif "conveyor" in text or "conveyer" in text:
                    self.set_digital_output(3, state)
                    self.root.after(0, self.output_widgets[3]['var'].set, state)
                    self.update_voice_display(f"Conveyor turned {'ON' if state else 'OFF'}")
                    return

            # Gripper: voice "open"/"release" -> saved Open width; "close"/"grip" -> saved Close
            # width. Word boundaries so "grip" does NOT match inside "gripper", etc.
            if re.search(r"\b(open|release)\b", text):
                self._send_gripper(self.saved_grip['open'], self.saved_grip['force'])
                self.update_voice_display(f"Gripper opening to {self.saved_grip['open']:.0f} mm")
                return
            if re.search(r"\b(close|grip)\b", text):
                self._send_gripper(self.saved_grip['close'], self.saved_grip['force'])
                self.update_voice_display(f"Gripper closing to {self.saved_grip['close']:.0f} mm")
                return

            # Motion commands
            if "home" in text or "go home" in text:
                self.go_to_home()
                self.update_voice_display(f"Moving to home position for {self.current_robot}")
                return

            if "rotate" in text or "turn" in text or "spin" in text:
                parts = text.split()
                axis = None
                # Check for X axis
                if "x" in parts or "ex" in parts: 
                    axis = "x"
                # Check for Y axis
                elif "y" in parts or "why" in parts: 
                    axis = "y"
                # Check for Z axis
                elif "z" in parts or "zee" in parts or "zed" in parts: 
                    axis = "z"                
                angle = 90
                # Extract number
                nums = re.findall(r"\d+", text)
                if len(nums) > 0:
                    angle = int(nums[0])
                
                direction = "counterclockwise" if ("unrotate" in text or "counter" in text or "reverse" in text) else "clockwise"
                
                if axis:
                    self.rotate_wrist(axis, angle, direction)
                else:
                    self.update_voice_display("Rotation axis (x/y/z) not specified")
                return

            # Abort first: it has to beat every other branch so a running write
            # can be stopped by voice. The write itself runs on a worker thread,
            # so this callback stays responsive while the arm is drawing.
            if re.search(r"\b(stop|halt|abort)\b", text):
                self.abort_motion()
                return

            # Writing is tested BEFORE parse_motion. "write" used to be an
            # axis_map alias for "right"; a fall-through would jog the arm
            # sideways with the pen on the paper.
            if re.search(r"\b(write|scrie)\b", text):
                self.start_write(rehearse=False)
                return

            # Replay must run on the Tk thread (it pops dialogs and touches
            # widgets) - never directly from the speech thread. The spoken
            # command is the confirmation, so no yes/no box.
            if re.search(r"\b(loop|repeat)\b", text):
                self.set_replay_loop(True)
                return
            if re.search(r"\b(once|no loop)\b", text):
                self.set_replay_loop(False)
                return
            if re.search(r"\b(start|replay|run)\b", text):
                self.root.after(0, lambda: self.replay_movements(confirm=False))
                return

            # "step 1 mm" / "step 5 degrees" (Romanian: pas 1 mm / pas 5 grade)
            m = re.search(r"\bstep\s+(\d+(?:[.,]\d+)?)\s*(mm|cm|deg\w*|\u00b0)", text)
            if m:
                self.set_step_by_voice(float(m.group(1).replace(",", ".")), m.group(2))
                return

            direction, distance = self.parse_motion(text)
            if direction is not None and distance is None:
                distance = self.tcp_increment * 100.0        # no number spoken: use the Step bar
            if direction is not None:
                axis, sign = self.axis_map[direction]
                self.move_cartesian(axis, sign, distance)

        except sr.UnknownValueError:
            print("[voice] speech not clear (Google could not understand it)", flush=True)
            self.update_voice_display("Speech not clear")
        except Exception as e:
            print(f"Voice error: {e}")

    @staticmethod
    def voice_direction_vector(tcp_xy, axis: str, sign: int, min_radius: float = 0.05):
        """Resolve a robot-relative voice direction into a base-frame unit vector.

        'forward' means away from the robot, which is a different base-frame
        direction for every base angle - so it is derived from the live TCP
        rather than hardcoded. Returns None when the TCP sits so close to the
        base axis that its heading is meaningless.
        """
        if axis == "z":
            return (0.0, 0.0, float(sign))

        x, y = tcp_xy[0], tcp_xy[1]
        if math.hypot(x, y) < min_radius:
            return None

        theta = math.atan2(y, x)              # where the arm currently points
        if axis == "radial":
            ux, uy = math.cos(theta), math.sin(theta)
        else:                                 # tangential: +1 = operator's left
            ux, uy = -math.sin(theta), math.cos(theta)
        return (sign * ux, sign * uy, 0.0)

    def move_cartesian(self, axis: str, sign: int, distance_cm: int):
        """Execute small relative Cartesian move from voice command."""
        if self.rtde_receive is None or self.rtde_control is None:
            self.update_voice_display("Robot not connected")
            return

        distance_m = distance_cm / 100.0

        # Read current pose, then offset along the robot-relative direction
        pose = self.rtde_receive.getActualTCPPose()
        unit = self.voice_direction_vector(pose, axis, sign, self.min_heading_radius)
        if unit is None:
            self.update_voice_display("TCP too close to base axis - direction unclear")
            return

        pose[0] += unit[0] * distance_m
        pose[1] += unit[1] * distance_m
        pose[2] += unit[2] * distance_m

        # Safety check
        if not self.check_workspace_limits(pose):
            self.update_voice_display("Movement blocked: outside workspace")
            return

        try:
            speed = 0.1 * self.speed_multiplier      # first move arg = SPEED (v1 mislabeled it)
            accel = 0.05 * self.speed_multiplier

            with self.motion_lock:
                self.rtde_control.moveL(pose, speed, accel, True)
            direction_names = {("radial", 1): "forward", ("radial", -1): "backward",
                               ("tangential", 1): "left", ("tangential", -1): "right",
                               ("z", 1): "up", ("z", -1): "down"}
            label = direction_names.get((axis, sign))
            if label:
                self.update_voice_display(f"Moved {label} {distance_cm} cm")
            else:
                self.update_voice_display(f"Moved {distance_cm} cm")
        except Exception as e:
            self.update_voice_display(f"Movement error: {e}")

    def rotate_wrist(self, axis: str, angle: int, direction: str):
        """Execute wrist joint rotation (voice command).
        X -> Wrist 1 (joint 3)
        Y -> Wrist 2 (joint 4)
        Z -> Wrist 3 (joint 5)
        """
        if self.rtde_receive is None or self.rtde_control is None:
            self.update_voice_display("Robot not connected")
            return

        # Convert angle to radians
        angle_rad = math.radians(angle)
        
        # Reverse direction if counter-clockwise
        if direction == "counterclockwise":
            angle_rad = -angle_rad

        # Read current joint positions
        current_joints = self.rtde_receive.getActualQ()
        
        # Map axis to wrist joint indices
        # X = Wrist 1 (joint 3), Y = Wrist 2 (joint 4), Z = Wrist 3 (joint 5)
        axis_to_joint = {'x': 3, 'y': 4, 'z': 5}
        joint_idx = axis_to_joint.get(axis)
        
        if joint_idx is None:
            self.update_voice_display(f"Invalid axis: {axis}")
            return
        
        # Apply rotation to the specific wrist joint
        current_joints[joint_idx] = current_joints[joint_idx] + angle_rad

        try:
            speed = 0.5 * self.speed_multiplier      # first move arg = SPEED (v1 mislabeled it)
            accel = 0.8 * self.speed_multiplier

            with self.motion_lock:
                self.rtde_control.moveJ(current_joints, speed, accel, True)
            
            wrist_names = {3: "Wrist 1", 4: "Wrist 2", 5: "Wrist 3"}
            direction_text = "counterclockwise" if direction == "counterclockwise" else "clockwise"
            self.update_voice_display(f"Rotated {wrist_names[joint_idx]} {angle}° {direction_text}")
        except Exception as e:
            self.update_voice_display(f"Rotation error: {e}")

    def save_point_to_point(self):
        """Save current joint configuration as moveJ command (voice)."""
        if self.rtde_receive is None:
            self.update_voice_display("Robot not connected")
            return

        self.save_current_position('movej')
        self.update_voice_display(f"Point saved ({len(self.saved_movements)} total)")

    def save_linear(self):
        """Save current TCP pose as moveL command (voice)."""
        if self.rtde_receive is None:
            self.update_voice_display("Robot not connected")
            return

        self.save_current_position('movel')
        self.update_voice_display(f"Linear point saved ({len(self.saved_movements)} total)")

    def export_program(self):
        """Write all saved movements to a URScript file."""
        try:
            with open("voice_program.urscript", "w") as f:
                f.write("def voice_program():\n")
                
                for mov in self.saved_movements:
                    if mov['type'] == 'movel':
                        p = mov['data']
                        cmd = " movel(p[{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f}], a=0.3, v=0.1)".format(
                            p[0], p[1], p[2], p[3], p[4], p[5]
                        )
                        f.write(cmd + "\n")
                    elif mov['type'] == 'movej':
                        q = mov['data']
                        cmd = " movej([{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f}], a=0.5, v=0.5)".format(
                            q[0], q[1], q[2], q[3], q[4], q[5]
                        )
                        f.write(cmd + "\n")
                        
                f.write("end\n")

            self.update_voice_display(f"Program exported! {len(self.saved_movements)} points")
            messagebox.showinfo("Export Complete",
                                f"Program exported to voice_program.urscript\n{len(self.saved_movements)} points saved")
        except Exception as e:
            self.update_voice_display(f"Export error: {e}")

    def parse_motion(self, text: str) -> Tuple[Optional[str], int]:
        """Extract direction keyword and optional distance from spoken text."""
        direction = None
        distance = None  # no number spoken: the caller applies the Step setting

        for key in self.axis_map:
            if key in text:
                direction = key
                break

        # Look for any number spoken
        nums = re.findall(r"\d+", text)
        if len(nums) > 0:
            distance = int(nums[0])

        return direction, distance

    # ────────────────────────────────────────────────────────────────
    #                  Save / Replay Movements
    # ────────────────────────────────────────────────────────────────

    def save_current_position(self, movement_type_override=None):
        """Save current robot pose (TCP or joints) with chosen movement type."""
        if self.rtde_receive is None:
            messagebox.showwarning("Not Connected", "Robot not connected")
            return

        try:
            movement_type = movement_type_override if movement_type_override else self.movement_type_var.get()

            current_tcp_pose = self.rtde_receive.getActualTCPPose()
            current_joints = self.rtde_receive.getActualQ()

            if movement_type == "movel":
                self.saved_movements.append({
                    'type': 'movel',
                    'data': current_tcp_pose.copy()
                })
            else:  # movej
                self.saved_movements.append({
                    'type': 'movej',
                    'data': current_joints.copy()
                })

            self.update_saved_movements_display()

            self.replay_btn.config(state='normal')
            self.clear_points_btn.config(state='normal')

        except Exception as e:
            messagebox.showerror("Save Error", f"Failed to save position:\n{str(e)}")

    def clear_saved_movements(self):
        """Remove all saved waypoints after user confirmation."""
        if messagebox.askyesno("Clear Movements", "Are you sure you want to clear all saved movements?"):
            self.saved_movements.clear()
            self.update_saved_movements_display()
            self.replay_btn.config(state='disabled')
            self.clear_points_btn.config(state='disabled')

    def update_saved_movements_display(self):
        """Refresh text widget showing list of saved movements."""
        self.saved_movements_display.config(state="normal")
        self.saved_movements_display.delete("1.0", tk.END)

        if not self.saved_movements:
            self.saved_movements_display.insert("1.0", "No movements saved")
        else:
            text = f"Saved {len(self.saved_movements)} movement(s):\n"
            for i, mov in enumerate(self.saved_movements):
                if mov['type'] == 'movel':
                    pose = mov['data']
                    text += f"{i+1}. movel: [{pose[0]:.3f}, {pose[1]:.3f}, {pose[2]:.3f}]\n"
                else:
                    joints = mov['data']
                    text += f"{i+1}. movej: [{joints[0]:.2f}, {joints[1]:.2f}, {joints[2]:.2f}...]\n"

        self.saved_movements_display.insert("1.0", text)
        self.saved_movements_display.config(state="disabled")

    def replay_movements(self, confirm: bool = True):
        """Start sequential playback of all saved movements."""
        if not self.saved_movements:
            messagebox.showwarning("No Movements", "No movements saved to replay")
            return

        if self.rtde_control is None:
            messagebox.showwarning("Not Connected", "Robot not connected")
            return

        if self.is_replaying:
            messagebox.showwarning("Already Playing", "Replay already in progress")
            return

        if confirm and not messagebox.askyesno("Replay", f"Replay {len(self.saved_movements)} movements?"):
            return

        self.is_replaying = True
        self.replay_btn.config(state='disabled', text="⏸ Playing...")
        threading.Thread(target=self.execute_replay, daemon=True).start()

    def set_replay_loop(self, on: bool):
        """Turn looped replay on/off (checkbox or voice). Safe from any thread."""
        self.replay_loop = bool(on)
        def sync():
            var = getattr(self, "replay_loop_var", None)
            if var is not None and bool(var.get()) != self.replay_loop:
                var.set(self.replay_loop)
        root = getattr(self, "root", None)
        if root is not None:
            root.after(0, sync)
        self.update_voice_display("Replay loop ON - repeats until STOP" if self.replay_loop
                                  else "Replay loop OFF - plays once")

    def execute_replay(self):
        """Background thread: play the saved movements once, or loop until STOP."""
        aborted = False
        passes = 0
        try:
            while True:
                passes += 1
                for i, movement in enumerate(self.saved_movements):
                    if not self.is_replaying or self.abort_flag.is_set():
                        aborted = True
                        break

                    self.root.after(0, lambda idx=i, p=passes: self.info_label.config(
                        text=f"Executing movement {idx+1}/{len(self.saved_movements)}"
                             + (f"  (loop pass {p})" if self.replay_loop else "") + "..."))

                    if movement['type'] == 'movel':
                        pose = movement['data']
                        if not self.check_workspace_limits(pose):
                            self.root.after(0, lambda idx=i: self.info_label.config(
                                text=f"Movement {idx+1} skipped: outside workspace limits"))
                            continue
                        speed = 0.3 * self.speed_multiplier
                        accel = 0.1 * self.speed_multiplier
                        with self.motion_lock:
                            self.rtde_control.moveL(pose, speed, accel, False)  # type: ignore
                    else:  # movej
                        joints = movement['data']
                        speed = 0.5 * self.speed_multiplier
                        accel = 0.5 * self.speed_multiplier
                        with self.motion_lock:
                            self.rtde_control.moveJ(joints, speed, accel, False)  # type: ignore

                    time.sleep(0.5)  # small pause between waypoints

                if aborted or not self.is_replaying or self.abort_flag.is_set():
                    aborted = True
                    break
                if not self.replay_loop:
                    break

            if aborted:
                self.root.after(0, lambda p=passes: self.info_label.config(
                    text=f"Replay stopped (pass {p})"))
            else:
                self.root.after(0, lambda: self.info_label.config(text="Replay complete"))
                self.root.after(0, lambda: messagebox.showinfo("Complete", "Replay finished successfully"))

        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Replay Error", f"Error during replay:\n{str(e)}"))
        finally:
            self.is_replaying = False
            self.abort_flag.clear()
            self.root.after(0, lambda: self.replay_btn.config(state='normal', text="\u25b6 Replay"))

    def say(self, message: str):
        """Voice reply the operator can actually see: header info line + voice box.

        The Voice Commands box is below the screen edge on a 1080 px display, so
        anything that only goes there is invisible in practice.
        """
        def update():
            lbl = getattr(self, "info_label", None)
            if lbl is not None:
                lbl.config(text=message)
        print(f"[say] {message}", flush=True)
        root = getattr(self, "root", None)
        if root is not None:
            root.after(0, update)
        self.update_voice_display(message)

    def update_voice_display(self, message: str):
        """Thread-safe update of voice feedback text area."""
        def update():
            self.voice_display.config(state="normal")
            self.voice_display.delete("1.0", tk.END)
            self.voice_display.insert("1.0", message)
            self.voice_display.config(state="disabled")

        self.root.after(0, update)

    # ────────────────────────────────────────────────────────────────
    #                  Joint & TCP Jogging Logic
    # ────────────────────────────────────────────────────────────────

    def update_joint_value(self, joint_num: int, value, label: tk.Label):
        """Joint slider changed. Always update the label; only the USER queues a jog."""
        rad_value = float(value)
        label.config(text=f"{math.degrees(rad_value):.1f}° ({rad_value:.2f} rad)")
        if self._syncing_sliders:
            return              # programmatic .set() from the position loop - not a command
        self._last_user_slider_touch = time.time()
        if self.connected and self.rtde_control is not None and not self.voice_active:
            self._queue_jog("J", [sd['slider'].get() for sd in self.joint_sliders])

    # ----------------------------------------------------------------
    #                  Jog engine (v2)
    # ----------------------------------------------------------------

    def _set_slider_quietly(self, slider, value):
        """Set a slider from code without its handler treating it as a command."""
        prev = self._syncing_sliders
        self._syncing_sliders = True
        try:
            slider.set(value)
        finally:
            self._syncing_sliders = prev

    def _queue_jog(self, kind: str, values: List[float]):
        """Replace the pending jog target. Only the latest one is ever executed."""
        with self._jog_cv:
            self._jog_target = (kind, list(values))
            self._jog_cv.notify()

    def _take_jog_target(self):
        """Pop the pending target (None if none)."""
        with self._jog_cv:
            t = self._jog_target
            self._jog_target = None
            return t

    def _leash_joints(self, target, actual):
        """Clamp each joint to within max_joint_jump_rad of where the arm is.

        Returns None when the arm's position is not yet known - a jog with no
        reference is exactly the unbounded jump the leash exists to prevent.
        """
        if actual is None:
            return None
        lim = self.max_joint_jump_rad
        return [max(a - lim, min(a + lim, t)) for t, a in zip(target, actual)]

    def _leash_tcp(self, target, actual):
        """Clamp X/Y/Z to within max_tcp_jump_m of the actual TCP; orientation untouched."""
        if actual is None:
            return None
        lim = self.max_tcp_jump_m
        xyz = [max(a - lim, min(a + lim, t)) for t, a in zip(target[:3], actual[:3])]
        return xyz + list(target[3:])

    def _service_one_jog(self) -> bool:
        """Execute the latest pending jog, if any. Returns True if a move was sent."""
        t = self._take_jog_target()
        if t is None or self.abort_flag.is_set() or self.rtde_control is None:
            return False
        kind, values = t
        m = self.speed_multiplier
        try:
            if kind == "J":
                target = self._leash_joints(values, self._last_q)
                tol = 0.0005                      # rad
            else:
                target = self._leash_tcp(values, self._last_tcp)
                tol = 0.0005                      # m
            if target is None:
                self.root.after(0, lambda: self.info_label.config(
                    text="Jog ignored: robot position not known yet"))
                return False
            # Deadband: re-sending the target the arm is already heading for only
            # preempts it and makes it restart from rest.
            last = self._last_sent_target
            if last is not None and last[0] == kind and all(
                    abs(a - b) < tol for a, b in zip(target[:6], last[1][:6])):
                return False
            with self.motion_lock:
                if kind == "J":
                    self.rtde_control.moveJ(target, self.JOG_JOINT_SPEED * m,
                                            self.JOG_JOINT_ACCEL * m, True)
                else:
                    self.rtde_control.moveL(target, self.JOG_TCP_SPEED * m,
                                            self.JOG_TCP_ACCEL * m, True)
            self._last_sent_target = (kind, list(target))
            return True
        except Exception as e:
            print(f"[jog] {kind} move error: {e}")
            return False

    def _jog_worker(self):
        """Single consumer for slider jogs, PACED.

        After each move it waits jog_pace_s before looking again, so the arm
        actually gets to move between updates. Without that, a drag emits a
        move per pixel of slider travel, each async move preempts the last,
        and the arm restarts from rest dozens of times a second - it crawls.
        Coalescing means the next move is always toward the LATEST target.
        """
        while not self._closing:
            with self._jog_cv:
                while self._jog_target is None and not self._closing:
                    self._jog_cv.wait()
            if self._closing:
                break
            if self._service_one_jog():
                time.sleep(self.jog_pace_s)

    def _ensure_jog_worker(self):
        if self._jog_thread is None or not self._jog_thread.is_alive():
            self._jog_thread = threading.Thread(target=self._jog_worker, daemon=True)
            self._jog_thread.start()

    def _sync_sliders_from_robot(self, q, tcp, moving: bool = False):
        """Position loop -> sliders. Always caches the pose; only moves the knobs
        when the arm is AT REST and the user is not mid-drag.

        While the arm is still travelling toward a slider target, the slider
        keeps showing that target. Syncing mid-flight snapped it back to the
        in-flight position and made it creep - visibly wrong.
        """
        self._last_q, self._last_tcp = list(q), list(tcp)
        if moving:
            return
        self._last_sent_target = None       # move finished: a re-drag must resend
        if time.time() - self._last_user_slider_touch < 1.0:
            return                  # user is dragging; don't yank the knob out of their hand
        self._syncing_sliders = True
        try:
            for i, sd in enumerate(self.joint_sliders[:6]):
                sd['slider'].set(q[i])
                sd['label'].config(text=f"{math.degrees(q[i]):.1f}° ({q[i]:.2f} rad)")
            if self.tcp_reference is not None:
                for i, sd in enumerate(self.tcp_sliders[:3]):
                    off = tcp[i] - self.tcp_reference[i]
                    sd['slider'].set(off)
                    sd['label'].config(text=f"{off:.3f} m")
        finally:
            self._syncing_sliders = False

    def speed_readout_text(self, multiplier: float) -> str:
        """What the speed slider actually means, in units a person can picture."""
        return "\u2248 %.0f mm/s \u00b7 %.1f \u00b0/s" % (
            self.JOG_TCP_SPEED * multiplier * 1000.0,
            math.degrees(self.JOG_JOINT_SPEED * multiplier))

    def set_step_by_voice(self, value: float, unit: str):
        """Snap a spoken step to the nearest option and apply it (Tk thread)."""
        unit = unit.lower()
        if unit.startswith("cm"):
            value, unit = value * 10.0, "mm"
        if unit.startswith("mm"):
            options, setter, box = self.tcp_step_options, self.set_tcp_step, "tcp_step_box"
            key = lambda lbl: float(lbl.split()[0]) * (10.0 if lbl.endswith("cm") else 1.0)
        else:
            options, setter, box = self.joint_step_options, self.set_joint_step, "joint_step_box"
            key = lambda lbl: float(lbl.rstrip("\u00b0"))
        label = min(options, key=lambda lbl: abs(key(lbl) - value))

        def apply():
            widget = getattr(self, box, None)
            if widget is not None:
                widget.set(label)
            setter(label)
            self.update_voice_display(f"Step set to {label}")
        root = getattr(self, "root", None)
        if root is not None:
            root.after(0, apply)
        else:
            apply()

    def set_tcp_step(self, label: str):
        self.tcp_increment = self.tcp_step_options.get(label, self.tcp_increment)

    def set_joint_step(self, label: str):
        self.joint_increment = self.joint_step_options.get(label, self.joint_increment)

    def apply_slider_ranges_for_robot(self):
        """TCP offset sliders span the active robot's jog box - never wider than the
        original +/-0.4 / +/-0.3 m, so the e-Series arms keep their old range."""
        if not getattr(self, "tcp_sliders", None):
            return
        box = self.workspace_limits
        orig = [(-0.4, 0.4), (-0.4, 0.4), (-0.3, 0.3)]
        keys = [('x_min', 'x_max'), ('y_min', 'y_max'), ('z_min', 'z_max')]
        for sd, (lo_k, hi_k), (olo, ohi) in zip(self.tcp_sliders[:3], keys, orig):
            sd['slider'].config(from_=max(box[lo_k], olo), to=min(box[hi_k], ohi))

    def send_joint_command(self, joint_values: List[float]):
        """Direct joint move (kept for callers outside the jog worker)."""
        try:
            if self.rtde_control is not None:
                m = self.speed_multiplier
                with self.motion_lock:
                    self.rtde_control.moveJ(joint_values, self.JOG_JOINT_SPEED * m,
                                            self.JOG_JOINT_ACCEL * m, True)
        except Exception as e:
            print(f"Joint movement error: {e}")

    def send_tcp_command(self, tcp_values: List[float]):
        """Direct linear move (kept for callers outside the jog worker)."""
        try:
            if self.rtde_control is not None:
                m = self.speed_multiplier
                with self.motion_lock:
                    self.rtde_control.moveL(tcp_values, self.JOG_TCP_SPEED * m,
                                            self.JOG_TCP_ACCEL * m, True)
        except Exception as e:
            print(f"TCP movement error: {e}")

    # ----------------------------------------------------------------
    #                  Pencil Writing
    # ----------------------------------------------------------------

    def apply_pen_tcp(self) -> bool:
        """Push the pen TCP + payload to the controller and VERIFY it took.

        setTcp() does NOT survive a control-script re-upload, and ur_rtde
        re-uploads on reconnect() and after sendCustomScriptFunction (which the
        gripper path calls). When that happens the TCP silently reverts to the
        flange and every Z is wrong by the pen length - which points the tip
        straight into the table. So this is re-applied before every write and
        the result is read back rather than assumed.

        The verification is SELF-REFERENCING: TCP is set to the flange (zeros),
        read back, then set to the pen and read back. The reported point must
        move by about the pen length between the two. Comparing against
        "whatever the TCP was before" falsely failed whenever the pendant
        already had the pen TCP configured - the shift was zero.
        """
        if self.rtde_control is None or self.rtde_receive is None:
            self.write_msg("Not connected")
            return False
        try:
            with self.motion_lock:
                self.rtde_control.setTcp([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])      # flange
                time.sleep(0.15)                                             # let RTDE reflect it
                flange = self.rtde_receive.getActualTCPPose()
                self.rtde_control.setTcp([0.0, 0.0, self.pen_length_m, 0.0, 0.0, 0.0])
                self.rtde_control.setPayload(self.pen_payload_kg, [0.0, 0.0, 0.0])
                time.sleep(0.15)
                pen = self.rtde_receive.getActualTCPPose()
        except Exception as e:
            self.write_msg(f"TCP setup failed: {e}")
            return False

        shift = math.sqrt(sum((pen[i] - flange[i]) ** 2 for i in range(3)))
        lo, hi = self.pen_length_m * 0.75, self.pen_length_m * 1.25
        if not (lo <= shift <= hi):
            self.write_msg(
                f"TCP not applied (tip moved {shift*1000:.0f} mm from the flange, expected "
                f"~{self.pen_length_m*1000:.0f} mm) - refusing to write")
            return False
        return True

    def set_paper_origin(self):
        """Record the current pose as the paper's bottom-left corner.

        Jog the pen tip until it just touches the paper, then press this. The
        recorded pose carries both the drawing plane Z and the pen orientation,
        so any error in the assumed pen length cancels out.
        """
        if not self.connected or self.rtde_receive is None:
            messagebox.showwarning("Not Connected", "Connect to the robot first")
            return
        if not self.apply_pen_tcp():
            return
        try:
            pose = list(self.rtde_receive.getActualTCPPose())
        except Exception as e:
            messagebox.showerror("Calibration Error", f"Could not read TCP pose:\n{e}")
            return
        self.paper_origin = pose
        self.update_write_status()
        self._jog_reference_at_paper()
        saved = self._save_origin(self.current_robot or "", pose)
        self.write_msg(
            f"Paper origin set at x={pose[0]:.3f} y={pose[1]:.3f} z={pose[2]:.3f}"
            + (" - saved; Use Preset will return here next time." if saved
               else " - NOT saved (could not write paper_origins.json)"))

    def write_msg(self, message: str):
        """Writing-feature feedback: the panel line (always visible) + the voice box."""
        error = bool(re.search(
            r"abort|fail|not applied|refus|error|blocked|not connected|not set|"
            r"not known|rejected|too close|no preset", message, re.I))

        def update():
            lbl = getattr(self, "write_msg_label", None)
            if lbl is not None:
                lbl.config(text=message,
                           fg=self.colors['danger'] if error else self.colors['text'])
        root = getattr(self, "root", None)
        if root is not None:
            root.after(0, update)
        self.update_voice_display(message)

    # Saved paper origins live next to the app, one entry per robot. Written by
    # Set Paper Origin, read by Use Preset. The built-in preset in self.robots is
    # only the fallback for a robot that has never been calibrated.
    PAPER_ORIGIN_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "paper_origins.json")

    def _load_saved_origins(self) -> Dict[str, List[float]]:
        try:
            with open(self.PAPER_ORIGIN_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {k: [float(x) for x in v] for k, v in data.items()
                    if isinstance(v, list) and len(v) == 6}
        except (OSError, ValueError, TypeError):
            return {}

    def _load_saved_angle(self, robot_name: str) -> Optional[float]:
        try:
            with open(self.PAPER_ORIGIN_FILE, "r", encoding="utf-8") as f:
                value = json.load(f).get(robot_name + "_angle_deg")
            return float(value) if value is not None else None
        except (OSError, ValueError, TypeError, AttributeError):
            return None

    def _save_origin(self, robot_name: str, pose: List[float]) -> bool:
        try:
            with open(self.PAPER_ORIGIN_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)                 # keep every robot's origin AND angle
            if not isinstance(data, dict):
                data = {}
        except (OSError, ValueError):
            data = {}
        data[robot_name] = [float(x) for x in pose]
        data[robot_name + "_angle_deg"] = float(self.paper_angle_deg)
        try:
            with open(self.PAPER_ORIGIN_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=1)
            return True
        except OSError as e:
            print(f"[origin] could not save: {e}")
            return False

    def use_preset_origin(self):
        """Adopt the stored paper origin AND move the pen there, hovering.

        The preset Z is a safe hover above the paper, not contact. Once the arm
        is parked there the operator jogs Z down 1 mm at a time until the lead
        touches, then presses Set Paper Origin - which replaces this rough
        origin with the exact one. Without a connection it only sets the origin.
        """
        name = self.current_robot or ""
        saved = self._load_saved_origins().get(name)
        preset = saved or self.robots.get(name, {}).get("paper_origin")
        if not preset:
            self.write_msg("No preset origin stored for this robot")
            return
        self.paper_origin = list(preset)
        angle = self._load_saved_angle(name) if saved else None
        self.paper_angle_deg = angle if angle is not None else float(self.robots.get(name, {}).get("paper_angle_deg", 0.0))
        self._origin_source = "your saved origin" if saved else "the built-in preset (never calibrated yet)"
        self.update_write_status()
        if not self.connected or self.rtde_control is None:
            self.write_msg(f"Using {self._origin_source}. Connect, then press Use Preset again to move there.")
            return
        if self.write_thread is not None and self.write_thread.is_alive():
            self.write_msg("Busy - wait for the current move to finish")
            return
        self.abort_flag.clear()
        self.write_thread = threading.Thread(target=self._goto_preset_worker, daemon=True)
        self.write_thread.start()

    def _goto_preset_worker(self):
        """Travel to the preset XY 3 cm above the hover, then descend to the hover."""
        try:
            self.write_msg(f"Moving to {getattr(self, '_origin_source', 'the preset origin')} ...")
            if not self.apply_pen_tcp():
                return
            p = list(self.paper_origin)
            travel = [p[0], p[1], p[2] + 0.030] + p[3:6]
            with self.motion_lock:
                # Coming from the other side of the robot (e.g. after Home), a straight
                # line would cut past the base column. Lift straight up, turn only the
                # base joint (the arc the arm already sweeps), then come in.
                cur = list(self.rtde_receive.getActualTCPPose())
                turn = math.atan2(p[1], p[0]) - math.atan2(cur[1], cur[0])
                turn = (turn + math.pi) % (2 * math.pi) - math.pi
                if abs(turn) > math.radians(20):
                    up = cur[:2] + [max(cur[2], p[2]) + 0.050] + cur[3:6]
                    if not self._guarded_moveL(up, self.write_speed, self.write_accel):
                        return
                    q = list(self.rtde_receive.getActualQ())
                    q[0] += turn
                    if not self._guarded_moveJ(q, 0.25, 0.3):
                        return
                if not self._guarded_moveL(travel, self.write_speed, self.write_accel):
                    return
                if not self._guarded_moveL(p, self.write_speed * 0.4, self.write_accel):
                    return
            self._jog_reference_at_paper()
            if getattr(self, "_origin_source", "").startswith("your"):
                self.write_msg("At your saved origin. Press Write UPT - or jog and Set Paper Origin to update it.")
            else:
                self.write_msg("At the built-in preset, hovering. Step -> 1 mm, jog Z down until the "
                               "lead touches the paper, then press Set Paper Origin.")
        except Exception as e:
            self.write_msg(f"Move to preset failed: {type(e).__name__}: {e}")
        finally:
            if self.abort_flag.is_set():
                self.write_msg("Move aborted")
            self.abort_flag.clear()

    def invalidate_paper_origin(self, reason: str = "robot homed"):
        """Drop the paper calibration whenever the arm's frame assumptions change."""
        if self.paper_origin is not None:
            self.paper_origin = None
            self.update_write_status()
            self.write_msg(f"Paper origin cleared ({reason}) - recalibrate")

    def update_write_status(self):
        """Refresh the writing panel's calibration indicator (thread-safe)."""
        def update():
            if getattr(self, "write_status_label", None) is None:
                return
            if self.paper_origin is None:
                self.write_status_label.config(text="Not calibrated",
                                               fg=self.colors['danger'])
                for w in getattr(self, "write_buttons", []):
                    w.config(state="disabled")
            else:
                p = self.paper_origin
                self.write_status_label.config(
                    text=f"Origin z={p[2]:.3f} m", fg=self.colors['success'])
                for w in getattr(self, "write_buttons", []):
                    w.config(state="normal")
        self.root.after(0, update)

    def on_close(self):
        """Window close: stop every worker, then disconnect, THEN let Tk die.

        Without this, daemon threads were still calling ur_rtde and Tk while the
        interpreter tore down - the ntdll.dll crash signature. Order matters:
        flags first, a beat for the loops to notice, control disconnected under
        the motion lock so no move can be mid-flight, receive/io last.
        """
        if self._closing:
            return
        self._closing = True
        self.update_position_flag = False
        self.io_update_flag = False
        self.camera_active = False
        self.abort_flag.set()
        with self._jog_cv:
            self._jog_target = None
            self._jog_cv.notify_all()
        if self.voice_active:
            try:
                self.toggle_voice_control()
            except Exception as e:
                print(f"[close] voice stop: {e}")
        time.sleep(0.35)                # position (0.25 s) and io (0.2 s) loops exit
        if self.rtde_control is not None:
            with self.motion_lock:
                for step in ("stopScript", "disconnect"):
                    try:
                        getattr(self.rtde_control, step)()
                    except Exception as e:
                        print(f"[close] control {step}: {e}")
                self.rtde_control = None
        for name in ("rtde_receive", "rtde_io"):
            iface = getattr(self, name, None)
            if iface is not None:
                try:
                    iface.disconnect()
                except Exception as e:
                    print(f"[close] {name}: {e}")
                setattr(self, name, None)
        self.connected = False
        try:
            self.camera.stop()
        except Exception:
            pass
        self.root.destroy()

    def abort_motion(self):
        """STOP: discard any queued jog, halt joint and linear motion, cancel a write."""
        self.abort_flag.set()
        self.is_replaying = False           # a looping replay must end here too
        with self._jog_cv:
            self._jog_target = None
        self._last_sent_target = None
        # Stop under the lock when it can be had quickly - a jog holds it for
        # microseconds, so this is the normal path. If a blocking write stroke
        # holds it, do NOT wait: stopL/stopJ are ur_rtde's documented
        # cross-thread interrupt and must reach the robot now.
        got = self.motion_lock.acquire(timeout=0.3)
        try:
            for stop in ("stopJ", "stopL"):
                try:
                    if self.rtde_control is not None:
                        getattr(self.rtde_control, stop)(2.0)
                except Exception as e:
                    print(f"[stop] {stop} failed: {e}")
        finally:
            if got:
                self.motion_lock.release()
        # The write worker clears the flag itself as it unwinds. With no write
        # running, clear it now or the next jog would be silently dropped.
        if (self.write_thread is None or not self.write_thread.is_alive()) and not self.is_replaying:
            self.abort_flag.clear()
        self.write_msg("STOP - motion halted")

    def _safety_ok(self) -> bool:
        """True when the controller is in a normal, running state."""
        try:
            if hasattr(self.rtde_receive, "getSafetyMode"):
                if int(self.rtde_receive.getSafetyMode()) != 1:
                    return False
        except Exception:
            pass    # older ur_rtde builds omit this; fall back to move results
        return True

    def _guarded_moveL(self, pose, speed, accel) -> bool:
        """A single blocking moveL whose result is actually checked.

        Ignoring moveL return values turns a refused segment into a straight ink
        line across the page, so every move goes through here.
        """
        if self.abort_flag.is_set():
            return False
        try:
            ok = self.rtde_control.moveL(list(pose), speed, accel)
        except Exception as e:
            self.write_msg(f"Move failed: {e}")
            return False
        if ok is False:
            self.write_msg("Move rejected by controller - stopping")
            return False
        return not self.abort_flag.is_set()

    def _guarded_moveJ(self, q, speed, accel) -> bool:
        """A single blocking moveJ whose result is checked (used to turn the base)."""
        if self.abort_flag.is_set():
            return False
        try:
            ok = self.rtde_control.moveJ(list(q), speed, accel)
        except Exception as e:
            self.write_msg(f"Move failed: {e}")
            return False
        if ok is False:
            self.write_msg("Move rejected by controller - stopping")
            return False
        return not self.abort_flag.is_set()

    def _guarded_path(self, path) -> bool:
        """One blended moveL over a whole stroke, result checked."""
        if self.abort_flag.is_set() or not path:
            return False
        try:
            ok = self.rtde_control.moveL(path)
        except Exception as e:
            self.write_msg(f"Stroke failed: {e}")
            return False
        if ok is False:
            self.write_msg("Stroke rejected by controller - stopping")
            return False
        return not self.abort_flag.is_set()

    def start_write(self, rehearse: bool = False):
        """Kick off the writing sequence on a worker thread.

        Never run this inline from voice_callback: a blocking move sequence there
        stalls the speech listener, which makes "stop" unhearable for the whole
        word.
        """
        if not self.connected or self.rtde_control is None:
            self.write_msg("Robot not connected")
            return
        if self.paper_origin is None:
            self.write_msg("Paper origin not set - calibrate first")
            return
        if self.write_thread is not None and self.write_thread.is_alive():
            self.write_msg("Already writing")
            return
        self.abort_flag.clear()
        self.write_thread = threading.Thread(target=self._write_worker,
                                             args=(rehearse,), daemon=True)
        self.write_thread.start()

    def _write_worker(self, rehearse: bool):
        """Draw WRITE_TOKENS. Validates everything offline before moving."""
        try:
            flat = layout_text(WRITE_TOKENS, self.letter_height_m)
            # Turn the word to the paper's direction (0 deg = along +X, the old layout).
            a = math.radians(self.paper_angle_deg)
            ca, sa = math.cos(a), math.sin(a)
            strokes = [[(x * ca - y * sa, x * sa + y * ca) for x, y in s] for s in flat]
            ox, oy = self.paper_origin[0], self.paper_origin[1]

            problems = preflight_write(flat, (ox, oy), area=self.write_area, angle_deg=self.paper_angle_deg)
            if problems:
                self.write_msg("Write aborted - " + problems[0])
                return

            # Re-apply and re-verify the TCP immediately before descending.
            if not self.apply_pen_tcp():
                return

            paper_z = self.paper_origin[2]
            down_z = paper_z + (self.rehearse_lift_m if rehearse else 0.0)
            up_z = down_z + self.pen_lift_m
            rx, ry, rz = self.paper_origin[3], self.paper_origin[4], self.paper_origin[5]
            slow = self.write_speed * 0.4

            label = "Rehearsing" if rehearse else "Writing"
            self.write_msg(f"{label} UPT + heart ({len(strokes)} strokes)")

            with self.motion_lock:
                for idx, stroke in enumerate(strokes):
                    if self.abort_flag.is_set():
                        return              # reported once, in finally
                    if not self._safety_ok():
                        self.write_msg("Write aborted - robot not in a safe state")
                        return

                    sx, sy = stroke[0]
                    # travel high, then plant the pen
                    if not self._guarded_moveL([ox + sx, oy + sy, up_z, rx, ry, rz],
                                               self.write_speed, self.write_accel):
                        return
                    if not self._guarded_moveL([ox + sx, oy + sy, down_z, rx, ry, rz],
                                               slow, self.write_accel):
                        return

                    # One blended path for the stroke. A blend radius at or above
                    # half the shortest segment makes the controller reject the
                    # WHOLE path, so it is clamped; the final point gets 0.
                    blend = safe_blend_radius(stroke, self.write_blend_m)
                    path = []
                    last = len(stroke) - 1
                    for i in range(1, len(stroke)):
                        px, py = stroke[i]
                        path.append([ox + px, oy + py, down_z, rx, ry, rz,
                                     self.write_speed, self.write_accel,
                                     0.0 if i == last else blend])
                    if not self._guarded_path(path):
                        return

                    ex, ey = stroke[-1]
                    if not self._guarded_moveL([ox + ex, oy + ey, up_z, rx, ry, rz],
                                               slow, self.write_accel):
                        return
                    self.write_msg(f"{label}: stroke {idx + 1}/{len(strokes)}")

            self.write_msg(
                "Rehearsal complete - pen never touched the paper" if rehearse
                else "UPT + heart written")
        except Exception as e:
            self.write_msg(f"Write error: {type(e).__name__}: {e}")
        finally:
            # Every abort path - stroke boundary, mid-stroke guarded move,
            # blended path - ends here, so this is where it is reported.
            if self.abort_flag.is_set():
                self.write_msg("Write aborted")
            self.abort_flag.clear()

    def go_to_home(self):
        """Send robot to predefined home position and reset zero reference."""
        # Homing re-captures tcp_reference and moves the arm out of the paper
        # plane, so any existing calibration is now meaningless.
        self.invalidate_paper_origin("robot homed")
        if self.current_robot is None:
            messagebox.showwarning("No Robot Selected", "Please select a robot first")
            return

        home_pos = self.robots[self.current_robot]["home"]

        # Update sliders to match target
        for i, slider_data in enumerate(self.joint_sliders):
            self._set_slider_quietly(slider_data['slider'], home_pos[i])
            deg_value = math.degrees(home_pos[i])
            slider_data['label'].config(text=f"{deg_value:.1f}° ({home_pos[i]:.2f} rad)")

        if self.connected and self.rtde_control is not None:
            try:
                self.info_label.config(text="Moving to home position...")

                speed = 0.5 * self.speed_multiplier      # first move arg = SPEED (v1 mislabeled it)
                accel = 0.8 * self.speed_multiplier

                threading.Thread(target=self.move_and_reset_tcp_zero,
                                 args=(home_pos, speed, accel),
                                 daemon=True).start()

            except Exception as e:
                messagebox.showerror("Movement Error", f"Failed to move to home:\n{str(e)}")
        else:
            messagebox.showinfo("Home Position", "Sliders updated to home position")

    def move_and_reset_tcp_zero(self, home_pos: List[float], speed: float, accel: float):
        """Blocking move to home + update reference pose."""
        try:
            if self.rtde_control is None or self.rtde_receive is None:
                return

            # Move joints to home (synchronous)
            with self.motion_lock:
                self.rtde_control.moveJ(home_pos, speed, accel, False)

            time.sleep(2.0)  # rough wait — production should poll actual position

            # Capture current TCP as new zero point
            self.tcp_reference = self.rtde_receive.getActualTCPPose()
            self.jog_floor_z = None                 # back at Home: the normal jog box again

            # Reset GUI sliders on main thread
            self.root.after(0, self.reset_tcp_sliders_to_zero)
            self.root.after(0, lambda: self.info_label.config(
                text=f"At home position - Zero reference updated"))

        except Exception as e:
            print(f"Error in move_and_reset_tcp_zero: {e}")

    def reset_tcp_sliders_to_zero(self):
        """Set all TCP offset sliders back to 0 after homing."""
        for i in range(3):
            self._set_slider_quietly(self.tcp_sliders[i]['slider'], 0)
            self.tcp_sliders[i]['label'].config(text="0.000 m")

        # Rotation sliders removed — nothing to do here

    # ────────────────────────────────────────────────────────────────
    #                  Periodic Position Polling
    # ────────────────────────────────────────────────────────────────

    def start_position_updates(self):
        """Launch background thread to poll robot pose every ~0.5 s."""
        self.update_position_flag = True
        self.position_thread = threading.Thread(target=self.update_position_loop, daemon=True)
        self.position_thread.start()

    def update_position_loop(self):
        """Poll the real pose 4x/s: text display AND sliders, also during voice.

        v1 paused this while voice was active, which is exactly when the arm moves
        without the sliders knowing - and a stale slider snaps the arm back toward
        its old value on the next touch.
        """
        while self.connected and self.update_position_flag:
            try:
                if self.rtde_receive:
                    tcp_pose = self.rtde_receive.getActualTCPPose()
                    joint_pos = self.rtde_receive.getActualQ()
                    spd = self.rtde_receive.getActualTCPSpeed()
                    moving = math.sqrt(sum(x * x for x in spd[:3])) > 0.001   # 1 mm/s
                    self.root.after(0, self.update_position_display, tcp_pose, joint_pos)
                    self.root.after(0, self._sync_sliders_from_robot, joint_pos, tcp_pose, moving)
                time.sleep(0.25)
            except Exception as e:
                print(f"Position update error: {e}")
                time.sleep(1)

    def update_position_display(self, tcp_pose: List[float], joint_pos: List[float]):
        """Refresh TCP pose display widget with absolute & relative values."""
        try:
            self.tcp_display.config(state="normal")
            self.tcp_display.delete("1.0", tk.END)

            if self.tcp_reference is not None:
                pos_offsets = [tcp_pose[i] - self.tcp_reference[i] for i in range(3)]

                display_text = f"Absolute: [{tcp_pose[0]:.3f}, {tcp_pose[1]:.3f}, {tcp_pose[2]:.3f}] m\n"
                display_text += f"From Zero: [{pos_offsets[0]:+.3f}, {pos_offsets[1]:+.3f}, {pos_offsets[2]:+.3f}] m\n"
                display_text += f"Rotation: [{tcp_pose[3]:.2f}, {tcp_pose[4]:.2f}, {tcp_pose[5]:.2f}] rad"
            else:
                display_text = f"TCP: [{tcp_pose[0]:.3f}, {tcp_pose[1]:.3f}, {tcp_pose[2]:.3f}] m\n"
                display_text += f" [{tcp_pose[3]:.3f}, {tcp_pose[4]:.3f}, {tcp_pose[5]:.3f}] rad"

            self.tcp_display.insert("1.0", display_text)
            self.tcp_display.config(state="disabled")
        except Exception as e:
            print(f"Display update error: {e}")


def main():
    try:
        root = tk.Tk()
        app = RobotControlGUI(root)
        root.mainloop()
    except KeyboardInterrupt:
        print("\nApplication closed")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()