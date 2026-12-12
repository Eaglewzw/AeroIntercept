#!/usr/bin/env python3
"""Record and compose synchronized 3-view AeroIntercept demo videos (MP4 + GIF).

Combines:
  (a) Interceptor FPV (/camera/image) with live end-to-end spatial attention lock
  (b) Gazebo 3D third-person view via an offscreen static spectator_cam entity
  (c) 2D Top-View Trajectory (academic white-background style)
  (d) Relative Distance plot with 0.50 m hit threshold line

Outputs per mode in --out-dir:
  - demo_<mode>.mp4 (1280x720, 25 fps, H.264 yuv420p +faststart)
  - demo_<mode>.gif (800x450, 12 fps, 2-pass palettegen/paletteuse)
  - preview_<mode>_mid.png and preview_<mode>_hit.png in --work-dir for QA
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import cv2
import numpy as np


WORLD_NAME = "aerointercept_park"
SPECTATOR_SDF = "/tmp/aerointercept_spectator_cam.sdf"
SPECTATOR_BRIDGE_YAML = "/tmp/aerointercept_spectator_bridge.yaml"
DEFAULT_CAM_POSE = "-9.5 4.5 9.5 0 0.35 0.105"

MODE_LABELS = {
    "circle": "Circle",
    "sinusoidal": "Sinusoidal",
    "random_walk": "Random Walk",
    "figure_eight": "Figure-Eight",
    "stop_go": "Stop-and-Go",
}


# ---------------------------------------------------------------------------
# Subprocess ROS 2 dual-camera recorder worker (runs under /usr/bin/python3)
# ---------------------------------------------------------------------------

def run_recorder_worker(fpv_avi: str, fpv_meta: str, gz_avi: str, gz_meta: str) -> None:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image

    class DualCamRecorder(Node):
        def __init__(self):
            super().__init__("aerointercept_3view_recorder")
            qos = QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
                depth=4,
            )
            self.fpv_writer = cv2.VideoWriter(
                fpv_avi, cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (640, 360),
            )
            self.gz_writer = cv2.VideoWriter(
                gz_avi, cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (640, 360),
            )
            self.fpv_log = open(fpv_meta, "w", encoding="utf-8")
            self.gz_log = open(gz_meta, "w", encoding="utf-8")
            self.create_subscription(Image, "/camera/image", self._on_fpv, qos)
            self.create_subscription(Image, "/spectator/image", self._on_gz, qos)

        @staticmethod
        def _decode_bgr(msg: Image) -> np.ndarray | None:
            h, w = int(msg.height), int(msg.width)
            if h <= 0 or w <= 0:
                return None
            raw = np.frombuffer(msg.data, dtype=np.uint8)
            enc = (msg.encoding or "").lower()
            if enc in ("rgb8", "bgr8"):
                img = raw.reshape(h, w, 3)
                if enc == "rgb8":
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            elif enc in ("rgba8", "bgra8"):
                img = raw.reshape(h, w, 4)
                img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if enc == "rgba8" else cv2.COLOR_BGRA2BGR)
            else:
                return None
            if (w, h) != (640, 360):
                img = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
            return img

        def _on_fpv(self, msg: Image):
            img = self._decode_bgr(msg)
            if img is None:
                return
            t = time.time()
            self.fpv_writer.write(img)
            self.fpv_log.write(json.dumps({
                "t": t, "src_w": int(msg.width), "src_h": int(msg.height),
            }) + "\n")

        def _on_gz(self, msg: Image):
            img = self._decode_bgr(msg)
            if img is None:
                return
            t = time.time()
            self.gz_writer.write(img)
            self.gz_log.write(json.dumps({"t": t}) + "\n")

        def close(self):
            self.fpv_writer.release()
            self.gz_writer.release()
            self.fpv_log.flush()
            self.fpv_log.close()
            self.gz_log.flush()
            self.gz_log.close()

    rclpy.init()
    node = DualCamRecorder()
    stop = False

    def _handle_signal(_sig, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)
    try:
        while rclpy.ok() and not stop:
            rclpy.spin_once(node, timeout_sec=0.05)
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


# ---------------------------------------------------------------------------
# Academic 3-view composer (1280x720 MP4 + 800x450 GIF + QA previews)
# ---------------------------------------------------------------------------

def load_csv_rows(csv_path: str) -> list[dict]:
    rows = []
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(line for line in f if not line.startswith("#") and line.strip())
        for row in reader:
            if row.get("time_s"):
                rows.append({
                    "t": float(row["time_s"]),
                    "sx": float(row["self_x"]),
                    "sy": float(row["self_y"]),
                    "sz": float(row["self_z"]),
                    "tx": float(row["target_x"]),
                    "ty": float(row["target_y"]),
                    "tz": float(row["target_z"]),
                    "dist": float(row["dist_m"]),
                    "vx": float(row["vx"]),
                    "vy": float(row["vy"]),
                    "vz": float(row["vz"]),
                    "attn_x": float(row.get("attn_x", "nan")),
                    "attn_y": float(row.get("attn_y", "nan")),
                    "attn_sx": float(row.get("attn_sx", "0.06")),
                    "attn_sy": float(row.get("attn_sy", "0.06")),
                    "conf": float(row.get("conf", "1.0")),
                })
    return rows


def load_video_with_meta(avi_path: str, meta_path: str):
    metas = []
    with open(meta_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                metas.append(json.loads(line))
    cap = cv2.VideoCapture(avi_path)
    frames = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        frames.append(img)
    cap.release()
    n = min(len(metas), len(frames))
    ts = np.array([m["t"] for m in metas[:n]], dtype=np.float64)
    return metas[:n], ts, frames[:n]


def find_nearest(ts_arr: np.ndarray, t: float) -> int:
    if len(ts_arr) == 0:
        return -1
    idx = int(np.searchsorted(ts_arr, t))
    if idx <= 0:
        return 0
    if idx >= len(ts_arr):
        return len(ts_arr) - 1
    return idx if abs(ts_arr[idx] - t) < abs(ts_arr[idx - 1] - t) else idx - 1


def draw_dashed_polyline(img, pts, color, thickness=2, dash_len=9, gap_len=6):
    if len(pts) < 2:
        return
    acc = 0.0
    drawing = True
    for i in range(1, len(pts)):
        p0 = np.array(pts[i - 1], dtype=float)
        p1 = np.array(pts[i], dtype=float)
        seg = p1 - p0
        seg_len = float(np.linalg.norm(seg))
        if seg_len < 1e-3:
            continue
        u = seg / seg_len
        pos = 0.0
        while pos < seg_len:
            rem = (dash_len if drawing else gap_len) - acc
            step = min(rem, seg_len - pos)
            if drawing:
                a = tuple(np.round(p0 + u * pos).astype(int))
                b = tuple(np.round(p0 + u * (pos + step)).astype(int))
                cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
            pos += step
            acc += step
            if acc >= (dash_len if drawing else gap_len) - 1e-6:
                acc = 0.0
                drawing = not drawing


def draw_star(img, center, r_outer=10, r_inner=4.5, color=(20, 20, 20)):
    cx, cy = center
    pts = []
    for k in range(10):
        ang = -math.pi / 2.0 + k * math.pi / 5.0
        r = r_outer if k % 2 == 0 else r_inner
        pts.append([int(round(cx + r * math.cos(ang))), int(round(cy + r * math.sin(ang)))])
    cv2.fillPoly(img, [np.array(pts, dtype=np.int32)], color, cv2.LINE_AA)


def draw_dotted_circle(img, center, radius, color=(30, 30, 30), n_dots=20):
    cx, cy = center
    for k in range(n_dots):
        ang = 2.0 * math.pi * k / n_dots
        x = int(round(cx + radius * math.cos(ang)))
        y = int(round(cy + radius * math.sin(ang)))
        cv2.circle(img, (x, y), 1, color, -1, cv2.LINE_AA)


def nice_ticks(vmin: float, vmax: float, count: int = 5):
    span = max(1e-3, vmax - vmin)
    raw = span / max(1, count - 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = mag
    for step_mult in (1.0, 2.0, 2.5, 5.0, 10.0):
        step = step_mult * mag
        if span / step <= count + 1:
            break
    start = math.ceil(vmin / step) * step
    ticks = []
    v = start
    while v <= vmax + 1e-6:
        ticks.append(v)
        v += step
    return ticks


def draw_fpv_panel(frame: np.ndarray, row: dict, mode_label: str, is_hit: bool):
    panel = np.full((360, 640, 3), 255, dtype=np.uint8)
    vid = cv2.resize(frame, (632, 326), interpolation=cv2.INTER_AREA)

    # Overlay live end-to-end visual attention focus (mapped from 640x640 letterbox [-1,1] to 16:9).
    ax, ay = row["attn_x"], row["attn_y"]
    if math.isfinite(ax) and math.isfinite(ay) and row["conf"] > 0.25:
        aspect = 9.0 / 16.0
        u = 0.5 * (ax + 1.0)
        v = 0.5 * (ay / aspect + 1.0)
        if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
            cx = int(round(u * 632))
            cy = int(round(v * 326))
            rx = int(np.clip(row["attn_sx"] * 632 * 1.1, 14, 90))
            ry = int(np.clip((row["attn_sy"] / aspect) * 326 * 1.1, 14, 90))
            x1, y1 = max(2, cx - rx), max(2, cy - ry)
            x2, y2 = min(630, cx + rx), min(324, cy + ry)
            cv2.rectangle(vid, (x1, y1), (x2, y2), (0, 200, 0), 2, cv2.LINE_AA)
            cv2.drawMarker(vid, (cx, cy), (0, 220, 0), cv2.MARKER_CROSS, 10, 1, cv2.LINE_AA)

    panel[30:356, 4:636] = vid
    cv2.rectangle(panel, (4, 30), (636, 356), (180, 180, 180), 1)

    spd = math.sqrt(row["vx"] ** 2 + row["vy"] ** 2 + row["vz"] ** 2)
    title = f"(a) Interceptor FPV  [{mode_label}]"
    cv2.putText(panel, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (30, 30, 30), 1, cv2.LINE_AA)
    info = f"d={row['dist']:.2f}m  v={spd:.1f}m/s" + ("  [HIT]" if is_hit else "")
    info_col = (0, 135, 40) if is_hit else (60, 60, 60)
    cv2.putText(panel, info, (405, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.46, info_col, 1, cv2.LINE_AA)
    return panel


def draw_gz_panel(gz_frame: np.ndarray, t_rel: float):
    panel = np.full((360, 640, 3), 255, dtype=np.uint8)
    vid = cv2.resize(gz_frame, (632, 326), interpolation=cv2.INTER_AREA)
    panel[30:356, 4:636] = vid
    cv2.rectangle(panel, (4, 30), (636, 356), (180, 180, 180), 1)

    cv2.putText(panel, "(b) Gazebo 3D View", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(panel, f"t = {t_rel:.2f} s", (540, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (60, 60, 60), 1, cv2.LINE_AA)
    return panel


def draw_plots_panel(rows, cur_idx: int, bounds: tuple, t_max: float, d_max: float, is_hit: bool):
    panel = np.full((360, 1280, 3), 255, dtype=np.uint8)
    BLUE = (230, 30, 20)
    RED = (20, 20, 230)
    GRID = (210, 210, 210)
    AXIS = (30, 30, 30)

    t0 = rows[0]["t"]
    cur = rows[cur_idx]
    sub = rows[:cur_idx + 1]

    px0, py0, px1, py1 = 80, 34, 624, 318
    pw, ph = px1 - px0, py1 - py0

    e_min, e_max, n_min, n_max = bounds
    e_pad = max(1.5, (e_max - e_min) * 0.12)
    n_pad = max(1.5, (n_max - n_min) * 0.15)
    e0, e1 = e_min - e_pad, e_max + e_pad
    n0, n1 = n_min - n_pad, n_max + n_pad

    scale = min(pw / max(1.0, e1 - e0), ph / max(1.0, n1 - n0))
    ec, nc = 0.5 * (e0 + e1), 0.5 * (n0 + n1)
    e0, e1 = ec - (pw / scale) * 0.5, ec + (pw / scale) * 0.5
    n0, n1 = nc - (ph / scale) * 0.5, nc + (ph / scale) * 0.5

    def en2p(east, north):
        x = int(round(px0 + (east - e0) * scale))
        y = int(round(py1 - (north - n0) * scale))
        return (x, y)

    for ev in nice_ticks(e0, e1, 6):
        gx = int(round(px0 + (ev - e0) * scale))
        if px0 <= gx <= px1:
            cv2.line(panel, (gx, py0), (gx, py1), GRID, 1)
            cv2.line(panel, (gx, py1), (gx, py1 + 4), AXIS, 1)
            cv2.putText(panel, f"{ev:.1f}", (gx - 12, py1 + 17),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, AXIS, 1, cv2.LINE_AA)
    for nv in nice_ticks(n0, n1, 5):
        gy = int(round(py1 - (nv - n0) * scale))
        if py0 <= gy <= py1:
            cv2.line(panel, (px0, gy), (px1, gy), GRID, 1)
            cv2.line(panel, (px0 - 4, gy), (px0, gy), AXIS, 1)
            cv2.putText(panel, f"{nv:.1f}", (px0 - 34, gy + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, AXIS, 1, cv2.LINE_AA)

    cv2.rectangle(panel, (px0, py0), (px1, py1), AXIS, 1)

    if len(sub) >= 2:
        pts_s = [en2p(r["sy"], r["sx"]) for r in sub]
        pts_t = [en2p(r["ty"], r["tx"]) for r in sub]
        cv2.polylines(panel, [np.array(pts_s, dtype=np.int32)], False, BLUE, 2, cv2.LINE_AA)
        draw_dashed_polyline(panel, pts_t, RED, thickness=2, dash_len=8, gap_len=5)

    s0 = en2p(rows[0]["sy"], rows[0]["sx"])
    t0_pt = en2p(rows[0]["ty"], rows[0]["tx"])
    cv2.rectangle(panel, (s0[0] - 5, s0[1] - 5), (s0[0] + 5, s0[1] + 5), BLUE, -1)
    cv2.rectangle(panel, (t0_pt[0] - 5, t0_pt[1] - 5), (t0_pt[0] + 5, t0_pt[1] + 5), RED, -1)

    ps = en2p(cur["sy"], cur["sx"])
    pt = en2p(cur["ty"], cur["tx"])
    if is_hit:
        draw_dotted_circle(panel, pt, max(10, int(0.5 * scale)), (30, 30, 30), n_dots=18)
        draw_star(panel, ps, r_outer=10, r_inner=4.2, color=(15, 15, 15))
    else:
        cv2.circle(panel, ps, 4, BLUE, -1, cv2.LINE_AA)
        cv2.circle(panel, pt, 4, RED, -1, cv2.LINE_AA)

    title_c = f"(c) 2D Top-View Trajectory | d = {cur['dist']:.3f} m"
    cv2.putText(panel, title_c, (px0, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, AXIS, 1, cv2.LINE_AA)
    cv2.putText(panel, "East (m)", (px0 + pw // 2 - 28, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.44, AXIS, 1, cv2.LINE_AA)
    cv2.putText(panel, "North", (6, py0 + ph // 2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, AXIS, 1, cv2.LINE_AA)
    cv2.putText(panel, "(m)", (12, py0 + ph // 2 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, AXIS, 1, cv2.LINE_AA)

    lx, ly = px0 + 10, py0 + 8
    cv2.rectangle(panel, (lx, ly), (lx + 126, ly + 72), (255, 255, 255), -1)
    cv2.rectangle(panel, (lx, ly), (lx + 126, ly + 72), (185, 185, 185), 1)
    cv2.line(panel, (lx + 8, ly + 14), (lx + 30, ly + 14), BLUE, 2)
    cv2.putText(panel, "Interceptor", (lx + 36, ly + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, AXIS, 1, cv2.LINE_AA)
    draw_dashed_polyline(panel, [(lx + 8, ly + 31), (lx + 30, ly + 31)], RED, 2, 6, 4)
    cv2.putText(panel, "Target UAV", (lx + 36, ly + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.38, AXIS, 1, cv2.LINE_AA)
    cv2.rectangle(panel, (lx + 15, ly + 43), (lx + 23, ly + 51), BLUE, -1)
    cv2.putText(panel, "Start", (lx + 36, ly + 51), cv2.FONT_HERSHEY_SIMPLEX, 0.38, AXIS, 1, cv2.LINE_AA)
    draw_star(panel, (lx + 19, ly + 62), r_outer=5.5, r_inner=2.4, color=(15, 15, 15))
    cv2.putText(panel, "Hit (<0.5m)", (lx + 36, ly + 66), cv2.FONT_HERSHEY_SIMPLEX, 0.38, AXIS, 1, cv2.LINE_AA)

    dx0, dy0, dx1, dy1 = 720, 34, 1264, 318
    dw, dh = dx1 - dx0, dy1 - dy0
    t_span = max(1.0, t_max * 1.05)

    def td2p(t, d):
        x = int(round(dx0 + dw * min(1.0, max(0.0, (t - t0) / t_span))))
        y = int(round(dy1 - dh * min(1.0, max(0.0, d / max(1.0, d_max)))))
        return (x, y)

    for tv in nice_ticks(0.0, t_span, 6):
        gx = int(round(dx0 + dw * (tv / t_span)))
        if dx0 <= gx <= dx1:
            cv2.line(panel, (gx, dy0), (gx, dy1), GRID, 1)
            cv2.line(panel, (gx, dy1), (gx, dy1 + 4), AXIS, 1)
            cv2.putText(panel, f"{tv:.1f}", (gx - 10, dy1 + 17),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, AXIS, 1, cv2.LINE_AA)
    for dv in nice_ticks(0.0, d_max, 6):
        gy = int(round(dy1 - dh * (dv / d_max)))
        if dy0 <= gy <= dy1:
            cv2.line(panel, (dx0, gy), (dx1, gy), GRID, 1)
            cv2.line(panel, (dx0 - 4, gy), (dx0, gy), AXIS, 1)
            cv2.putText(panel, f"{dv:.1f}", (dx0 - 34, gy + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, AXIS, 1, cv2.LINE_AA)

    cv2.rectangle(panel, (dx0, dy0), (dx1, dy1), AXIS, 1)

    _, hy = td2p(t0, 0.5)
    for x in range(dx0, dx1, 6):
        cv2.circle(panel, (x, hy), 1, (30, 30, 30), -1)

    if len(sub) >= 2:
        pts_d = np.array([td2p(r["t"], r["dist"]) for r in sub], dtype=np.int32)
        cv2.polylines(panel, [pts_d], False, BLUE, 2, cv2.LINE_AA)
    pd = td2p(cur["t"], cur["dist"])
    cv2.circle(panel, pd, 4, BLUE, -1, cv2.LINE_AA)

    if is_hit:
        draw_dashed_polyline(panel, [(pd[0], dy0), (pd[0], dy1)], RED, thickness=2, dash_len=7, gap_len=5)

    cv2.putText(panel, "(d) Relative Distance (Interceptor to Target)", (dx0, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, AXIS, 1, cv2.LINE_AA)
    cv2.putText(panel, "Time (s)", (dx0 + dw // 2 - 26, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.44, AXIS, 1, cv2.LINE_AA)
    cv2.putText(panel, "Dist", (646, dy0 + dh // 2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, AXIS, 1, cv2.LINE_AA)
    cv2.putText(panel, "(m)", (650, dy0 + dh // 2 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, AXIS, 1, cv2.LINE_AA)

    dlx, dly = dx0 + 10, dy1 - 52
    cv2.rectangle(panel, (dlx, dly), (dlx + 158, dly + 44), (255, 255, 255), -1)
    cv2.rectangle(panel, (dlx, dly), (dlx + 158, dly + 44), (185, 185, 185), 1)
    draw_dashed_polyline(panel, [(dlx + 8, dly + 14), (dlx + 30, dly + 14)], RED, 2, 6, 4)
    hit_txt = f"Hit t = {cur['t'] - t0:.2f} s" if is_hit else f"t = {cur['t'] - t0:.2f} s"
    cv2.putText(panel, hit_txt, (dlx + 36, dly + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, AXIS, 1, cv2.LINE_AA)
    for x in range(dlx + 8, dlx + 30, 5):
        cv2.circle(panel, (x, dly + 32), 1, (30, 30, 30), -1)
    cv2.putText(panel, "Threshold 0.50 m", (dlx + 36, dly + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.38, AXIS, 1, cv2.LINE_AA)

    return panel


def compose_3view(
    mode_label: str,
    csv_path: str,
    fpv_avi: str,
    fpv_meta: str,
    gz_avi: str,
    gz_meta: str,
    out_mp4: str,
    out_gif: str,
    preview_mid_png: str | None = None,
    preview_hit_png: str | None = None,
) -> None:
    rows = load_csv_rows(csv_path)
    _, fpv_ts, fpv_frames = load_video_with_meta(fpv_avi, fpv_meta)
    _, gz_ts, gz_frames = load_video_with_meta(gz_avi, gz_meta)

    if not rows or not fpv_frames or not gz_frames:
        raise RuntimeError(f"empty input (rows={len(rows)}, fpv={len(fpv_frames)}, gz={len(gz_frames)})")

    csv_ts = np.array([r["t"] for r in rows], dtype=np.float64)
    hit_idx = min(range(len(rows)), key=lambda i: rows[i]["dist"])
    rows = rows[:hit_idx + 1]
    csv_ts = csv_ts[:hit_idx + 1]

    t_start = rows[0]["t"]
    t_end = rows[-1]["t"]
    t_dur = max(1.0, t_end - t_start)

    all_e = [r["sy"] for r in rows] + [r["ty"] for r in rows]
    all_n = [r["sx"] for r in rows] + [r["tx"] for r in rows]
    bounds = (min(all_e), max(all_e), min(all_n), max(all_n))
    d_max = max(5.0, math.ceil(max(r["dist"] for r in rows) * 1.10))

    out_fps = 25.0
    Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
    Path(out_gif).parent.mkdir(parents=True, exist_ok=True)
    tmp_avi = out_mp4 + ".tmp.avi"
    writer = cv2.VideoWriter(tmp_avi, cv2.VideoWriter_fourcc(*"MJPG"), out_fps, (1280, 720))

    n_frames = int(math.ceil(t_dur * out_fps)) + 1
    mid_k = n_frames // 2
    last_composite = None
    for k in range(n_frames):
        t = min(t_end, t_start + k / out_fps)
        ri = find_nearest(csv_ts, t)
        fi = find_nearest(fpv_ts, t)
        gi = find_nearest(gz_ts, t)
        is_hit = (ri == len(rows) - 1) and (rows[ri]["dist"] <= 0.55)

        p_fpv = draw_fpv_panel(fpv_frames[fi], rows[ri], mode_label, is_hit)
        p_gz = draw_gz_panel(gz_frames[gi], t - t_start)
        p_pl = draw_plots_panel(rows, ri, bounds, t_dur, d_max, is_hit)

        comp = np.vstack([np.hstack([p_fpv, p_gz]), p_pl])
        writer.write(comp)
        if k == mid_k and preview_mid_png:
            cv2.imwrite(preview_mid_png, comp)
        last_composite = comp

    if last_composite is not None:
        if preview_hit_png:
            cv2.imwrite(preview_hit_png, last_composite)
        for _ in range(int(out_fps * 1.5)):
            writer.write(last_composite)

    writer.release()

    subprocess.run([
        "ffmpeg", "-y", "-i", tmp_avi,
        "-c:v", "libx264", "-preset", "medium", "-crf", "22",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        out_mp4,
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    palette = out_mp4 + ".palette.png"
    vf_scale = "fps=12,scale=800:-1:flags=lanczos"
    subprocess.run([
        "ffmpeg", "-y", "-i", out_mp4,
        "-vf", f"{vf_scale},palettegen=max_colors=128:stats_mode=diff",
        palette,
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([
        "ffmpeg", "-y", "-i", out_mp4, "-i", palette,
        "-lavfi", f"{vf_scale} [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3",
        out_gif,
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    for tmp in (tmp_avi, palette):
        if os.path.exists(tmp):
            os.remove(tmp)

    print(
        f"OK -> {out_mp4} ({os.path.getsize(out_mp4)/1024:.0f} KB) | "
        f"{out_gif} ({os.path.getsize(out_gif)/1024:.0f} KB)",
        flush=True,
    )


# ---------------------------------------------------------------------------
# End-to-end capture orchestrator using AeroIntercept Gazebo stack + Actor
# ---------------------------------------------------------------------------

def write_spectator_configs(cam_pose: str, fov: float) -> None:
    Path(SPECTATOR_BRIDGE_YAML).write_text(
        '- ros_topic_name: "/spectator/image"\n'
        f'  gz_topic_name: "/world/{WORLD_NAME}/model/spectator_cam/link/cam_link/sensor/spectator_sensor/image"\n'
        '  ros_type_name: "sensor_msgs/msg/Image"\n'
        '  gz_type_name: "gz.msgs.Image"\n'
        '  direction: GZ_TO_ROS\n',
        encoding="utf-8",
    )
    Path(SPECTATOR_SDF).write_text(f"""<?xml version="1.0" ?>
<sdf version="1.9">
  <model name="spectator_cam">
    <static>true</static>
    <pose>{cam_pose}</pose>
    <link name="cam_link">
      <sensor name="spectator_sensor" type="camera">
        <always_on>true</always_on>
        <update_rate>25</update_rate>
        <visualize>false</visualize>
        <camera>
          <horizontal_fov>{fov:.2f}</horizontal_fov>
          <image>
            <width>640</width>
            <height>360</height>
            <format>R8G8B8</format>
          </image>
          <clip>
            <near>0.1</near>
            <far>300</far>
          </clip>
        </camera>
      </sensor>
    </link>
  </model>
</sdf>
""", encoding="utf-8")


def spawn_spectator_cam() -> None:
    res = subprocess.run(
        [
            "gz", "service", "-s", f"/world/{WORLD_NAME}/create",
            "--reqtype", "gz.msgs.EntityFactory", "--reptype", "gz.msgs.Boolean",
            "--timeout", "5000", "--req", f'sdf_filename: "{SPECTATOR_SDF}"',
        ],
        capture_output=True, text=True, timeout=10,
    )
    print(f"[3view] spawn_spectator_cam rc={res.returncode} out={res.stdout.strip()}", flush=True)


def capture_mode(mode: str, args) -> bool:
    import torch
    from aerointercept.config import DotDict
    from aerointercept.end_to_end.policy import EndToEndActorCritic
    from aerointercept.gazebo.checkpoint import load_model_weights, validate_task_checkpoint
    from aerointercept.gazebo.config import load_gazebo_config
    from aerointercept.gazebo.environment import GazeboInterceptEnv
    from aerointercept.gazebo.process import maybe_launch

    cfg = load_gazebo_config(args.config)
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    validate_task_checkpoint(checkpoint, cfg)
    model_config = DotDict(dict(cfg.end_to_end.model))
    model_config["pretrained_weights"] = None
    model = EndToEndActorCritic(model_config).to(device).eval()
    load_model_weights(model, checkpoint, dict(cfg.end_to_end.model))

    write_spectator_configs(args.cam_pose, args.fov)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for attempt in range(1, args.max_attempts + 1):
        seed = args.seed + attempt - 1
        tag = f"{mode}_a{attempt}"
        csv_path = str(work_dir / f"{tag}.csv")
        fpv_avi = str(work_dir / f"{tag}_fpv.avi")
        fpv_meta = str(work_dir / f"{tag}_fpv.jsonl")
        gz_avi = str(work_dir / f"{tag}_gz.avi")
        gz_meta = str(work_dir / f"{tag}_gz.jsonl")

        launch_args = argparse.Namespace(
            launch=True, headless=True, mode=mode, seed=seed,
            initial_distance=float(cfg.gazebo.task.reset_target_distance_m),
        )
        stack = maybe_launch(launch_args, str(cfg.gazebo.bridge.socket))
        bridge_proc = None
        rec_proc = None
        env = None
        try:
            spawn_spectator_cam()
            time.sleep(1.0)
            bridge_proc = subprocess.Popen(
                [
                    "bash", "-c",
                    f"source /opt/ros/humble/setup.bash && ros2 run ros_gz_bridge parameter_bridge "
                    f"--ros-args -p config_file:={SPECTATOR_BRIDGE_YAML}",
                ],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            time.sleep(1.5)
            env = GazeboInterceptEnv(cfg, str(cfg.gazebo.bridge.socket), mode=mode, seed=seed)
            frames, _, _ = env.reset()
            model.actor.reset_memory()

            rec_proc = subprocess.Popen(
                [
                    "bash", "-c",
                    f"source /opt/ros/humble/setup.bash && /usr/bin/python3 {os.path.abspath(__file__)} "
                    f"--recorder-worker {fpv_avi} {fpv_meta} {gz_avi} {gz_meta}",
                ],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            # Wait briefly for recorder to capture initial frames before flight starts.
            time.sleep(0.3)

            csv_rows = []
            final = None
            for _ in range(int(cfg.gazebo.task.episode_max_steps)):
                snap = env._last_snapshot
                t_now = time.time()
                own_state = env.actor_self_state()
                own_tensor = None if own_state is None else torch.from_numpy(own_state[None]).to(device)
                with torch.no_grad():
                    outputs = model.actor.act(
                        torch.from_numpy(frames[None]).to(device),
                        deterministic=True, self_state=own_tensor,
                    )
                    action = outputs[0][0].cpu().numpy()
                    conf = float(torch.sigmoid(outputs[4][0]).item())
                    weights = outputs[5][0].detach().cpu()
                    h, w = weights.shape
                    xs = (torch.arange(w) + 0.5) * 2.0 / w - 1.0
                    ys = (torch.arange(h) + 0.5) * 2.0 / h - 1.0
                    mx = float((weights * xs[None, :]).sum())
                    my = float((weights * ys[:, None]).sum())
                    sx = math.sqrt(max(1e-4, float((weights * (xs[None, :] - mx).square()).sum())))
                    sy = math.sqrt(max(1e-4, float((weights * (ys[:, None] - my).square()).sum())))

                sp = snap["interceptor_position"]
                tp = snap["target_position"]
                sv = snap["interceptor_velocity"]
                dist = math.dist(sp, tp)
                csv_rows.append({
                    "time_s": t_now,
                    "self_x": sp[0], "self_y": sp[1], "self_z": sp[2],
                    "target_x": tp[0], "target_y": tp[1], "target_z": tp[2],
                    "dist_m": dist,
                    "vx": sv[0], "vy": sv[1], "vz": sv[2],
                    "attn_x": mx, "attn_y": my, "attn_sx": sx, "attn_sy": sy,
                    "conf": conf,
                })

                frames, _, terminated, truncated, _, info = env.step(action)
                if terminated or truncated:
                    snap = env._last_snapshot
                    sp = snap["interceptor_position"]
                    tp = snap["target_position"]
                    sv = snap["interceptor_velocity"]
                    final = info["final"]
                    csv_rows.append({
                        "time_s": time.time(),
                        "self_x": sp[0], "self_y": sp[1], "self_z": sp[2],
                        "target_x": tp[0], "target_y": tp[1], "target_z": tp[2],
                        "dist_m": float(final["minimum_distance"]),
                        "vx": sv[0], "vy": sv[1], "vz": sv[2],
                        "attn_x": mx, "attn_y": my, "attn_sx": sx, "attn_sy": sy,
                        "conf": conf,
                    })
                    break

            time.sleep(0.3)
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
                writer.writeheader()
                writer.writerows(csv_rows)

            outcome = final["outcome"] if final else "unknown"
            min_d = float(final["minimum_distance"]) if final and final.get("minimum_distance") is not None else 999.0
            print(f"[3view] mode={mode} attempt={attempt} seed={seed} outcome={outcome} min_d={min_d:.3f}m", flush=True)
        finally:
            for proc in (rec_proc, bridge_proc):
                if proc is not None and proc.poll() is None:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                        proc.wait(timeout=4)
                    except Exception:
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        except Exception:
                            pass
            if env is not None:
                env.close()
            if stack is not None:
                stack.close()
            time.sleep(1.5)

        if outcome == "hit":
            label = MODE_LABELS.get(mode, mode)
            out_mp4 = str(out_dir / f"demo_{mode}.mp4")
            out_gif = str(out_dir / f"demo_{mode}.gif")
            preview_mid = str(work_dir / f"preview_{mode}_mid.png")
            preview_hit = str(work_dir / f"preview_{mode}_hit.png")
            compose_3view(
                label, csv_path, fpv_avi, fpv_meta, gz_avi, gz_meta,
                out_mp4, out_gif, preview_mid, preview_hit,
            )
            return True

    print(f"[3view] FAILED to record HIT for mode={mode} after {args.max_attempts} attempts", flush=True)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recorder-worker", nargs=4, metavar=("FPV_AVI", "FPV_META", "GZ_AVI", "GZ_META"))
    parser.add_argument("--compose-only", nargs=8, metavar=("LABEL", "CSV", "FPV_AVI", "FPV_META", "GZ_AVI", "GZ_META", "OUT_MP4", "OUT_GIF"))
    parser.add_argument("--config", default="configs/gazebo_feedback.yaml")
    parser.add_argument("--checkpoint", default="artifacts/runs/training/adaptive_s2_20261212/best.pt")
    parser.add_argument("--modes", default="figure_eight,sinusoidal,circle")
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--max-attempts", type=int, default=4)
    parser.add_argument("--cam-pose", default=DEFAULT_CAM_POSE)
    parser.add_argument("--fov", type=float, default=1.32)
    parser.add_argument("--out-dir", default="artifacts/runs/demos/3view_20261212")
    parser.add_argument("--work-dir", default="/tmp/aerointercept_3view")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if args.recorder_worker:
        run_recorder_worker(*args.recorder_worker)
        return
    if args.compose_only:
        compose_3view(*args.compose_only)
        return

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for mode in modes:
        capture_mode(mode, args)


if __name__ == "__main__":
    main()
