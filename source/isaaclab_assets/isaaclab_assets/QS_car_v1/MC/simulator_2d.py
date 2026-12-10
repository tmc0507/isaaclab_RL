#!/usr/bin/env python3
"""Local browser lab for QCar Recovery. Uses NumPy and runs without Isaac Sim."""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from deploy_model import (
    BINS, CONTROL_DT, COUNTS_PER_M, DEFAULT_CHECKPOINT, LIDAR_NEAR_M, LIDAR_POLICY_M,
    LIDAR_SDK_M, MAX_SCAN_AGE_S, WHEELBASE_M, RecoveryActor, RecoveryController,
)

# Import only the geometry and certified layout generators. These modules do not import Isaac Sim.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mixed.layouts import BODY, BOUNDS, REAR_X, TYPE_IDS, footprint_clearance
from mixed.recovery_layouts import MIN_REVERSE_M, PREVIEW_M, make_recovery_layout

PHYSICS_DT = 0.01
CONTROL_STEPS = round(CONTROL_DT / PHYSICS_DT)
RAYS_PER_STEP = BINS // CONTROL_STEPS
EPISODE_S = 20.0
LIDAR_MOUNT = (-0.01227, -0.00045)
LIDAR_HEIGHT_M = 0.16152
MARGIN_M = 0.04
BEARINGS = np.arange(BINS) * (2 * np.pi / BINS)
STRAIGHT_SAMPLES = np.linspace(0.0, PREVIEW_M, 37)
SCENES = {
    "A02": "Chữ U hẹp",
    "A07": "Chữ U tường xiên",
    "A10": "Khe tường liền",
    "A11": "Chữ U tường cong",
    "A12": "Chữ U gấp khúc",
    "B01": "Cua trái 90°",
    "B02": "Cua phải 90°",
    "B12": "Khe giữa hai dãy thùng",
    "C09": "Khe giả phía trước",
    "D12": "Thùng chắn ba phía",
    "F05": "Khe dài và khoang quay hẹp",
}


def cast_boxes(origin, directions, centers, rotations, half_sizes):
    """Slab intersections in the local frame of each oriented rectangle."""
    if not len(centers):
        return np.full(len(directions), np.inf)
    positions = np.einsum("ni,nij->nj", origin - centers, rotations)
    rays = np.einsum("ri,nij->rnj", directions, rotations)
    parallel = np.abs(rays) < 1e-8
    denominator = np.where(parallel, 1.0, rays)
    a = (-half_sizes - positions) / denominator
    b = (half_sizes - positions) / denominator
    low = np.where(parallel, -np.inf, np.minimum(a, b)).max(axis=-1)
    high = np.where(parallel, np.inf, np.maximum(a, b)).min(axis=-1)
    inside_parallel_slabs = ((~parallel) | (np.abs(positions) <= half_sizes + 1e-8)).all(axis=-1)
    distance = np.where(low >= 0.0, low, high)
    good = inside_parallel_slabs & (high >= np.maximum(low, 0.0)) & (distance <= LIDAR_SDK_M)
    return np.where(good, distance, np.inf).min(axis=1)


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack((np.stack((c, -s), axis=-1), np.stack((s, c), axis=-1)), axis=-2)


def wrap_angle(value):
    return math.atan2(math.sin(value), math.cos(value))


class Simulator2D:
    """Rear-axle Ackermann model with rolling LiDAR and a physical footprint."""

    def __init__(self, actor, scene="B12", seed=7103, variant=0):
        self.controller = RecoveryController(actor)
        self.reset(scene, seed, variant)

    def reset(self, scene, seed, variant):
        if scene not in SCENES or type(seed) is not int or not 0 <= seed <= 2**31 - 1:
            raise ValueError("Choose a listed scene and a valid seed.")
        if type(variant) is not int or not 0 <= variant <= 127:
            raise ValueError("Variant must be an integer from 0 to 127.")
        self.scene, self.seed, self.variant = scene, seed, variant
        layout_seed = seed + TYPE_IDS.index(scene) * 53 + variant * 1009 + 10000019
        self.layout = make_recovery_layout(scene, layout_seed, MARGIN_M)
        self.pose = self.layout.witness[0].copy()
        self.start = self.pose.copy()
        self.exit_yaw = float(self.layout.witness[-1, 2])
        heading = np.array([math.cos(self.pose[2]), math.sin(self.pose[2])])
        self.rear = self.pose[:2] + REAR_X * heading
        laser_boxes = [o for o in self.layout.obstacles
                       if abs(o.position[2] - LIDAR_HEIGHT_M) <= o.size[2] / 2]
        self.centers = np.array([o.position[:2] for o in laser_boxes]).reshape(-1, 2)
        self.rotations = rotation(np.array([o.yaw for o in laser_boxes]))
        self.half_sizes = np.array([o.size[:2] for o in laser_boxes]).reshape(-1, 2) / 2
        self.obstacles = [[*o.position[:2], *o.size[:2], o.yaw] for o in self.layout.obstacles]
        self.rng = np.random.default_rng(layout_seed)
        self.dropout = self.rng.uniform(0.20, 0.27)
        self.delay_ticks = int(self.rng.integers(1, 6))
        self.tick = self.generation = self.scan_number = 0
        self.scan_tick = None
        self.delivery = None
        self.pending_ranges = np.zeros(BINS)
        self.pending_rays = np.zeros((BINS, 4))
        self.ranges = np.zeros(BINS)
        self.rays = np.zeros((BINS, 4))
        self.velocity = self.steering = self.yaw_rate = self.encoder = self.gyro = self.imu_yaw = 0.0
        self.encoder_distance = self.reverse = self.distance = 0.0
        self.previous_count = self.gear = self.gear_changes = self.handoff_ticks = 0
        self.outcome = "ready"
        self.trail = deque([self.pose[:2].tolist()], maxlen=200)
        self.speed_history = deque([0.0], maxlen=72)
        self.controller.reset()
        self.command = self.controller.stop("waiting_for_scan")
        self._check_handoff()

    @property
    def scan_age(self):
        return (self.tick - self.scan_tick) * PHYSICS_DT if self.scan_tick is not None else 1.0

    def _scan(self):
        group = (self.tick - 1) % CONTROL_STEPS
        # Temporal direction matches the clockwise SDK profile, while bins stay body-frame ordered.
        bins = -np.arange(group * RAYS_PER_STEP, (group + 1) * RAYS_PER_STEP) % BINS
        yaw = self.pose[2]
        origin = self.pose[:2] + rotation(yaw) @ LIDAR_MOUNT
        angles = yaw + BEARINGS[bins]
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        distance = cast_boxes(origin, directions, self.centers, self.rotations, self.half_sizes)
        seen = np.isfinite(distance) & (self.rng.random(len(bins)) >= self.dropout)
        ranges = np.where(seen, np.clip(distance, LIDAR_NEAR_M, LIDAR_POLICY_M), 0.0)
        self.pending_ranges[bins] = ranges
        self.pending_rays[bins, :2] = origin
        self.pending_rays[bins, 2:] = origin + directions * ranges[:, None]
        if self.tick % CONTROL_STEPS == 0:
            self.delivery = (self.tick, self.pending_ranges.copy(), self.pending_rays.copy())
        if self.delivery is not None and self.tick >= self.delivery[0] + self.delay_ticks:
            self.scan_tick, self.ranges, self.rays = self.delivery
            self.scan_number += 1
            self.delivery = None

    def _physics(self):
        # shortcut: first-order actuator response, replace with measured hardware response when available.
        self.velocity += (1 - math.exp(-PHYSICS_DT / .08)) * (self.command.linear_velocity_mps - self.velocity)
        self.steering += (1 - math.exp(-PHYSICS_DT / .06)) * (self.command.steering_angle_rad - self.steering)
        distance = self.velocity * PHYSICS_DT
        turn = distance * math.tan(self.steering) / WHEELBASE_M
        mid = self.pose[2] + turn / 2
        yaw = wrap_angle(self.pose[2] + turn)
        rear = self.rear + distance * np.sinc(turn / (2 * math.pi)) * np.array([math.cos(mid), math.sin(mid)])
        xy = rear - REAR_X * np.array([math.cos(yaw), math.sin(yaw)])
        pose = np.array([*xy, yaw])
        self.tick += 1
        if footprint_clearance(pose[None], self.layout.obstacles, margin=0.0)[0] <= 0.0:
            self.velocity = 0.0
            self.yaw_rate = 0.0
            self.outcome = "collision"
            return
        self.pose, self.rear = pose, rear
        self.yaw_rate = turn / PHYSICS_DT
        self.encoder_distance += distance
        count = round(self.encoder_distance * COUNTS_PER_M)
        self.encoder = (count - self.previous_count) / (COUNTS_PER_M * PHYSICS_DT)
        self.previous_count = count
        self.gyro = self.yaw_rate + self.rng.normal(0.0, 0.067)
        self.imu_yaw = wrap_angle(self.imu_yaw + self.gyro * PHYSICS_DT)
        self.distance += abs(distance)
        self.reverse += max(-distance, 0.0)
        if abs(self.velocity) > .06:
            gear = 1 if self.velocity > 0 else -1
            self.gear_changes += int(bool(self.gear) and gear != self.gear)
            self.gear = gear
        self._scan()

    def _check_handoff(self):
        xy, yaw = self.pose[:2], self.pose[2]
        error = abs(wrap_angle(self.exit_yaw - yaw))
        heading = np.array([math.cos(yaw), math.sin(yaw)])
        poses = np.column_stack((xy + STRAIGHT_SAMPLES[:, None] * heading,
                                 np.full(len(STRAIGHT_SAMPLES), yaw)))
        clearance = footprint_clearance(poses, self.layout.obstacles, margin=MARGIN_M)
        first_block = np.flatnonzero(clearance <= 0.0)
        self.straight_m = float(STRAIGHT_SAMPLES[max(0, first_block[0] - 1)]) if len(first_block) else PREVIEW_M
        depth = self.layout.reverse_out_depth_m
        pointing_in = -math.cos(error)
        overhang = max(BODY[0] * pointing_in, BODY[1] * pointing_in) + BODY[3] * abs(math.sin(error))
        outward = np.array([math.cos(self.exit_yaw), math.sin(self.exit_yaw)])
        clear_slot = depth == 0.0 or (xy - self.start[:2]) @ outward >= depth + overhang + MARGIN_M
        self.checks = {
            "heading": error <= math.radians(15.0), "straight": self.straight_m >= PREVIEW_M,
            "reversed": self.reverse >= MIN_REVERSE_M and bool(clear_slot),
            "settled": abs(self.velocity) <= .10 and abs(self.yaw_rate) <= .30 and
                       max(abs(self.steering), abs(self.command.steering_angle_rad)) <= math.radians(8.0),
            "scan": self.scan_tick is not None and self.scan_age <= MAX_SCAN_AGE_S + 1e-6,
        }
        self.error_deg = math.degrees(error)

    def step(self):
        if self.outcome not in ("ready", "running"):
            return
        self.outcome = "running"
        self.command = self.controller.step(
            self.ranges, self.encoder, self.gyro, self.imu_yaw, scan_ready=self.scan_tick is not None,
            scan_age_s=self.scan_age, board_age_s=0.0, enabled=True,
        )
        for _ in range(CONTROL_STEPS):
            self._physics()
            if self.outcome == "collision":
                break
        self.trail.append(self.pose[:2].tolist())
        self.speed_history.append(self.velocity)
        self.generation += 1
        self._check_handoff()
        if self.outcome == "collision":
            return
        if np.abs(self.pose[:2]).max() > BOUNDS:
            self.outcome = "out_of_region"
            return
        self.handoff_ticks = self.handoff_ticks + 1 if all(self.checks.values()) else 0
        if self.handoff_ticks >= 3:
            self.outcome = "success"
        elif self.tick >= round(EPISODE_S / PHYSICS_DT):
            self.outcome = "timeout"

    def state(self):
        return {
            "scene": self.scene, "seed": self.seed, "variant": self.variant,
            "checkpoint": self.controller.actor.checkpoint.name,
            "scenes": SCENES, "outcome": self.outcome, "generation": self.generation,
            "pose": self.pose.tolist(), "start": self.start.tolist(), "exit_yaw": self.exit_yaw,
            "obstacles": self.obstacles, "trail": list(self.trail),
            "rays": self.rays[self.ranges > 0.0].tolist(), "returns": int(np.count_nonzero(self.ranges)),
            "scan_age": self.scan_age, "scan_number": self.scan_number,
            "time": self.tick * PHYSICS_DT, "episode_s": EPISODE_S,
            "speed": self.velocity, "steering": self.steering, "speed_history": list(self.speed_history),
            "error_deg": self.error_deg, "straight_m": self.straight_m, "reverse": self.reverse,
            "distance": self.distance, "gear_changes": self.gear_changes, "checks": self.checks,
            "handoff_ticks": self.handoff_ticks, "command": self.command._asdict(),
        }


def serve(sim, port, open_browser):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send_data(self, body, mime, status=200):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, data, status=200):
            self.send_data(json.dumps(data, allow_nan=False, ensure_ascii=False).encode(),
                           "application/json; charset=utf-8", status)

        def do_GET(self):
            if self.path == "/":
                self.send_data(PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/api/state":
                with lock:
                    state = sim.state()
                self.send_json(state)
            else:
                self.send_json({"error": "Không tìm thấy đường dẫn."}, 404)

        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", 0))
                if size < 0 or size > 4096:
                    raise ValueError("Yêu cầu quá lớn.")
                data = json.loads(self.rfile.read(size)) if size else {}
                if not isinstance(data, dict):
                    raise ValueError("Cần một JSON object.")
                with lock:
                    if self.path == "/api/step":
                        sim.step()
                    elif self.path == "/api/reset":
                        sim.reset(data["scene"], data["seed"], data["variant"])
                    else:
                        self.send_json({"error": "Không tìm thấy đường dẫn."}, 404)
                        return
                    state = sim.state()
                self.send_json(state)
            except (ValueError, KeyError, TypeError) as exc:
                self.send_json({"error": str(exc)}, 400)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"QCar Recovery 2D · {url}", flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def self_test(sim):
    np.testing.assert_allclose(
        cast_boxes(np.zeros(2), np.array([[1., 0.], [-1., 0.], [0., 1.]]),
                   np.array([[1., 0.]]), rotation(np.zeros(1)), np.array([[.1, .2]])),
        [.9, np.inf, np.inf],
    )
    assert sim.state()["outcome"] == "ready"
    sim.step()
    assert sim.command.status == "waiting_for_scan" and sim.scan_number == 0
    sim.step()
    assert sim.scan_number == 1 and np.count_nonzero(sim.ranges) > 0
    sim.step()
    assert sim.command.status == "active" and len(sim.ranges) == BINS
    sim.reset(sim.scene, sim.seed, sim.variant)
    assert sim.outcome == "ready" and sim.tick == 0 and sim.controller.previous == (0.0, 0.0)
    print("OK: 2D rays, rolling scan, Actor gate and episode reset.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--scene", choices=[*SCENES, "all"], default="B12")
    parser.add_argument("--seed", type=int, default=7103)
    parser.add_argument("--variant", type=int, default=0)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--headless", action="store_true", help="Run the policy without a browser.")
    parser.add_argument("--episodes", type=int, default=1, help="Variants per scene in headless mode.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.episodes < 1 or args.variant + args.episodes > 128:
        parser.error("Select between 1 and 128 total variants.")
    scene = "B12" if args.scene == "all" else args.scene
    sim = Simulator2D(RecoveryActor(args.checkpoint), scene, args.seed, args.variant)
    if args.self_test:
        self_test(sim)
    elif args.headless:
        cases = SCENES if args.scene == "all" else (scene,)
        for case in cases:
            for variant in range(args.variant, args.variant + args.episodes):
                sim.reset(case, args.seed, variant)
                while sim.outcome in ("ready", "running"):
                    sim.step()
                print(json.dumps({
                    "scene": case, "variant": variant, "outcome": sim.outcome, "time_s": sim.tick * PHYSICS_DT,
                    "reverse_m": round(sim.reverse, 3), "heading_error_deg": round(sim.error_deg, 1),
                    "straight_clear_m": round(sim.straight_m, 3),
                }, ensure_ascii=False, allow_nan=False), flush=True)
    else:
        serve(sim, args.port, not args.no_browser)

PAGE = r"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>QCar Lab · Recovery 2D</title>
<style>
:root {color-scheme:dark;--bg:#0d1316;--panel:#151e22;--line:#29363b;--ink:#eef6f4;--muted:#91a7aa;--accent:#5de7bb;--amber:#f5bf74;--red:#ff848d;--mono:ui-monospace,Consolas,monospace}
* {box-sizing:border-box}
body {margin:0;background:radial-gradient(ellipse at 9% 0%,#17312f 0,transparent 43%),var(--bg);color:var(--ink);font:14px system-ui,-apple-system,"Segoe UI",sans-serif}
button,select,input {font:inherit;color:inherit}
button,select,input[type=number] {border:1px solid var(--line);border-radius:9px;background:#182327;min-height:38px}
button,select {cursor:pointer}
button {padding:0 13px;font-weight:650}
button:hover,select:hover {background:#213237;border-color:#47615f}
button:focus-visible,select:focus-visible,input:focus-visible {outline:2px solid var(--accent);outline-offset:2px}
button:disabled {opacity:.44;cursor:default}
header,main {max-width:1540px;margin:auto;padding:0 30px}
header {display:flex;justify-content:space-between;align-items:center;gap:20px;min-height:83px}
.brand {display:flex;gap:13px;align-items:center;min-width:0}
.mark {height:42px;width:42px;border-radius:13px;flex:none;position:relative;background:#65e7bf;color:#122125;box-shadow:0 0 26px #56dec32d}
.mark::before {content:"";position:absolute;left:12px;top:9px;width:17px;height:22px;border:3px solid currentColor;border-radius:7px}
.mark::after {content:"";position:absolute;left:17px;top:13px;width:7px;height:7px;background:currentColor;clip-path:polygon(50% 0,100% 100%,0 100%)}
h1 {font-size:23px;line-height:1.13;letter-spacing:-.045em;margin:0 0 4px}
h2 {font-size:14px;margin:0;letter-spacing:-.015em}
.muted {color:var(--muted)}
.subtitle {font-size:12px}
.headright {display:flex;gap:9px;align-items:center;flex-wrap:wrap;justify-content:flex-end}
.chip {font:11px var(--mono);color:#cbdcdb;background:#162328;border:1px solid var(--line);border-radius:999px;padding:8px 11px;white-space:nowrap}
.workspace {display:grid;grid-template-columns:minmax(0,1fr) 324px;gap:18px;padding-bottom:26px}
.panel {min-width:0;border:1px solid var(--line);border-radius:15px;background:var(--panel);box-shadow:0 16px 35px #0002;overflow:hidden}
.map-panel {display:flex;flex-direction:column}
.toolbar {padding:14px 15px;display:flex;justify-content:space-between;gap:13px;flex-wrap:wrap}
.tools,.scene-controls {display:flex;gap:8px;align-items:end;flex-wrap:wrap}
label.field {display:grid;gap:5px;font-size:11px;color:#aabdbe;font-weight:650}
select {padding:0 27px 0 10px;max-width:100%;font-size:13px}
input[type=number] {width:91px;padding:0 9px;font:12px var(--mono)}
.primary {color:#11211e;background:var(--accent);border-color:transparent;min-width:92px}
.primary:hover {background:#88f6d3;border-color:transparent}
.quiet {color:#c3d2d3}
.scene-label {display:flex;gap:8px;align-items:center;letter-spacing:0}
.view {position:relative;flex:1;min-height:470px;isolation:isolate;background:#10191c;overflow:hidden;border-block:1px solid var(--line)}
#map {position:absolute;inset:0;width:100%;height:100%}
.map-upper {position:absolute;left:15px;top:15px;display:flex;flex-direction:column;align-items:flex-start;gap:8px;pointer-events:none}
.map-id {display:flex;align-items:center;gap:8px;background:#141f22e8;border:1px solid #35484c;border-radius:9px;padding:8px 10px;font-size:12px}
.map-id b {color:var(--accent);font:11px var(--mono)}
.corner-icon {max-width:240px;color:#b2c5c7;font:11px var(--mono);margin-left:4px}
.map-tools {position:absolute;right:13px;top:14px;display:flex;gap:6px;flex-wrap:wrap;justify-content:flex-end}
.layer {font-size:11px;min-height:31px;background:#172328e8;color:#a8babb;padding:0 9px}
.layer[aria-pressed="true"] {color:var(--accent);border-color:#41695e}
.legend {position:absolute;bottom:12px;left:15px;padding:7px 9px;display:flex;gap:13px;border:1px solid #35484c;border-radius:8px;align-items:center;background:#141f22e8;font-size:11px;color:#bdcdce}
.legend span {display:flex;align-items:center;gap:6px}
.swatch {display:inline-block;width:12px;height:3px;border-radius:3px}
.scale {position:absolute;bottom:14px;right:17px;color:#ccd9da;font:10px var(--mono);text-align:center}
.scale div {border:1px solid #b7cbca;border-top:0;height:6px;margin-bottom:4px}
.timeline {display:grid;grid-template-columns:auto 1fr auto;align-items:center;gap:13px;padding:11px 16px;color:#bdced0;font:11px var(--mono)}
.timeline progress {width:100%;height:5px;border:0;border-radius:5px;overflow:hidden;background:#26363a;color:var(--accent)}
.timeline progress::-webkit-progress-bar {background:#26363a}
.timeline progress::-webkit-progress-value {background:var(--accent)}
.timeline progress::-moz-progress-bar {background:var(--accent)}
.sidebar {display:grid;align-content:start;gap:14px;min-width:0}
.card {padding:15px}
.cardheader {display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:13px}
.badge {display:inline-flex;align-items:center;gap:6px;padding:5px 8px;border-radius:6px;font-size:11px;font-weight:700;white-space:nowrap;background:#273337;color:#bacbc9}
.badge::before {content:"";width:6px;height:6px;border-radius:50%;background:currentColor}
.badge.good {color:var(--accent);background:#193b32}
.badge.bad {color:var(--red);background:#462932}
.badge.warn {color:var(--amber);background:#3d3227}
.metrics {display:grid;grid-template-columns:1fr 1fr;gap:8px}
.metric {border:1px solid #28363b;border-radius:9px;background:#131a1e;padding:9px}
.metric span {display:block;color:var(--muted);font-size:11px;margin-bottom:5px}
.metric strong {font:600 18px var(--mono);letter-spacing:-.05em}
.metric small {font-size:10px;color:var(--muted);margin-left:3px}
.trace {padding:10px 0 0}
.trace-title,.kv {display:flex;justify-content:space-between;align-items:center;gap:9px;font-size:11px;color:var(--muted)}
.trace-title strong,.kv strong {font:11px var(--mono);color:#cde1dd}
#spark {display:block;width:100%;height:47px;margin-top:3px}
.kv {padding-top:9px}
.check-list {display:grid;gap:8px;margin:12px 0 0;padding:0;list-style:none}
.check-list li {font-size:12px;display:flex;justify-content:space-between;align-items:center;gap:6px;color:#d4dfdf}
.check-list li span {color:var(--muted);font-size:10px;white-space:nowrap}
.check-list li.ok span {color:var(--accent)}
.check-list li span::before {content:"";display:inline-block;background:#5a6d71;border-radius:50%;width:6px;height:6px;margin-right:5px}
.check-list li.ok span::before {background:var(--accent)}
.footnote {font-size:11px;color:#aabdbf;margin:0;padding:0 30px 18px;max-width:1540px;margin-inline:auto}
#error {color:var(--red);font-size:12px;margin:0;padding:0 16px 10px;display:none}
kbd {font:10px var(--mono);border:1px solid #394c50;border-radius:4px;padding:2px 4px;color:#b9cccb;margin-left:2px}
@media (min-width:1100px) {.view {min-height:535px}}
@media (max-width:970px) {header,main {padding-inline:16px}.workspace{grid-template-columns:minmax(0,1fr) 277px;gap:12px}.toolbar {padding:11px}.metrics {gap:5px}.metric {padding:7px}.legend{gap:7px}.view{min-height:565px}}
@media (max-width:760px) {.workspace{grid-template-columns:1fr}.view{min-height:420px}.sidebar{grid-template-columns:1fr 1fr;gap:10px}.footnote{padding-inline:16px}}
@media (max-width:520px) {header {min-height:74px;gap:6px}.headright .checkpoint{display:none}.workspace {gap:10px}.view{min-height:365px}.sidebar{grid-template-columns:1fr}.toolbar{gap:8px}.tools button{padding-inline:9px}.tools .primary{min-width:76px}.legend{bottom:9px;left:8px;padding:6px}.legend span{gap:4px}.map-tools{top:8px;right:8px}.map-upper{top:8px;left:8px}.map-id{max-width:160px}.map-id #sceneName{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.corner-icon{font-size:10px}}
</style>
</head>
<body>
<header>
  <div class="brand"><div class="mark" aria-hidden="true"></div><div><h1>QCar Lab</h1><div class="muted subtitle">Recovery · Mô phỏng Ackermann 2D</div></div></div>
  <div class="headright"><span id="file" class="chip checkpoint">—</span><span class="chip">CPU · 10 Hz</span></div>
</header>
<main class="workspace">
  <section class="panel map-panel" aria-label="Bản đồ mô phỏng">
    <div class="toolbar">
      <div class="scene-controls">
        <label class="field">Bố cục<select id="scene"></select></label>
        <label class="field">Seed<input id="seed" type="number" min="0" max="2147483647"></label>
        <button id="variant" class="quiet" title="Chuyển sang biến thể tiếp theo">Biến thể +</button>
      </div>
      <div class="tools">
        <button id="play" class="primary" type="button">▶ Chạy</button>
        <button id="step" class="quiet" type="button" title="Tiến một bước policy, 100 ms">Bước</button>
        <button id="reset" class="quiet" type="button">Đặt lại</button>
        <label class="field"><span>Tốc độ</span><select id="rate"><option value=".5">0,5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option></select></label>
      </div>
    </div>
    <div id="error" role="alert"></div>
    <div class="view">
      <canvas id="map" aria-label="Xe, vật cản, tia LiDAR và quỹ đạo nhìn từ trên xuống"></canvas>
      <div class="map-upper"><div class="map-id"><b id="sceneId">—</b><span id="sceneName">—</span></div><span class="corner-icon" id="variantText">—</span></div>
      <div class="map-tools"><button class="layer" id="rays" aria-pressed="true">LiDAR</button><button class="layer" id="trail" aria-pressed="true">Quỹ đạo</button></div>
      <div class="legend">
        <span><i class="swatch" style="background:#73918e"></i>Tường</span>
        <span><i class="swatch" style="background:#60eac1"></i>Xe</span>
        <span><i class="swatch" style="background:#54c3db"></i>Đường đã đi</span>
      </div>
      <div class="scale" aria-hidden="true"><div id="scale"></div>0,5 m</div>
    </div>
    <div class="timeline"><span id="time">00:00.0</span><progress id="elapsed" max="20" value="0" aria-label="Tiến độ episode"></progress><span>00:20.0</span></div>
  </section>
  <aside class="sidebar">
    <section class="panel card" aria-label="Trạng thái xe">
      <div class="cardheader"><h2>Trạng thái xe</h2><span id="status" class="badge" role="status">Sẵn sàng</span></div>
      <div class="metrics">
        <div class="metric"><span>Vận tốc</span><strong id="velocity">0.00</strong><small>m/s</small></div>
        <div class="metric"><span>Góc lái</span><strong id="steer">0.0°</strong></div>
        <div class="metric"><span>Đã lùi</span><strong id="reverse">0.00</strong><small>m</small></div>
        <div class="metric"><span>Đổi chiều</span><strong id="gear">0</strong><small>lần</small></div>
      </div>
      <div class="trace">
        <div class="trace-title"><span>Lịch sử vận tốc</span><strong id="motion">ĐỨNG YÊN</strong></div>
        <canvas id="spark" aria-label="Biểu đồ vận tốc có dấu"></canvas>
      </div>
      <div class="kv"><span>Setpoint policy</span><strong id="setpoint">—</strong></div>
    </section>
    <section class="panel card" aria-label="Điều kiện bàn giao">
      <div class="cardheader"><h2>Bàn giao cho planner</h2><span id="hold" class="chip">0/3 bước</span></div>
      <div class="metrics">
        <div class="metric"><span>Lệch hướng ra</span><strong id="headingError">—</strong></div>
        <div class="metric"><span>Đường tiến thẳng</span><strong id="straight">—</strong><small>m</small></div>
      </div>
      <ul class="check-list">
        <li id="ck-heading">Hướng ra trong ±15° <span>Chờ</span></li>
        <li id="ck-straight">Hình bao thông 0,90 m <span>Chờ</span></li>
        <li id="ck-reversed">Đã lùi đủ <span>Chờ</span></li>
        <li id="ck-settled">Giảm tốc và trả lái <span>Chờ</span></li>
        <li id="ck-scan">LiDAR còn mới <span>Chờ</span></li>
      </ul>
    </section>
    <section class="panel card" aria-label="Cảm biến LiDAR">
      <div class="cardheader"><h2>LiDAR quay</h2><span class="muted subtitle">180 bin</span></div>
      <div class="trace-title"><span>Bin có phản hồi</span><strong id="returnCount">0 / 180</strong></div>
      <div class="kv"><span>Tuổi scan</span><strong id="scanAge">—</strong></div>
    </section>
  </aside>
</main>
<p class="footnote">Điều khiển <kbd>Space</kbd> Chạy hoặc dừng <kbd>S</kbd> Bước <kbd>R</kbd> Đặt lại</p>
<script>
'use strict';
const $ = (id) => document.getElementById(id);
let state = null, playing = false, waiting = false, deadline = 0;
const outcome = {
  ready:['Sẵn sàng',''], running:['Đang mô phỏng','good'], success:['Bàn giao được','good'],
  collision:['Va chạm','bad'], timeout:['Hết giờ','warn'], out_of_region:['Ra ngoài vùng','bad']
};
const done = () => state && !['ready','running'].includes(state.outcome);
const visible = id => $(id).getAttribute('aria-pressed') === 'true';
const deg = a => a * 180 / Math.PI;
const fmt = (x, n=2) => Number(x).toFixed(n);
const finiteInt = x => Number.isInteger(x);

function setPlaying(value) {
  playing = value;
  $('play').textContent = playing ? 'Ⅱ Dừng' : '▶ Chạy';
  $('play').setAttribute('aria-pressed', String(playing));
  deadline = performance.now();
}
function controls() {
  $('play').disabled = !state || done();
  $('step').disabled = !state || playing || waiting || done();
  $('variant').disabled = waiting;
  $('reset').disabled = waiting;
  if (state) {
    const [label,tone] = state.outcome === 'running' && !playing ? ['Tạm dừng',''] : outcome[state.outcome];
    const status = $('status');
    if (status.textContent !== label) status.textContent = label;
    status.className = 'badge ' + tone;
  }
}
function error(message) {
  $('error').textContent = message;
  $('error').style.display = message ? 'block' : 'none';
}
async function request(path, data) {
  if (waiting) return;
  waiting = true;
  controls();
  try {
    const options = data === undefined ? undefined : {
      method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)
    };
    const response = await fetch('/api/' + path, options);
    const next = await response.json();
    if (!response.ok) throw new Error(next.error || 'Lỗi mô phỏng.');
    error('');
    state = next;
    if (path !== 'step') {
      $('scene').replaceChildren(...Object.entries(state.scenes).map(([id,name]) => new Option(id+' · '+name,id)));
      $('scene').value = state.scene;
      $('seed').value = state.seed;
    }
    if (done()) setPlaying(false);
    render();
  } catch (err) {
    setPlaying(false);
    error(err.message);
  } finally {
    waiting = false;
    controls();
  }
}
function reset(variant) {
  const scene = $('scene').value, seed = Number($('seed').value);
  if (!finiteInt(seed) || seed < 0 || seed > 2147483647) {
    error('Seed phải là số nguyên từ 0 đến 2147483647.');
    return;
  }
  setPlaying(false);
  request('reset',{scene,seed,variant});
}
function timeText(s) {
  return '00:' + fmt(s,1).padStart(4,'0');
}
function render() {
  const s = state;
  $('file').textContent = s.checkpoint;
  $('sceneId').textContent = s.scene;
  $('sceneName').textContent = s.scenes[s.scene];
  $('variantText').textContent = 'Biến thể ' + (s.variant+1);
  $('time').textContent = timeText(s.time);
  $('elapsed').value = s.time;
  $('velocity').textContent = fmt(s.speed);
  $('steer').textContent = fmt(deg(s.steering),1)+'°';
  $('reverse').textContent = fmt(s.reverse);
  $('gear').textContent = s.gear_changes;
  $('motion').textContent = s.speed > .04 ? 'TIẾN' : s.speed < -.04 ? 'LÙI' : 'ĐỨNG YÊN';
  $('setpoint').textContent = fmt(s.command.linear_velocity_mps)+' m/s  ·  '+fmt(deg(s.command.steering_angle_rad),1)+'°';
  $('headingError').textContent = fmt(s.error_deg,1)+'°';
  $('straight').textContent = fmt(s.straight_m);
  $('hold').textContent = s.handoff_ticks+'/3 bước';
  $('returnCount').textContent = s.returns+' / 180';
  $('scanAge').textContent = s.scan_number ? Math.round(s.scan_age*1000)+' ms' : 'Đang chờ';
  for (const [key,good] of Object.entries(s.checks)) {
    const row = $('ck-'+key);
    row.classList.toggle('ok',good);
    row.querySelector('span').textContent = good ? 'Đạt' : 'Chờ';
  }
  drawMap();
  drawSpeed();
}
function canvasContext(canvas) {
  const w=canvas.clientWidth,h=canvas.clientHeight,dpr=Math.min(devicePixelRatio||1,2);
  if (canvas.width !== Math.round(w*dpr) || canvas.height !== Math.round(h*dpr)) {
    canvas.width=Math.round(w*dpr); canvas.height=Math.round(h*dpr);
  }
  const ctx=canvas.getContext('2d');
  ctx.setTransform(dpr,0,0,dpr,0,0);
  return {ctx,w,h};
}
function drawMap() {
  if (!state) return;
  const s=state, {ctx,w,h}=canvasContext($('map'));
  if (!w || !h) return;
  const bounds=[[s.start[0],s.start[1]],[s.pose[0],s.pose[1]],...s.trail];
  for (const [x,y,a,b] of s.obstacles) {
    const r=Math.hypot(a,b)/2; bounds.push([x-r,y-r],[x+r,y+r]);
  }
  const xs=bounds.map(p=>p[0]), ys=bounds.map(p=>p[1]);
  const lx=Math.min(...xs),ux=Math.max(...xs),ly=Math.min(...ys),uy=Math.max(...ys);
  const scale=Math.min((w-62)/Math.max(1.6,ux-lx+.5),(h-68)/Math.max(1.6,uy-ly+.5));
  if (!(scale>0)) return;
  const cx=(lx+ux)/2,cy=(ly+uy)/2;
  const pixel=(x,y)=>[w/2+(x-cx)*scale,h/2-(y-cy)*scale];
  const line=(a,b)=>{ctx.moveTo(...pixel(...a));ctx.lineTo(...pixel(...b));};
  const angle=s.pose[2], [px,py]=pixel(...s.pose);
  ctx.clearRect(0,0,w,h);
  const backdrop=ctx.createRadialGradient(w*.52,h*.45,0,w*.52,h*.45,Math.max(w,h)*.7);
  backdrop.addColorStop(0,'#18272a');backdrop.addColorStop(1,'#10171b');
  ctx.fillStyle=backdrop;ctx.fillRect(0,0,w,h);
  const vx=w/(2*scale),vy=h/(2*scale);
  for(let gx=Math.floor((cx-vx)*4)/4;gx<cx+vx;gx+=.25) {
    ctx.strokeStyle=Number.isInteger(gx)?'#314647':'#223135';ctx.lineWidth=1;ctx.beginPath();line([gx,cy-vy],[gx,cy+vy]);ctx.stroke();
  }
  for(let gy=Math.floor((cy-vy)*4)/4;gy<cy+vy;gy+=.25) {
    ctx.strokeStyle=Number.isInteger(gy)?'#314647':'#223135';ctx.lineWidth=1;ctx.beginPath();line([cx-vx,gy],[cx+vx,gy]);ctx.stroke();
  }
  if(visible('rays') && s.rays.length) {
    ctx.lineWidth=1;ctx.strokeStyle='#71e3b823';ctx.beginPath();
    for(const [x,y,tx,ty] of s.rays) line([x,y],[tx,ty]);
    ctx.stroke();
  }
  for (const [x,y,a,b,yaw] of s.obstacles) {
    ctx.save();ctx.translate(...pixel(x,y));ctx.rotate(-yaw);
    ctx.fillStyle='#425b5d';ctx.strokeStyle='#78928f';ctx.lineWidth=1;
    ctx.fillRect(-a*scale/2,-b*scale/2,a*scale,b*scale);
    ctx.strokeRect(-a*scale/2,-b*scale/2,a*scale,b*scale);
    ctx.restore();
  }
  if (visible('rays')) {
    ctx.fillStyle='#79eac4a0';
    for (const [,,x,y] of s.rays) {const [tx,ty]=pixel(x,y);ctx.beginPath();ctx.arc(tx,ty,1.45,0,2*Math.PI);ctx.fill();}
  }
  if (visible('trail') && s.trail.length>1) {
    ctx.strokeStyle='#54c7d7';ctx.lineCap='round';ctx.lineJoin='round';ctx.lineWidth=2.4;
    ctx.shadowColor='#52c7dd65';ctx.shadowBlur=8;ctx.beginPath();
    s.trail.forEach((p,i)=>i?ctx.lineTo(...pixel(...p)):ctx.moveTo(...pixel(...p)));ctx.stroke();ctx.shadowBlur=0;
  }
  const [sx,sy]=pixel(...s.start);
  ctx.strokeStyle='#6c9497';ctx.lineWidth=1;ctx.beginPath();ctx.arc(sx,sy,4,0,2*Math.PI);ctx.stroke();
  if (s.straight_m>.03) {
    ctx.setLineDash([5,7]);ctx.strokeStyle=s.checks.straight?'#66edbf':'#b6b784';ctx.lineWidth=1.5;
    ctx.beginPath();
    line([s.pose[0]+.21*Math.cos(angle),s.pose[1]+.21*Math.sin(angle)],
         [s.pose[0]+(.21+s.straight_m)*Math.cos(angle),s.pose[1]+(.21+s.straight_m)*Math.sin(angle)]);
    ctx.stroke();ctx.setLineDash([]);
  }
  ctx.save();ctx.translate(px,py);ctx.rotate(-angle);
  if(s.outcome==='collision'||s.outcome==='success') {
    ctx.strokeStyle=s.outcome==='collision'?'#ff848d':'#5de7bb';ctx.globalAlpha=.70;ctx.lineWidth=2;
    ctx.beginPath();ctx.arc(0,0,.28*scale,0,2*Math.PI);ctx.stroke();ctx.globalAlpha=1;
  }
  for(const x of [-.1276,.1296]) for(const y of [-.092,.092]) {
    ctx.save();ctx.translate(x*scale,y*scale);
    if(x>0) ctx.rotate(-s.steering);
    ctx.fillStyle='#0a1011';ctx.strokeStyle='#d7eae4';ctx.lineWidth=.8;
    ctx.beginPath();ctx.roundRect(-.034*scale,-.018*scale,.068*scale,.036*scale,2);ctx.fill();ctx.stroke();ctx.restore();
  }
  const carGradient=ctx.createLinearGradient(-.2*scale,.1*scale,.2*scale,-.1*scale);
  carGradient.addColorStop(0,'#36a78d');carGradient.addColorStop(1,'#8df2cd');
  ctx.fillStyle=carGradient;ctx.strokeStyle='#b7ffe5';ctx.lineWidth=1.3;
  ctx.beginPath();ctx.roundRect(-.201*scale,-.104*scale,.410*scale,.208*scale,Math.max(2,.027*scale));ctx.fill();ctx.stroke();
  ctx.fillStyle='#15352e';ctx.beginPath();ctx.moveTo(.166*scale,0);ctx.lineTo(.078*scale,-.052*scale);ctx.lineTo(.078*scale,.052*scale);ctx.closePath();ctx.fill();
  ctx.fillStyle='#1b4039';ctx.beginPath();ctx.arc(-.012*scale,0,Math.max(2.5,.024*scale),0,2*Math.PI);ctx.fill();
  ctx.fillStyle='#c7fff2';ctx.beginPath();ctx.arc(-.012*scale,0,1.5,0,2*Math.PI);ctx.fill();
  ctx.restore();
  $('scale').style.width=(scale*.5)+'px';
}
function drawSpeed() {
  const {ctx,w,h} = canvasContext($('spark'));
  if(!w||!h) return;
  ctx.clearRect(0,0,w,h);
  ctx.strokeStyle='#365052';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(0,h/2);ctx.lineTo(w,h/2);ctx.stroke();
  const values=state.speed_history;
  ctx.strokeStyle='#5de7bb';ctx.lineWidth=1.7;ctx.beginPath();
  values.forEach((v,i)=>{const x=w*i/Math.max(1,values.length-1),y=h/2-v*(h*.83);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();
}
function loop(now) {
  if (playing && !waiting && now>=deadline && !done()) {
    deadline=now+100/Number($('rate').value);
    request('step',{});
  }
  requestAnimationFrame(loop);
}
$('play').onclick=()=>{if(state && !done()) {setPlaying(!playing); controls();}};
$('step').onclick=()=>request('step',{});
$('scene').onchange=()=>reset(0);
$('seed').onchange=()=>reset(state?.variant||0);
$('variant').onclick=()=>reset(((state?.variant||0)+1)%128);
$('reset').onclick=()=>reset(state?.variant||0);
for(const key of ['rays','trail']) $(key).onclick=()=>{$(key).setAttribute('aria-pressed',String(!visible(key)));drawMap();};
document.addEventListener('keydown',e=>{
  if(e.repeat||['INPUT','SELECT','BUTTON'].includes(e.target.tagName))return;
  if(e.code==='Space'){e.preventDefault();$('play').click();}
  if(e.key.toLowerCase()==='s')$('step').click();
  if(e.key.toLowerCase()==='r')$('reset').click();
});
new ResizeObserver(()=>{if(state){drawMap();drawSpeed();}}).observe($('map').parentElement);
controls();
request('state');
requestAnimationFrame(loop);
</script>
</body>
</html>"""


if __name__ == "__main__":
    main()
