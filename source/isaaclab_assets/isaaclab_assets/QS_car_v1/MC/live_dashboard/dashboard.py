#!/usr/bin/env python3
"""Live QCar Recovery dashboard. Serve on loopback and forward over SSH."""
import argparse
import base64
import gzip
import hashlib
import json
import math
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import secrets
import signal
import socket
from socketserver import ThreadingMixIn
import struct
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
from deploy_model import (  # noqa: E402
    CONTROL_DT, MAX_BOARD_AGE_S, MAX_SCAN_AGE_S, MAX_SPEED_MPS, RAW_FRONT_ZERO_RAD,
    RecoveryActor, RecoveryController, bin_sdk_returns,
)
from qcar_keyboard_control import Gateway, gateway_wz, WHEELBASE_M  # noqa: E402
from trial_log import TrialLog, monotonic_ns  # noqa: E402

BROWSER_LEASE_S = .65
DRIVE_DURATION_S = 20.0
DRIVE_SPEED_MPS = .10
MIN_DRIVE_BINS = 45
LIVE_POINT = struct.Struct("<hhH")


def read_json(path):
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def read_raw_board(path):
    # shortcut: firmware's buffered CSV may lag, use this stream for display only.
    try:
        with path.open("rb") as file:
            file.seek(max(0, path.stat().st_size - 4096))
            rows = file.read(4096).split(b"\n")
        host_ns, counts, gz, velocity = rows[-2].split(b",")
        gz, velocity = float(gz), float(velocity)
        if not math.isfinite(gz) or not math.isfinite(velocity):
            return {}
        return dict(host_ns=int(host_ns), encoder_counts=int(counts),
                    gz_rad_s=gz, encoder_velocity_counts_s=velocity)
    except (OSError, ValueError, IndexError):
        return {}


def age(sample):
    stamp = sample.get("host_ns")
    if stamp is None:
        return None
    return time.monotonic() - stamp * 1e-9


def fresh(sample_age, limit):
    return sample_age is not None and 0.0 <= sample_age <= limit


class Dashboard:
    def __init__(self, actor, runtime, allow_drive, log_dir=None, source="web"):
        self.controller = RecoveryController(actor)
        self.runtime = runtime
        self.allow_drive = allow_drive
        self.log_dir = log_dir
        self.log_source = source
        self.trial_log = None
        self.last_log = None
        self.csrf = secrets.token_urlsafe(24)
        self.lock = threading.Lock()
        self.gateway = None
        self.mode, self.reason, self.session = "monitor", "waiting_sensors", None
        self.board, self.raw_board, self.lidar = {}, {}, {}
        self.scan, self.observation, self.action, self.sent = [], [], None, None
        self.bins, self.yaw, self.origin = 0, 0.0, None
        self.lease = self.deadline = 0.0

    def stop(self, reason):
        gateway, self.gateway = self.gateway, None
        log, self.trial_log = self.trial_log, None
        stop_requested_ns = monotonic_ns()
        self.controller.reset()
        self.mode, self.reason, self.session = "monitor", reason, None
        self.origin, self.action, self.sent = None, None, None
        try:
            if gateway:
                gateway.stop()
        except (OSError, RuntimeError):
            self.reason = "gateway_stop_failed_lease_expiring"
        finally:
            if log:
                log.finish(self.reason, stop_requested_ns, board=self.board, lidar_host_ns=self.lidar.get("host_ns"),
                           valid_bins=self.bins, board_age_s=age(self.board), scan_age_s=age(self.lidar))

    def start(self, mode, pin=None, seconds=DRIVE_DURATION_S):
        if self.mode != "monitor":
            raise ValueError("Dừng phiên đang chạy trước khi bắt đầu phiên khác.")
        if not math.isfinite(seconds) or seconds <= 0.0:
            raise ValueError("Thời lượng phiên phải lớn hơn 0 giây.")
        gateway = None
        if mode == "drive":
            if not self.allow_drive:
                raise ValueError("Máy chủ đang ở chế độ quan sát.")
            if (not fresh(age(self.board), MAX_BOARD_AGE_S)
                    or not fresh(age(self.lidar), MAX_SCAN_AGE_S)
                    or self.bins < MIN_DRIVE_BINS
                    or abs(self.board["vx"]) > .02):
                raise ValueError("Cần xe đứng yên và cảm biến mới trước khi chạy.")
            if not isinstance(pin, str) or not 6 <= len(pin) <= 64:
                raise ValueError("Nhập PIN điều khiển của QCar.")
            gateway = Gateway()
            gateway.pair(pin)
        log = None
        if self.log_dir is not None:
            checkpoint = self.controller.actor.checkpoint
            log = TrialLog(self.log_dir, self.runtime, dict(
                schema_version=1, source=self.log_source, mode=mode, requested_seconds=seconds,
                checkpoint=str(checkpoint.resolve()), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                policy_dt_s=CONTROL_DT, speed_cap_mps=DRIVE_SPEED_MPS, gateway_wheelbase_m=WHEELBASE_M,
                max_board_age_s=MAX_BOARD_AGE_S, max_scan_age_s=MAX_SCAN_AGE_S, min_drive_bins=MIN_DRIVE_BINS,
            ))
            self.last_log = log
        try:
            if gateway:
                gateway.arm()
        except BaseException:
            try:
                if gateway:
                    gateway.stop()
            finally:
                if log:
                    log.finish("arm_failed", monotonic_ns())
            raise
        self.gateway, self.trial_log = gateway, log
        self.controller.reset()
        self.origin = None
        now = time.monotonic()
        self.mode, self.reason = mode, "waiting_sensors"
        self.session = secrets.token_urlsafe(24)
        self.lease, self.deadline = now + BROWSER_LEASE_S, now + seconds
        return self.session

    def log_step(self, board_age, scan_age, gateway=None):
        if self.trial_log:
            self.trial_log.event(
                "step", mode=self.mode, board=self.board, lidar=self.lidar,
                lidar_processed_m=self.scan, input_189=self.observation, board_age_s=board_age,
                scan_age_s=scan_age, valid_bins=self.bins, relative_yaw_rad=self.yaw,
                actor_raw=self.controller.raw_action, actor_command=self.action,
                previous_action_next=self.controller.previous, gateway=gateway,
            )

    def tick(self):
        if self.trial_log and self.trial_log.error:
            raise RuntimeError("Không ghi được log cảm biến. {}".format(self.trial_log.error))
        self.board = read_json(self.runtime / "board.json")
        self.raw_board = read_raw_board(self.runtime / "raw_board.csv")
        lidar = read_json(self.runtime / "lidar.json")
        if lidar.get("host_ns") != self.lidar.get("host_ns"):
            points = lidar.get("points", [])
            self.scan = bin_sdk_returns(*zip(*points)).tolist() if points else []
            self.bins = sum(distance > 0 for distance in self.scan)
        self.lidar = lidar

        now = time.monotonic()
        if self.mode != "monitor" and now >= self.lease:
            self.stop("browser_disconnected")
        elif self.mode == "drive" and now >= self.deadline:
            self.stop("trial_finished")
        board_age, scan_age = age(self.board), age(self.lidar)
        scan_ready = bool(self.bins) and fresh(scan_age, MAX_SCAN_AGE_S)
        board_ready = fresh(board_age, MAX_BOARD_AGE_S)
        if self.mode == "drive" and (not board_ready or not scan_ready or self.bins < MIN_DRIVE_BINS):
            self.stop("stale_or_incomplete_sensors")
        if not board_ready or not scan_ready:
            self.observation, self.action = [], None
            self.log_step(board_age, scan_age)
            return

        generation, yaw = self.board["generation"], self.board["yaw"]
        if self.origin is not None and generation != self.origin[0]:
            self.stop("board_restarted")
        if self.origin is None:
            self.origin = generation, yaw
        self.yaw = yaw - self.origin[1]
        args = self.scan, self.board["vx"], self.board["gz"], self.yaw
        self.observation = self.controller.observation(*args, scan_ready, scan_age).tolist()
        if self.mode == "monitor":
            if self.reason == "waiting_sensors":
                self.reason = "ready"
            return
        command = self.controller.step(
            *args, scan_ready=scan_ready, scan_age_s=scan_age, board_age_s=board_age, enabled=True,
        )
        self.action = dict(command._asdict())
        self.reason = command.status
        if self.mode != "drive":
            self.log_step(board_age, scan_age)
            return
        if command.status != "active":
            self.stop(command.status)
            return

        # Recheck freshness immediately before handing off to the gateway.
        if (time.monotonic() >= min(self.lease, self.deadline)
                or not fresh(age(self.board), MAX_BOARD_AGE_S)
                or not fresh(age(self.lidar), MAX_SCAN_AGE_S)):
            self.stop("command_expired")
            return
        vx = max(-DRIVE_SPEED_MPS, min(DRIVE_SPEED_MPS, command.linear_velocity_mps))
        wz = gateway_wz(vx, command.steering_angle_rad)
        gateway_log = dict(vx=vx, wz=wz, steering_rad=command.steering_angle_rad, sent_ns=monotonic_ns())
        try:
            self.gateway.command(vx, wz)
        except (OSError, RuntimeError) as exc:
            self.log_step(board_age, scan_age, dict(gateway_log, accepted=False, error=str(exc)))
            raise
        self.controller.previous = vx / MAX_SPEED_MPS, command.action[1]
        self.sent = dict(vx=vx, wz=wz, steering_rad=command.steering_angle_rad)
        if self.trial_log:
            self.log_step(board_age, scan_age, dict(gateway_log, accepted=True, ack_ns=monotonic_ns(),
                                                    sequence=self.gateway.sequence, telemetry=self.gateway.telemetry))

    def snapshot(self):
        return dict(
            mode=self.mode, reason=self.reason, allow_drive=self.allow_drive, csrf=self.csrf,
            board=self.board, raw_board=self.raw_board, lidar=self.lidar, scan_m=self.scan,
            valid_bins=self.bins, board_age=age(self.board), scan_age=age(self.lidar),
            raw_board_age=age(self.raw_board), relative_yaw=self.yaw,
            observation=self.observation, action=self.action, sent=self.sent,
            seconds_left=max(0.0, self.deadline - time.monotonic()) if self.mode == "drive" else None,
            front_zero=RAW_FRONT_ZERO_RAD,
        )


def live_json(state, lite=False):
    """Quantize browser telemetry only. Full sensor values remain in /api/state."""
    lidar = state["lidar"]
    packed = b"" if lite else b"".join(LIVE_POINT.pack(
        round(1000 * angle), round(1000 * distance), quality,
    ) for angle, distance, quality in lidar.get("points", [])
        if abs(angle) <= 32 and abs(distance) <= 32 and 0 <= quality <= 65535)
    frame = dict(state, lidar={
        "host_ns": lidar.get("host_ns"), "scan_id": lidar.get("scan_id"),
        "point_count": len(lidar.get("points", [])),
        "points_milli": base64.b64encode(packed).decode("ascii"),
    })
    scan = state["scan_m"]
    packed_scan = struct.pack("<{}H".format(len(scan)), *(round(1000 * distance) for distance in scan))
    frame["scan_mm"] = base64.b64encode(packed_scan).decode("ascii")
    frame["vehicle_observation"] = [round(value, 5) for value in state["observation"][180:]]
    del frame["scan_m"], frame["observation"]
    return json.dumps(frame, allow_nan=False, separators=(",", ":")).encode()


class LocalServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True

    def __init__(self, *args, **kwargs):
        self.stop_streams = threading.Event()
        super().__init__(*args, **kwargs)


def handler_for(dashboard, html):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def origin(self):
            host = self.headers.get("Host")
            if host not in ("127.0.0.1:{}".format(self.server.server_port),
                            "localhost:{}".format(self.server.server_port)):
                return None
            return "http://" + host

        def reply(self, status, payload, content_type="application/json", compress=False):
            if content_type == "application/json":
                payload = json.dumps(payload, allow_nan=False).encode()
            gzip_supported = any(encoding.strip() == "gzip" for encoding in self.headers.get("Accept-Encoding", "").split(","))
            if compress and gzip_supported:
                payload = gzip.compress(payload, compresslevel=3)
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            if compress:
                self.send_header("Vary", "Accept-Encoding")
            if compress and gzip_supported:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                             "style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(payload)

        def stream(self):
            self.close_connection = True
            self.connection.settimeout(1.0)
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                stopped = self.server.stop_streams
                while not stopped.is_set():
                    started = time.monotonic()
                    with dashboard.lock:
                        state = dashboard.snapshot()
                    self.wfile.write(b"data: " + live_json(state) + b"\n\n")
                    stopped.wait(max(0.0, started + CONTROL_DT - time.monotonic()))
            except OSError:
                # A stalled viewer reconnects and receives the latest snapshot.
                return

        def do_GET(self):
            if not self.origin():
                return self.reply(403, {"error": "Dùng địa chỉ localhost."})
            if self.path == "/":
                return self.reply(200, html, "text/html; charset=utf-8", compress=True)
            if self.path == "/api/events":
                return self.stream()
            if self.path == "/api/latest":
                if self.request_version == "HTTP/1.1" and self.headers.get("Connection", "").lower() != "close":
                    self.protocol_version = "HTTP/1.1"
                    self.close_connection = False
                    self.connection.settimeout(6.0)
                with dashboard.lock:
                    payload = dashboard.snapshot()
                return self.reply(200, live_json(payload, lite=True), "application/json; charset=utf-8", compress=True)
            if self.path == "/api/state":
                with dashboard.lock:
                    payload = dashboard.snapshot()
                return self.reply(200, payload)
            return self.reply(404, {"error": "Không tìm thấy."})

        def do_POST(self):
            if (not self.origin() or self.headers.get("Origin") != self.origin()
                    or not secrets.compare_digest(self.headers.get("X-QCar-CSRF", "").encode(), dashboard.csrf.encode())):
                return self.reply(403, {"error": "Yêu cầu điều khiển không hợp lệ."})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024:
                    raise ValueError("Yêu cầu không hợp lệ.")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("Yêu cầu không hợp lệ.")
                with dashboard.lock:
                    if self.path == "/api/shadow":
                        result = {"session": dashboard.start("shadow")}
                    elif self.path == "/api/drive":
                        result = {"session": dashboard.start("drive", pin=data.get("pin"))}
                    elif self.path == "/api/heartbeat":
                        if dashboard.session is None or data.get("session") != dashboard.session:
                            raise ValueError("Phiên đã kết thúc.")
                        now = time.monotonic()
                        if now >= dashboard.lease:
                            dashboard.stop("browser_disconnected")
                            raise ValueError("Phiên đã hết thời hạn.")
                        dashboard.lease = now + BROWSER_LEASE_S
                        result = {"ok": True}
                    elif self.path == "/api/stop":
                        dashboard.stop("stopped")
                        result = {"ok": True}
                    else:
                        return self.reply(404, {"error": "Không tìm thấy."})
                return self.reply(200, result)
            except (OSError, RuntimeError, ValueError) as exc:
                return self.reply(409, {"error": str(exc)})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=HERE / "model_499.npz")
    parser.add_argument("--runtime", type=Path, default=Path("/run/qcar-rl-dashboard"))
    parser.add_argument("--port", type=int, default=8077)
    parser.add_argument("--enable-drive", action="store_true")
    args = parser.parse_args()
    if args.enable_drive and args.runtime != Path("/run/qcar-rl-dashboard"):
        parser.error("Driving requires the native sensor runtime under /run.")
    dashboard = Dashboard(RecoveryActor(args.checkpoint), args.runtime, args.enable_drive,
                          log_dir=HERE / "trial_logs")
    handler = handler_for(dashboard, (HERE / "index.html").read_bytes())
    done = threading.Event()

    def interrupt(*_):
        done.set()

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    with LocalServer(("127.0.0.1", args.port), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        print("QCar Recovery: http://127.0.0.1:{}".format(server.server_port), flush=True)
        try:
            while not done.is_set():
                started = time.monotonic()
                with dashboard.lock:
                    try:
                        dashboard.tick()
                    except (ValueError, OSError, RuntimeError, KeyError, TypeError):
                        dashboard.stop("sensor_or_gateway_error")
                done.wait(max(0.0, started + CONTROL_DT - time.monotonic()))
        finally:
            with dashboard.lock:
                dashboard.stop("server_closed")
            server.stop_streams.set()
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    main()
