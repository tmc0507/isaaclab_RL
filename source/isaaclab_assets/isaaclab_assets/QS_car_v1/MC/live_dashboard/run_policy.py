#!/usr/bin/env python3
"""Run the live Recovery Actor in a Jetson terminal without an HTTP server."""

import argparse
import getpass
import math
from pathlib import Path
import signal
import sys
import time

from dashboard import (
    BROWSER_LEASE_S, CONTROL_DT, DRIVE_DURATION_S, DRIVE_SPEED_MPS, HERE, MIN_DRIVE_BINS,
    Dashboard, RecoveryActor,
)

MAX_TERMINAL_DURATION_S = 100.0


def wait_for_sensors(policy):
    print("Đang chờ luồng cảm biến từ sensors.sh (tối đa 20 giây)...", flush=True)
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        policy.tick()
        if policy.observation and (not policy.allow_drive or policy.bins >= MIN_DRIVE_BINS):
            return
        time.sleep(CONTROL_DT)
    raise RuntimeError("Chưa có frame cảm biến hợp lệ. Kiểm tra terminal sensors.sh và đợi IMU hiệu chuẩn.")


def run(policy, seconds):
    wait_for_sensors(policy)
    mode = "drive" if policy.allow_drive else "shadow"
    pin = getpass.getpass("QCar pairing PIN: ") if policy.allow_drive else None
    policy.tick()
    policy.start(mode, pin=pin, seconds=seconds)
    if policy.trial_log:
        print("Log lượt chạy: {}".format(policy.trial_log.path), flush=True)
    end = policy.deadline
    started = end - seconds
    report_due = started
    while time.monotonic() < end:
        now = time.monotonic()
        # Let an already expired control lease stop the trial after a stalled loop.
        if now < policy.lease:
            policy.lease = now + BROWSER_LEASE_S
        policy.tick()
        if policy.mode == "monitor":
            if policy.reason == "trial_finished":
                break
            raise RuntimeError(policy.reason)
        if now >= report_due:
            if policy.action is None:
                print("{:5.1f} s | đang chờ mẫu cảm biến mới".format(now - started), flush=True)
            else:
                cmd = policy.action
                sent = " | đã gửi {:+.3f} m/s".format(policy.sent["vx"]) if policy.sent else ""
                print("{:5.1f} s | LiDAR {:3d}/180 | encoder {:+.3f} m/s | gyro {:+.3f} rad/s | "
                      "Actor {:+.3f} m/s, {:+.1f}°{}".format(
                          now - started, policy.bins, policy.board["vx"], policy.board["gz"],
                          cmd["linear_velocity_mps"], math.degrees(cmd["steering_angle_rad"]), sent), flush=True)
            report_due = now + .5
        time.sleep(max(0.0, min(end, now + CONTROL_DT) - time.monotonic()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=HERE / "model_499.npz")
    parser.add_argument("--seconds", type=float, default=DRIVE_DURATION_S,
                        help="Trial duration in seconds (default: {:.0f}, maximum: {:.0f}).".format(
                            DRIVE_DURATION_S, MAX_TERMINAL_DURATION_S))
    parser.add_argument("--enable-drive", action="store_true", help="Arm QCar and send live commands.")
    args = parser.parse_args()
    if not 0.0 < args.seconds <= MAX_TERMINAL_DURATION_S:
        parser.error("Choose a duration greater than zero and at most {:.0f} seconds.".format(MAX_TERMINAL_DURATION_S))
    if args.enable_drive and not sys.stdin.isatty():
        parser.error("Driving requires an interactive terminal (ssh -t).")

    signal.signal(signal.SIGHUP, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    policy = None
    result = 0
    stop_reason = "trial_finished"
    try:
        print("Chạy trên xe, giới hạn ±{:.2f} m/s.".format(DRIVE_SPEED_MPS) if args.enable_drive
              else "Chạy thử Actor. Chỉ in dự đoán.", flush=True)
        policy = Dashboard(RecoveryActor(args.checkpoint), Path("/run/qcar-rl-dashboard"), args.enable_drive,
                           log_dir=HERE / "trial_logs", source="terminal")
        run(policy, args.seconds)
    except KeyboardInterrupt:
        print("\nĐã yêu cầu dừng.", flush=True)
        result = 130
        stop_reason = "keyboard_interrupt"
    except (OSError, RuntimeError, ValueError, EOFError, KeyError, TypeError) as exc:
        print("Dừng: {}".format(exc), file=sys.stderr)
        result = 1
        stop_reason = "terminal_error: {}".format(exc)
    finally:
        if policy is not None:
            if policy.trial_log is not None or policy.gateway is not None:
                policy.stop(stop_reason)
            if policy.reason == "gateway_stop_failed_lease_expiring":
                print("Mất kết nối khi gửi lệnh dừng. Gateway sẽ thu hồi quyền theo watchdog.", file=sys.stderr)
                result = 1
            if policy.last_log:
                policy.last_log.worker.join()
                if policy.last_log.error:
                    print("Log chưa đầy đủ: {}".format(policy.last_log.error), file=sys.stderr)
                    result = 1
                print("Log: {}".format(policy.last_log.path), flush=True)
    return result


if __name__ == "__main__":
    sys.exit(main())
