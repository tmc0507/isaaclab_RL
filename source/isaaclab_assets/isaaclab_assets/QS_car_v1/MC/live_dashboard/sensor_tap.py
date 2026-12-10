#!/usr/bin/python3
"""Forward the native driver's stdout and publish its latest sensor frames."""
import itertools
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys

RUNTIME = Path("/run/qcar-rl-dashboard")


def publish(target, data):
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, allow_nan=False))
    temporary.replace(target)


def lidar_samples(lines):
    for line in lines:
        try:
            stamp, batch, heading, distance, quality = line.split(",")
            point = float(heading), float(distance), int(quality)
            if all(math.isfinite(value) for value in point):
                yield (int(stamp), int(batch)), point
        except ValueError:
            continue


def tap_lidar(lines, path):
    for (stamp, batch), group in itertools.groupby(lidar_samples(lines), lambda sample: sample[0]):
        publish(path, {"host_ns": stamp, "scan_id": batch, "points": [point for _, point in group]})


def tap_board(lines, path):
    fields = ("vx_ref", "wz_ref", "vx", "gz", "motor_duty", "servo_cmd_rad", "gyro_bias")
    previous, yaw = None, 0.0
    for line in lines:
        try:
            stamp, *values = line.split(",")
            stamp, values = int(stamp), tuple(map(float, values))
        except ValueError:
            continue
        if len(values) != len(fields) or not all(map(math.isfinite, values)):
            continue
        frame = dict(zip(fields, values))
        if previous:
            dt = (stamp - previous["host_ns"]) * 1e-9
            if 0 < dt <= .10:
                yaw += .5 * (previous["gz"] + frame["gz"]) * dt
            else:
                yaw = 0.0
                frame["generation"] = stamp
        frame.update(host_ns=stamp, yaw=yaw, generation=frame.get("generation", previous["generation"] if previous else stamp))
        publish(path, frame)
        previous = frame


def main():
    driver = Path(os.environ["QCAR_NATIVE_DRIVER"])
    mode = sys.argv[1]
    if mode not in ("teleop", "lidar"):
        raise SystemExit("Expected teleop or lidar")
    env = os.environ.copy()
    if mode == "teleop":
        env["QCAR_SENSOR_LOG"] = str(RUNTIME / "raw_board.csv")
    child = subprocess.Popen([str(driver), *sys.argv[1:]], stdout=subprocess.PIPE,
                             universal_newlines=True, env=env, bufsize=1)

    def terminate(*_):
        if child.poll() is None:
            child.terminate()

    def forward():
        for line in child.stdout:
            if mode == "teleop":
                sys.stdout.write(line)
                sys.stdout.flush()
            yield line

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    try:
        if mode == "teleop":
            tap_board(forward(), RUNTIME / "board.json")
        else:
            tap_lidar(forward(), RUNTIME / "lidar.json")
    finally:
        terminate()
        try:
            child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
    return child.returncode


if __name__ == "__main__":
    sys.exit(main())
