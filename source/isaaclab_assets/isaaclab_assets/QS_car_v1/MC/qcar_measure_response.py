#!/usr/bin/env python3
"""Measure straight-line speed response using the QCar gateway's encoder telemetry."""

import argparse
import csv
import datetime
import getpass
import math
import signal
import statistics
import sys
import time

from qcar_send_command import Gateway, SEND_INTERVAL_S, command_for


STOP_THRESHOLD_MPS = 0.02
DISPLAY_INTERVAL_S = 0.5


def sample_phase(gateway, writer, log, phase, vx_command, duration):
    start = time.monotonic()
    display_due = 0.0
    samples = []
    while time.monotonic() - start < duration:
        sent = time.monotonic()
        gateway.command(vx_command, 0.0)
        # shortcut: time is measured on receipt, use firmware timestamps if the gateway exposes them.
        elapsed = time.monotonic() - start
        vx_measured = gateway.telemetry.get("vx")
        if type(vx_measured) not in (float, int) or not math.isfinite(vx_measured):
            raise RuntimeError("Missing or invalid encoder velocity.")
        error = vx_measured - vx_command
        samples.append((elapsed, vx_measured))
        writer.writerow((phase, "{:.4f}".format(elapsed), vx_command, vx_measured, error))
        log.flush()
        if elapsed >= display_due:
            print("{:>8} {:5.1f}/{:5.1f} s | set {:+.3f} | encoder {:+.3f} | error {:+.3f} m/s".format(
                phase, elapsed, duration, vx_command, vx_measured, error), flush=True)
            display_due += DISPLAY_INTERVAL_S
        time.sleep(max(0.0, min(start + duration, sent + SEND_INTERVAL_S) - time.monotonic()))
    return samples


def summarize(vx_command, duration, drive, stop):
    tail = [vx for elapsed, vx in drive if elapsed >= duration - 1.0]
    mean_velocity = statistics.mean(tail)
    bias = mean_velocity - vx_command
    mae = statistics.mean(abs(vx - vx_command) for vx in tail)
    print("Last second: encoder mean {:+.4f} m/s, bias {:+.4f} m/s ({:+.1f}%), MAE {:.4f} m/s".format(
        mean_velocity, bias, 100.0 * bias / abs(vx_command), mae))
    direction = math.copysign(1.0, vx_command)
    rise = next((elapsed for elapsed, vx in drive if direction * vx >= 0.9 * abs(vx_command)), None)
    settled = next((elapsed for elapsed, vx in stop if abs(vx) <= STOP_THRESHOLD_MPS), None)
    print("First 90% of target: {}".format("not reached" if rise is None else "{:.3f} s".format(rise)))
    print("First |encoder speed| <= {:.2f} m/s after zero command: {}".format(
        STOP_THRESHOLD_MPS, "not reached" if settled is None else "{:.3f} s".format(settled)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--velocity", type=float, default=0.10, help="Signed speed in m/s.")
    parser.add_argument("--seconds", type=float, default=15.0, help="Seconds of driving (default: 15).")
    parser.add_argument("--output", help="New CSV file path.")
    parser.add_argument("--enable-drive", action="store_true", help="Send commands to the real robot.")
    args = parser.parse_args()
    try:
        vx, _ = command_for(args.velocity, 0.0, args.seconds)
    except ValueError as exc:
        parser.error(str(exc))
    if vx == 0.0 or args.seconds < 1.0:
        parser.error("Use a nonzero speed and at least 1 second of driving.")
    output = args.output or datetime.datetime.now().strftime("encoder_response_%Y%m%d_%H%M%S.csv")
    print("{}: 0.5 s at zero, {:.2f} s at {:+.3f} m/s straight, 1 s at zero.".format(
        "LIVE" if args.enable_drive else "PREVIEW", args.seconds, vx), flush=True)
    if not args.enable_drive:
        return 0
    if not sys.stdin.isatty():
        parser.error("Use an interactive terminal for the gateway PIN (ssh -t).")

    def interrupted(_signum, _frame):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    gateway = Gateway()
    result = 0
    try:
        gateway.pair(getpass.getpass("QCar pairing PIN: "))
        with open(output, "x", newline="") as log:
            writer = csv.writer(log)
            writer.writerow(("phase", "phase_time_s", "vx_command_mps", "vx_encoder_mps", "error_mps"))
            print("CSV: {}".format(output), flush=True)
            gateway.arm()
            baseline = sample_phase(gateway, writer, log, "baseline", 0.0, 0.5)
            if abs(baseline[-1][1]) > STOP_THRESHOLD_MPS:
                raise RuntimeError("Encoder speed is above the standstill threshold before driving.")
            drive = sample_phase(gateway, writer, log, "drive", vx, args.seconds)
            stop = sample_phase(gateway, writer, log, "stop", 0.0, 1.0)
    except (RuntimeError, OSError, EOFError, KeyboardInterrupt) as exc:
        print("Measurement interrupted. {}".format(exc), file=sys.stderr)
        return 1
    finally:
        try:
            gateway.stop()
        except (RuntimeError, OSError) as exc:
            print("Stop request failed. Gateway lease will expire. {}".format(exc), file=sys.stderr)
            result = 1
    summarize(vx, args.seconds, drive, stop)
    return result


if __name__ == "__main__":
    sys.exit(main())
