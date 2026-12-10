"""Record inference steps and the live sensor taps on the Jetson monotonic clock."""

import datetime
import json
from pathlib import Path
import tempfile
import threading
import time


RAW_HEADER = b"host_ns,encoder_counts,gz_rad_s,encoder_velocity_counts_s\n"
POSTROLL_S = .5


def monotonic_ns():
    # Jetson's system Python is 3.6.
    return int(time.monotonic() * 1e9)


class TrialLog:
    def __init__(self, root, runtime, metadata):
        root.mkdir(parents=True, exist_ok=True)
        utc = datetime.datetime.now(datetime.timezone.utc)
        self.path = Path(tempfile.mkdtemp(dir=str(root), prefix=utc.strftime("%Y%m%dT%H%M%SZ_")))
        self.runtime = runtime
        self.start_ns = monotonic_ns()
        try:
            raw_stat = (runtime / "raw_board.csv").stat()
            self.raw_file = raw_stat.st_ino, max(0, raw_stat.st_size - 16384)
        except OSError:
            self.raw_file = None
        self.end_ns = None
        self.error = None
        self.finished = threading.Event()
        self.steps = (self.path / "steps.jsonl").open("x", buffering=1)
        try:
            with (self.path / "sensors.jsonl").open("x"):
                pass
            self.event("open", start_utc=utc.isoformat(), start_ns=self.start_ns, **metadata)
            self.worker = threading.Thread(target=self.capture, name="qcar-trial-sensors")
            self.worker.start()
        except BaseException:
            self.steps.close()
            raise

    def event(self, kind, **fields):
        self.steps.write(json.dumps(dict(kind=kind, host_ns=monotonic_ns(), **fields),
                                    separators=(",", ":"), allow_nan=False) + "\n")

    def finish(self, reason, stop_requested_ns, **fields):
        if self.finished.is_set():
            return
        self.end_ns = monotonic_ns()
        try:
            self.event("stop", reason=reason, stop_requested_ns=stop_requested_ns, **fields)
        except (OSError, ValueError) as exc:
            self.error = str(exc)
        finally:
            self.finished.set()
            try:
                self.steps.close()
            except OSError as exc:
                self.error = str(exc)

    def capture(self):
        last = {}
        counts = {"board": 0, "lidar": 0}
        read_errors = dict.fromkeys(counts, 0)
        raw_count, raw_tail_flushed = 0, False
        try:
            with (self.path / "sensors.jsonl").open("a", buffering=1) as output:
                while not self.finished.is_set() or monotonic_ns() < self.end_ns + POSTROLL_S * 1e9:
                    started = time.monotonic()
                    for name in counts:
                        try:
                            frame = json.loads((self.runtime / (name + ".json")).read_text())
                            stamp = frame["host_ns"]
                        except (OSError, ValueError, KeyError, TypeError):
                            read_errors[name] += 1
                            continue
                        if stamp >= self.start_ns and stamp != last.get(name):
                            output.write(json.dumps(dict(sensor=name, seen_ns=monotonic_ns(), frame=frame),
                                                    separators=(",", ":"), allow_nan=False) + "\n")
                            last[name] = stamp
                            counts[name] += 1
                    time.sleep(max(0, started + .008 - time.monotonic()))
            raw_count, raw_tail_flushed = self.copy_raw_board()
        except (OSError, ValueError) as exc:
            self.error = str(exc)
        finally:
            summary = dict(start_ns=self.start_ns, stop_ns=self.end_ns, sensor_frames=counts,
                           sensor_read_errors=read_errors, raw_board_samples=raw_count,
                           raw_board_tail_flushed=raw_tail_flushed, error=self.error)
            try:
                (self.path / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            except OSError as exc:
                self.error = str(exc)

    def copy_raw_board(self):
        path = self.runtime / "raw_board.csv"
        cutoff = self.end_ns + int(POSTROLL_S * 1e9)
        deadline = time.monotonic() + 4.0
        tail_flushed = False
        # Firmware buffers the CSV, so the last samples can be published after the stop.
        while path.exists() and time.monotonic() < deadline:
            with path.open("rb") as raw:
                raw.seek(max(0, path.stat().st_size - 4096))
                tail = raw.read().rsplit(b"\n", 2)
            stamp = tail[-2].split(b",", 1)[0] if len(tail) > 2 else b""
            if stamp.isdigit() and int(stamp) >= cutoff:
                tail_flushed = True
                break
            time.sleep(.15)
        with (self.path / "raw_board.csv").open("xb") as output:
            output.write(RAW_HEADER)
            if not path.exists():
                return 0, False
            with path.open("rb") as raw:
                if raw.readline() != RAW_HEADER:
                    raise ValueError("Unexpected firmware raw board CSV header.")
                stat = path.stat()
                if self.raw_file is not None and self.raw_file[0] == stat.st_ino:
                    raw.seek(max(raw.tell(), self.raw_file[1]))
                lines = raw.read().split(b"\n")[:-1]
            count = 0
            for line in lines:
                fields = line.split(b",")
                if len(fields) != 4 or not fields[0].isdigit():
                    continue
                if self.start_ns <= int(fields[0]) <= cutoff:
                    output.write(line + b"\n")
                    count += 1
        return count, tail_flushed
