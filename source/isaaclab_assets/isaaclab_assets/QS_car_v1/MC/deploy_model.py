#!/usr/bin/env python3
"""CPU inference for the 189-input QCar Recovery Actor.

Supply one JSON object per line at the 10 Hz policy rate. A frame contains
scan_m (180 ranges in meters with zero for missing), scan_ready, scan_age_s, board_age_s, velocity_mps,
gyro_z_rad_s (bias corrected), relative_yaw_rad (from recovery start), and
enabled (boolean). Instead of scan_m, lidar_sdk may contain heading_rad,
distance_m and quality arrays from one SDK batch. Optional reset clears action
history. An upstream supervisor owns the sensor timestamps, actuation and the
hardware watchdog. This file emits linear_velocity_mps and steering_angle_rad
as JSON and does not connect to the vehicle.

Use --export-npz on the dev machine to deploy on a CPU with just NumPy.
PyTorch is needed only to read a .pt checkpoint or TorchScript export.
"""

import argparse
import json
import math
import sys
import zipfile
from pathlib import Path
from typing import NamedTuple, Tuple

import numpy as np

BINS = 180
OBS_SIZE = 189
CONTROL_DT = 0.10
MAX_SCAN_AGE_S = 0.18
MAX_BOARD_AGE_S = 0.10
RAW_FRONT_ZERO_RAD = 1.714923639134896
LIDAR_NEAR_M = 0.20
LIDAR_POLICY_M = 5.0
LIDAR_SDK_M = 8.0
WHEELBASE_M = 0.25725
FRONT_TRACK_M = 0.156912
REAR_TRACK_M = 0.157312
WHEEL_RADIUS_M = 0.033
WHEEL_SPEED_LIMIT_RAD_S = 30.0
MAX_STEER_RAD = math.pi / 6
MAX_SPEED_MPS = 0.50
COUNTS_PER_M = 145250.0
MAX_CURVATURE = 1.0 / (WHEELBASE_M / math.tan(MAX_STEER_RAD) + FRONT_TRACK_M / 2)

_RUN = "logs/rsl_rl/qcar_recovery/2026-12-05_11-45-24_recovery_original_rewards/model_499.pt"
_ROOT = next((p for p in Path(__file__).resolve().parents if (p / "isaaclab.sh").is_file()), None)
DEFAULT_CHECKPOINT = (_ROOT / _RUN) if _ROOT else Path("model_499.npz")
_LAYER_IDS = (0, 2, 4)


def _finite_array(value, name, shape=None):
    array = np.asarray(value, dtype=np.float32)
    if (shape is not None and array.shape != shape) or not np.isfinite(array).all():
        raise ValueError(f"{name} has an invalid shape or non-finite values")
    return array


def bin_sdk_returns(heading_rad, distance_m, quality):
    """Convert the calibrated SDK clockwise heading to 180 body-frame bins."""
    heading = np.asarray(heading_rad, dtype=np.float32)
    distance = np.asarray(distance_m, dtype=np.float32)
    quality = np.asarray(quality, dtype=np.float32)
    if heading.ndim != 1 or heading.shape != distance.shape or heading.shape != quality.shape:
        raise ValueError("SDK arrays must have the same one-dimensional shape")
    usable = np.isfinite(heading) & (distance > 0.0) & (distance <= LIDAR_SDK_M) & (quality >= 1)
    theta = -(heading[usable] - RAW_FRONT_ZERO_RAD)
    indices = np.rint(theta * (BINS / (2 * math.pi))).astype(np.int64) % BINS
    nearest = np.full(BINS, np.inf, dtype=np.float32)
    np.minimum.at(nearest, indices, distance[usable])
    return np.where(np.isfinite(nearest), np.clip(nearest, LIDAR_NEAR_M, LIDAR_POLICY_M), 0.0)


class RecoveryActor:
    """Evaluate the exact normalization, affine layers and ELUs of the saved Actor."""

    def __init__(self, checkpoint):
        self.checkpoint = Path(checkpoint)
        if self.checkpoint.suffix == ".npz":
            with np.load(self.checkpoint, allow_pickle=False) as data:
                state = dict(data)
            eps = float(state.pop("epsilon"))
        elif self.checkpoint.suffix == ".pt":
            import torch

            with zipfile.ZipFile(self.checkpoint) as archive:
                scripted = any(name.endswith("/constants.pkl") for name in archive.namelist())
            if scripted:
                actor = torch.jit.load(str(self.checkpoint), map_location="cpu").eval()
                state, eps = actor.state_dict(), float(actor.obs_normalizer.eps)
            else:
                payload = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
                state, eps = payload["actor_state_dict"], 0.01  # RSL-RL EmpiricalNormalization default
            state = {name: value.detach().numpy() for name, value in state.items()}
        else:
            raise ValueError("Use a Recovery .pt checkpoint, TorchScript .pt, or exported .npz")

        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError("Invalid Actor normalization epsilon.")
        self.eps = eps
        self.mean = _finite_array(state["obs_normalizer._mean"], "observation mean", (1, OBS_SIZE))
        self.std = _finite_array(state["obs_normalizer._std"], "observation std", (1, OBS_SIZE))
        if (self.std < 0).any():
            raise ValueError("The Actor has a negative standard deviation.")
        expected = {f"mlp.{layer}.{suffix}" for layer in _LAYER_IDS for suffix in ("weight", "bias")}
        if {name for name in state if name.startswith("mlp.")} != expected:
            raise ValueError("The file is not a three-layer QCar Recovery Actor.")
        self.layers = []
        size = OBS_SIZE
        for layer in _LAYER_IDS:
            weight = _finite_array(state[f"mlp.{layer}.weight"], "layer weight")
            if weight.ndim != 2 or weight.shape[1] != size or weight.shape[0] == 0:
                raise ValueError("The Actor architecture does not match the observation layout.")
            size = weight.shape[0]
            bias = _finite_array(state[f"mlp.{layer}.bias"], "layer bias", (size,))
            self.layers.append((weight, bias))
        if size != 2:
            raise ValueError("The Actor must output exactly speed and steering.")

    def __call__(self, observation):
        observation = _finite_array(observation, "observation")
        if observation.ndim not in (1, 2) or observation.shape[-1] != OBS_SIZE:
            raise ValueError(f"Expected {OBS_SIZE} Actor inputs.")
        value = (observation - self.mean[0]) / (self.std[0] + self.eps)
        for index, (weight, bias) in enumerate(self.layers):
            value = value @ weight.T + bias
            if index != len(self.layers) - 1:
                value = np.maximum(value, 0.0) + np.expm1(np.minimum(value, 0.0))
        return _finite_array(value, "Actor output")

    def export(self, path):
        state = {"obs_normalizer._mean": self.mean, "obs_normalizer._std": self.std, "epsilon": self.eps}
        for layer, (weight, bias) in zip(_LAYER_IDS, self.layers):
            state[f"mlp.{layer}.weight"] = weight
            state[f"mlp.{layer}.bias"] = bias
        path = Path(path)
        if path.suffix != ".npz":
            raise ValueError("The portable Actor export must have a .npz suffix.")
        with path.open("xb") as file:
            np.savez_compressed(file, **state)


class Command(NamedTuple):
    linear_velocity_mps: float
    steering_angle_rad: float
    action: Tuple[float, float]
    status: str


class RecoveryController:
    def __init__(self, actor):
        self.actor = actor
        self.reset()

    def reset(self):
        self.previous = (0.0, 0.0)
        self.steering = 0.0
        self.raw_action = None

    def stop(self, reason):
        self.reset()
        return Command(0.0, 0.0, self.previous, reason)

    def observation(self, scan_m, velocity_mps, gyro_z_rad_s, relative_yaw_rad, scan_ready, scan_age_s):
        ranges = np.clip(_finite_array(scan_m, "LiDAR scan", (BINS,)), 0.0, LIDAR_POLICY_M)
        ranges = np.where(ranges > 0.0, np.maximum(ranges, LIDAR_NEAR_M), 0.0)
        yaw = float(relative_yaw_rad)
        rest = _finite_array([
            velocity_mps, gyro_z_rad_s, math.sin(yaw), math.cos(yaw), self.steering,
            *self.previous, float(scan_ready), min(scan_age_s, 1.0) if scan_ready else 1.0,
        ], "vehicle state", (9,))
        return np.concatenate((ranges / LIDAR_POLICY_M, rest))

    def step(self, scan_m, velocity_mps, gyro_z_rad_s, relative_yaw_rad, *,
             scan_ready, scan_age_s, board_age_s, enabled):
        if type(enabled) is not bool or type(scan_ready) is not bool:
            raise ValueError("enabled and scan_ready must be booleans.")
        scan_age_s, board_age_s = float(scan_age_s), float(board_age_s)
        if not enabled:
            return self.stop("disabled")
        if not scan_ready or not 0.0 <= scan_age_s <= MAX_SCAN_AGE_S:
            return self.stop("waiting_for_scan")
        if not 0.0 <= board_age_s <= MAX_BOARD_AGE_S:
            return self.stop("stale_board")
        observation = self.observation(scan_m, velocity_mps, gyro_z_rad_s, relative_yaw_rad, scan_ready, scan_age_s)
        if not observation[:BINS].any():
            return self.stop("empty_scan")
        raw_action = self.actor(observation)
        self.raw_action = tuple(float(value) for value in raw_action)
        speed_action, steer_action = (float(value) for value in np.clip(raw_action, -1.0, 1.0))
        curvature = max(-MAX_CURVATURE, min(MAX_CURVATURE, math.tan(steer_action * MAX_STEER_RAD) / WHEELBASE_M))
        self.steering = math.atan(WHEELBASE_M * curvature)
        wheel_factor = 1.0 + abs(curvature) * REAR_TRACK_M / 2
        speed_limit = WHEEL_SPEED_LIMIT_RAD_S * WHEEL_RADIUS_M / wheel_factor
        speed = max(-speed_limit, min(speed_limit, speed_action * MAX_SPEED_MPS))
        self.previous = (speed_action, steer_action)
        return Command(speed, self.steering, self.previous, "active")


class EncoderImu:
    """Optional raw board adapter for one 24-bit HIL encoder and calibrated gyro."""

    def __init__(self, gyro_bias_rad_s, *, encoder_sign=1, gyro_sign=1):
        if encoder_sign not in (-1, 1) or gyro_sign not in (-1, 1) or not math.isfinite(gyro_bias_rad_s):
            raise ValueError("Invalid board calibration.")
        self.bias = float(gyro_bias_rad_s)
        self.encoder_sign, self.gyro_sign = encoder_sign, gyro_sign
        self.reset()

    def reset(self):
        self.previous = None
        self.relative_yaw_rad = 0.0

    def update(self, timestamp_ns, encoder_counts, gz_rad_s):
        now = int(timestamp_ns)
        count = int(encoder_counts) % (1 << 24)
        gyro = self.gyro_sign * (float(gz_rad_s) - self.bias)
        if not math.isfinite(gyro):
            raise ValueError("Invalid gyro sample.")
        if self.previous is None:
            self.previous = (now, count, gyro)
            return None
        prev_ns, prev_count, prev_gyro = self.previous
        dt = (now - prev_ns) * 1e-9
        if dt <= 0.0:
            raise ValueError("Board timestamps must increase.")
        self.previous = (now, count, gyro)
        if dt > MAX_BOARD_AGE_S:
            return None
        delta = (count - prev_count + (1 << 23)) % (1 << 24) - (1 << 23)
        velocity = self.encoder_sign * delta / (COUNTS_PER_M * dt)
        self.relative_yaw_rad += 0.5 * (prev_gyro + gyro) * dt
        return velocity, gyro, self.relative_yaw_rad


def run_stream(controller):
    for line in sys.stdin:
        try:
            frame = json.loads(line)
            if not isinstance(frame, dict):
                raise ValueError("Expected a JSON object.")
            if frame.get("reset") is True:
                controller.reset()
            if "lidar_sdk" in frame:
                scan = bin_sdk_returns(**frame["lidar_sdk"])
            else:
                scan = frame["scan_m"]
            command = controller.step(
                scan, frame["velocity_mps"], frame["gyro_z_rad_s"], frame["relative_yaw_rad"],
                scan_ready=frame["scan_ready"], scan_age_s=frame["scan_age_s"],
                board_age_s=frame["board_age_s"], enabled=frame["enabled"],
            )
            print(json.dumps(command._asdict(), allow_nan=False), flush=True)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            print(json.dumps({**controller.stop("invalid_frame")._asdict(), "error": str(exc)}), flush=True)


def self_test(actor):
    output = actor(np.zeros(OBS_SIZE, dtype=np.float32))
    assert output.shape == (2,) and np.isfinite(output).all()
    observed = bin_sdk_returns(RAW_FRONT_ZERO_RAD - np.deg2rad([0, 0.4, 90, -90]), [.4, .3, 7, .1], [1, 1, 1, 1])
    np.testing.assert_allclose(observed[[0, 45, 135, 1]], [.3, 5., .2, 0.])
    encoder = EncoderImu(0.01)
    assert encoder.update(0, (1 << 24) - 2, 0.01) is None
    np.testing.assert_allclose(encoder.update(10_000_000, 2, 0.01), [4 / (COUNTS_PER_M * 0.01), 0., 0.])
    controller = RecoveryController(actor)
    sample = np.full(BINS, 1., dtype=np.float32)
    command = controller.step(sample, 0.0, 0.0, 0.0, scan_ready=True, scan_age_s=.03, board_age_s=.01, enabled=True)
    assert command.status == "active" and abs(command.linear_velocity_mps) <= MAX_SPEED_MPS
    stale = controller.step(sample, 0.0, 0.0, 0.0, scan_ready=True, scan_age_s=.25, board_age_s=.01, enabled=True)
    assert stale.status == "waiting_for_scan" and stale.action == (0., 0.)
    print("OK: Actor, SDK bins, encoder rollover, action limits and stale-scan stop.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--export-npz", type=Path, help="Save portable CPU weights, then exit.")
    parser.add_argument("--self-test", action="store_true", help="Check inference and input safety, then exit.")
    args = parser.parse_args()
    actor = RecoveryActor(args.checkpoint)
    if args.self_test:
        self_test(actor)
    if args.export_npz:
        actor.export(args.export_npz)
        print(args.export_npz)
    if not args.self_test and not args.export_npz:
        run_stream(RecoveryController(actor))


if __name__ == "__main__":
    main()
