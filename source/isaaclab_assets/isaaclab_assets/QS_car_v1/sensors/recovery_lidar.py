"""QCar LiDAR bin encoding for the recovery Actor and replay of SDK samples."""

from isaaclab.utils import configclass

from .lidar_bins import NEAR_M, POLICY_RANGE_M, SDK_RANGE_M, encode_ranges
from .rotating_lidar import RotatingLidar, RotatingLidarCfg


class RecoveryLidar(RotatingLidar):
    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.data.distances[ids] = 0.0

    def _write_scan(self, ready, scan):
        distance, hits, times, valid = scan
        # A miss at the raycast limit and an unfilled SDK bin both lack a usable range return.
        near = ~valid & (distance == self.cfg.min_range_m)
        encoded, usable = encode_ranges(distance, valid | near, self.cfg.min_range_m, self.cfg.max_range_m)
        super()._write_scan(ready, (encoded, hits, times, usable))


@configclass
class RecoveryLidarCfg(RotatingLidarCfg):
    class_type: type = RecoveryLidar
    scan_direction: int = -1
    min_range_m: float = NEAR_M
    max_range_m: float = POLICY_RANGE_M
    # The old QCar reader accepts up to 8 m before the policy's 5 m cap.
    raycast_max_range_m: float = SDK_RANGE_M
