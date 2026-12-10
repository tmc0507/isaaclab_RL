# QCar V4 — Waypoint reorientation and recovery

Task: `Isaac-QCar-Recovery-v4`  
Experiment: `qcar_waypoint_recovery`

V4 is a separate task derived from V3. The external waypoint is a fixed map-frame direction command; RL does not have to arrive at it. MPC retains responsibility for navigation. The 30-degree per-wheel steering limit, measured drive/IMU/encoder/LiDAR, action dimension 2, policy history 4, actor input 1032 and critic input 1199 are unchanged by design. No curriculum.

## Reward changes

The V3 rewards and success condition remain. Two new terms:
- `waypoint_heading_progress` (5): signed change in the potential
  `(0.35 + 0.65 * navigability) * (1 + cos(bearing_error))`.
  The floor allows heading guidance even while trapped. A temporary turn away
  is permitted; there is no hard heading restriction and no distance-to-waypoint reward.
  The delta is divided by step_dt to match Isaac Lab reward integration.
- `waypoint_alignment_bonus` (10): once on successful handoff, multiplied by
  max(0, cos(bearing_error)). This prefers aligned handoffs but does not
  invalidate an otherwise safe V3 handoff.

Heading shaping uses privileged simulation pose only for training. The actor
still sees the same measured/dead-reckoned relative waypoint features.
The waypoint is not a required terminal position or a prescribed yaw.
A strict terminal heading threshold is deliberately not enabled because the
V3 geometry witnesses were not generated to satisfy such a threshold.

## Short-stroke cost

V3's global 12 cm / 15 degree field and its forward-reachability check are
retained. V4 adds a 1.6 m square patch centered on the initial pose, with
5 cm / 5 degree discretization and forward/reverse primitives of 5, 10, 20,
30 cm. Integer heading changes respect the nominal 52.4 cm turning radius.
The fine graph is anchored to the original coarse field near its boundary
and to sampled continuous recovery witnesses. It is smoothly blended with
the coarse field near the boundary and where fine interpolation has limited
support. It is a training heuristic, not a collision certificate or an
obligation to follow the witness. V3's exact sampled local handoff test remains.

The bank, seeds, geometry, goal positions and witness labels are identical to
V3 for a matched configuration. Fine fields are built at startup on CPU;
this adds preprocessing time and about 0.30 MiB per layout for the final
float32 fine field (temporary sparse graph memory is higher). No disk cache
is implemented. Disable via `env.local_cost_enabled=False` for a heading-only
ablation. For cost-only ablation also set both new reward weights to zero.

## Smoke test and training

From the IsaacLab root (after copying the changed package files):
```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-QCar-Recovery-v4 --num_envs 8 --headless --device cuda:0 \
  --max_iterations 2 env.environment.variants_per_type=1

./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-QCar-Recovery-v4 --num_envs 256 --headless --device cuda:0 \
  --seed 42 --max_iterations 3000 --run_name waypoint_v4_full \
  env.environment.variants_per_type=16 agent.save_interval=50
```

Start from scratch for the main comparison. The architecture is unchanged but
V3 optimizer state is not an appropriate controlled comparison for new rewards.

## Evaluation

```bash
CKPT=$(find logs/rsl_rl/qcar_waypoint_recovery -name model_300.pt | sort | tail -n 1)
./isaaclab.sh -p scripts/qcar/evaluate_recovery.py \
  --task Isaac-QCar-Recovery-v4 --checkpoint "$CKPT" --num_envs 32 \
  --headless --device cuda:0 --split eval --variants 8 --episodes-per-layout 2 \
  --layout-seed 42 --seed 7103 --output ~/qcar_eval_v4_model300
```

New metrics: final waypoint heading error, mean successful heading error,
fraction of successful handoffs within 45 degrees, in addition to V3 outcome,
witness strategy and goal sector reports. The 45-degree metric is diagnostic,
not a termination requirement. Use the same V3 eval bank for comparison.

CPU unit tests:
```bash
python -m unittest discover -s tests -p test_qcar_reorientation.py
QCAR_TEST_BANK=1 python -m unittest discover -s tests -p test_qcar_reorientation.py
```

## Verification status

Source changes and tests are committed. Full CPU test suite and Isaac Sim
runtime have not been executed by the author in the available environment.
Run the smoke test before a long training job. The new weights, lattice
approximation, and benefit on multi-point recovery are unvalidated.
No changes were made to motor startup/reversal, steering actuation, stale
LiDAR action gating, occupancy mapping, or external MPC.
