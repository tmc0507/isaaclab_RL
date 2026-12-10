# Generalized QCar Recovery V1 (experimental foundation)

Task: Isaac-QCar-Recovery-v1. Existing tasks and checkpoints are unchanged.
The actor retains continuous normalized velocity and steering commands.
No hidden goal, required reverse distance or required heading change.
The existing onboard footprint and swept observations are enabled (expected
253 actor inputs with default five steering values; verify in runtime).
The asymmetric critic retains the existing privileged geometry.
V1 inherits QCarMeasuredRecoveryEnvCfg: measured encoder, IMU, LiDAR,
and Ackermann drive response are reused without copying calibration constants.
The legacy safe_handoff.enabled flag remains false because V1 implements its
own waypoint-free handoff; the measured hardware classes remain active.

The offline bounded best-first lattice search certifies sampled paths and
rejects already-straight-clear starts. Search failure means UNKNOWN, not
infeasibility. Finite shape palette limits the existing obstacle pool.
Default bank: 13 families x 16 variants. Generation is offline at startup;
larger banks may be expensive. Train/eval use separate seeds; use disjoint
enabled_types for held-out family evaluation. Search preference is randomized,
not a certified forward-only/reverse-only classification.

Reward: signed change of ground-truth potential (70% straight free distance,
30% best forward arc free distance, normalized by 1.2 m), weight 30, with
step_dt compensation. Collision -100, success +100, existing safety, time,
stall and out-of-region terms. No fixed heading or raw front reward.
Success requires 1.2 m straight swept clearance, at least 0.08 m travel,
fresh scans on three distinct scan sequences, settled linear speed and yaw rate,
and both actual steering and commanded steering within tolerance. This is a local straight-handoff proxy, not proof of global escape.
Margins: 0.04 m plus 0.025 m sampling pad. Thresholds are experimental.

## Run from repository root

CPU geometry tests:
```bash
python source/isaaclab_assets/isaaclab_assets/QS_car_v1/tests/test_generalized_geometry.py
```

Smoke test (start small; do not start a long run until it passes):
```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-QCar-Recovery-v1 --num_envs 16 --headless --device cuda:0 \
  --max_iterations 2 env.environment.variants_per_type=2
```

Train after verification:
```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-QCar-Recovery-v1 --num_envs 400 --headless --device cuda:0 \
  --max_iterations 2000 --seed 42
```

Play on a separate seed partition:
```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-QCar-Recovery-v1 --num_envs 1 --checkpoint PATH_TO_V1_CHECKPOINT \
  env.environment.split=eval env.environment.randomize_on_reset=true
```

Do not load V0 checkpoints into V1 (observation shape changed).
Default domain inherits the measured profile (LiDAR dropout 1–5%, delay 1–5
physics steps, measured IMU noise and bias). Do not override the measured
actuator or sensor classes unintentionally.
No Isaac Sim runtime test has been performed in the authoring environment.
CPU test file is provided but not yet executed there.

## Remaining work
Local occupancy map with timestamp-aware odometry, curved handoff,
onboard-only safety supervisor, expert trajectory tracking and imitation,
balanced strategy certification, held-out evaluation runner and performance
benchmarks are not implemented in this foundation. Do not deploy on hardware
as a safety-certified controller. Existing 2D scan perception has blind spots
and does not deskew the rotating scan.
