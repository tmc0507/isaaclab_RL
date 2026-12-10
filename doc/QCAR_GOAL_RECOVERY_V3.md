# QCar V3 — goal-conditioned recovery

Task: `Isaac-QCar-Recovery-v3`. V2 remains unchanged. Train a new policy because the actor input has changed. No curriculum.

## Interface
Each bank entry is one geometry + fixed map-frame XY goal (nominal distance 2–3.2 m, clipped by the local simulation bounds). The goal does not move with the car. No target yaw, no hidden recovery waypoint is fed to the actor. The existing measured encoder/IMU update dead-reckoned body pose, initialized at the episode start. The five new observation channels are [body x, body y, distance, sin bearing, cos bearing]. They are part of the existing four-frame history. Expected policy dimensions: 258 per frame, 1032 flattened, verify the observation manager output before training. Keep actual term order from the exported observation config. Actions remain normalized velocity and steering. Measured dynamics and scan gating inherited from V2.

A green sphere marks the goal in GUI; it is not a collider or raycast target. On real QCar use scripts/qcar/relative_goal.py with synchronized SLAM pose in the same body reference frame and fixed goal in map meters. The helper does not implement SLAM, freshness checks, motor safety or the full actor input assembly. Reject stale poses in the integration layer. The training pose estimate is dead reckoning, not a full SLAM noise model.

## Training and handoff
The goal-conditioned forward-only SE(2) lattice computes approximate distance/reachability to the goal. Reverse Dijkstra over both gears gives a cost-to-handoff field. Continuous sampled recovery witness and 25 two-arc forward continuations use the inflated vehicle footprint. The goal is not a Euclidean-distance reward. Handoff requires a collision-free useful forward continuation whose endpoint reaches the goal tolerance or is forward-reachable in the approximate lattice, plus measured settled speed, steering, yaw and fresh scans. The external forward Hybrid A* and NMPC must still verify takeover. The lattice can produce false positives/negatives; the continuous recovery witness does not certify the full route to the external goal. The local horizon is 1.8 m and grid remains 12 cm/15 degrees, with short continuous witness strokes down to 5 cm. The generator rejects already-forward-reachable starts under its proxy and fails explicitly if its bounded search cannot find a witness. A02 has narrower U walls, D08/F02 explicitly block front and rear, and hard-family sampling is increased. Gear-switch penalty is removed. No guarantee of balanced witness strategies or physically impossible-trap handling. One fixed goal per bank entry, randomized across entries, not arbitrary goal resampling at reset for identical geometry.

## Run
From IsaacLab root after copying the V3 files:
```bash
python -m unittest discover -s tests -p test_qcar_goal_recovery.py
QCAR_TEST_BANK=1 python -m unittest discover -s tests -p test_qcar_goal_recovery.py

./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-QCar-Recovery-v3 --num_envs 8 --headless --device cuda:0 \
  --max_iterations 2 env.environment.variants_per_type=1

./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-QCar-Recovery-v3 --num_envs 256 --headless --device cuda:0 \
  --seed 42 --max_iterations 3000 --run_name goal_v3_full \
  env.environment.variants_per_type=16 agent.save_interval=50
```
CPU bank generation can be slow; 16 variants x 13 families = 208 entries, two float32 fields ~104 MB before other buffers. No disk cache. Start with smoke tests. If generation fails, inspect the family/seed/rejection counts rather than relaxing collision margins.

```bash
CKPT=$(find logs/rsl_rl/qcar_goal_recovery -name 'model_*.pt' | sort -V | tail -1)
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-QCar-Recovery-v3 --checkpoint "$CKPT" --num_envs 4 --device cpu \
  agent.device=cpu env.environment.split=eval env.environment.variants_per_type=2 \
  'env.environment.enabled_types=[D08,F02]' env.environment.randomize_on_reset=False

./isaaclab.sh -p scripts/qcar/evaluate_recovery.py \
  --task Isaac-QCar-Recovery-v3 --checkpoint "$CKPT" --num_envs 32 --headless --device cuda:0 \
  --split eval --variants 8 --episodes-per-layout 2 --layout-seed 42 --seed 7103
```

Evaluator records goal XY and initial goal bearing, and reports by goal sector as well as type and witness strategy. V2 and V3 use different task success definitions and layout distributions; do not interpret their raw success rates as a controlled comparison. Use a common external-planner benchmark for final comparison. No Isaac Sim runtime or CPU geometry test was executed during this source edit; tests are supplied for local verification.

## Reward revision
The initial V3 inherited most V2 reward weights. The revised V3 uses signed goal-conditioned cost progress (60), signed navigability progress (8), success event (+120), collision event (-150), time rate (-0.35/s), existing LiDAR safety (weight 5) and out-of-region (-30). No speed-based idle penalty and no gear-switch penalty. A training-only progress monitor checks new episode-best cost (6 cm improvement) or navigability score (0.025 improvement). After 3 seconds of fresh, non-navigable steps without new progress, a penalty ramps to -1/s over 2 seconds. A pose revisit within 7 cm and 10 degrees after at least 18 cm of travel, at a lag of 1–4 s, and after 2 s without new progress, costs -1.5/s. Travel effort costs -0.5 per meter. Neither monitor penalty applies while a goal-conditioned handoff path is available; necessary reversals are not directly penalized. No direct goal distance reward. All weights are starting hypotheses, not tuned results. The monitor uses privileged simulation pose only in training reward, not actor input. A standalone synthetic CPU check passed for oscillation, productive movement, stationary no-progress, partial reset and handoff exemption. Isaac Sim integration and training remain untested. Run `python -m unittest discover -s tests -p test_qcar_goal_progress.py` locally.
