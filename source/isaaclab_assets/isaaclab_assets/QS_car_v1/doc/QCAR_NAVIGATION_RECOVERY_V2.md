# QCar Recovery V2 — forward navigability

Task: Isaac-QCar-Recovery-v2. Branch: qcar/navigability-recovery-v2.
The V0 measured profile and V1 task remain unchanged.

## Scope

The external controller uses forward-only Hybrid A* and calls a native NMPC
binary. V2 is a separate recovery policy, not a replacement for those systems.
It receives no fixed waypoint. The local handoff proxy cannot guarantee that
the external planner can reach a particular global goal, nor that NMPC can
track every sampled arc. The native NMPC horizon and constraints are unknown.

## Geometry and handoff

- 25 forward continuations: two consecutive 0.9 m Ackermann arcs, five
  conservative curvature choices each (0, +/-0.5/R, +/-1/R).
- Sample every 0.025 m; full rectangular footprint, margin 0.04 m plus
  0.025 m sampling allowance. Runtime also checks live joint curvature bounds.
- Endpoint must be >=1.2 m from initial blocked pose, with >=1.0 m net
  displacement from current pose. Reject re-entry to the initial pose within
  0.25 m and 30 degrees after leaving it. This is a local escape region, not
  a fixed target. One valid continuation suffices.
- Handoff requires no collision/out-of-region, fresh LiDAR, settled measured
  velocity/yaw/steering and three distinct scans. No required reverse or turn.
- Ground-truth geometry is privileged during simulation only. A real handoff
  must use onboard perception and the actual planner's feasibility/progress
  check. No claim of hardware safety certification.

## Training bank and cost

V1 procedural families are reused, but candidates already forward-navigable
under either the exact template test or the approximate forward lattice test
are rejected. A bounded continuous-pose bidirectional search must produce a
collision-free sampled recovery witness ending at a valid handoff.
Search failure is unknown, not infeasibility.

The offline cost field uses 0.12 m XY cells, 24 yaw bins, 51x51x24 nodes,
0.30 m forward/reverse primitives and multi-source reverse Dijkstra from
states with six-step forward reachability to the local exit region. The
graph snaps positions/headings and is not an exact continuous motion planner.
It is only a shaping heuristic. The runtime terminal test uses exact sampled
two-arc geometry. This mismatch can produce imperfect cost gradients or
exclude feasible narrow layouts. Costs cap at 8 m; fields are interpolated
on GPU. No planner is run per environment per policy step.

Reward weights: signed normalized cost improvement +40, navigability
improvement +5, gear change without instantaneous cost improvement -0.2,
inherited safety 5, stall 0.75, time 0.5, collision -100, out-of-region -30,
success +100. These are unvalidated starting values. Signed differences
are not claimed to be policy-invariant potential shaping. No direct steering
bonus and no mandatory reverse.

Actor retains V1 onboard signals with four-frame flattened history; no
privileged field, geometry, or witness is given to actor. Critic remains
asymmetric. PPO init_std 0.6, entropy 0.01, actor [256,128,64].
No curriculum, no BC, no persistent occupancy map yet. Train from scratch.

## CPU tests

From IsaacLab root, in the same Python environment as IsaacLab:

```bash
python source/isaaclab_assets/isaaclab_assets/QS_car_v1/tests/test_navigation_geometry.py
```

## Smoke test

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-QCar-Recovery-v2 --num_envs 8 --headless --device cuda:0 \
  --max_iterations 2 env.environment.variants_per_type=1
```

If registration is missing in a manually copied project, explicitly import
isaaclab_assets.QS_car_v1 after the task imports in train.py/play.py.

## Pilot (only after CPU and smoke pass)

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-QCar-Recovery-v2 --num_envs 64 --headless --device cuda:0 \
  --max_iterations 200 --seed 42 --run_name navigation_v2_pilot \
  env.environment.variants_per_type=4 agent.save_interval=20
```

Cost fields are generated at startup and held in memory. 416 fields alone
take about 104 MB (float32), excluding temporary arrays and simulation.
The runtime sweep has 25x73 samples per env, so throughput must be measured
before scaling to 400 environments. No disk cache or balanced strategy quotas
yet; the same family can yield different maneuver types.

## Evaluation

```bash
./isaaclab.sh -p scripts/qcar/evaluate_recovery.py \
  --task Isaac-QCar-Recovery-v2 --checkpoint PATH_TO_V2_CHECKPOINT \
  --num_envs 16 --split eval --variants 4 --episodes-per-layout 2 \
  --device cuda:0 --headless --output ~/qcar_eval_v2
```

The evaluator also supports V1 (default) and records a traceback in incomplete
summary.json. V1 and V2 success definitions differ, so their native success
rates are not an apples-to-apples comparison. A common external Hybrid A*
+ NMPC handoff benchmark is needed for the research comparison.

## Status

Implementation and CPU test source added; not executed on Isaac Sim or the
user's machine. CPU tests and all-family generation must pass before training.
Persistent mapping, imitation learning, exact external planner integration,
held-out-family benchmarks and hardware validation remain future work.


## F02 generator correction

Reported seed 65000237 failed all 100 candidates in the original generator.
A CPU reproduction found 51 spawn-clearance failures, 21 already-forward
cases, 3 lattice-forward cases and 25 capped lattice costs. A capped cost
is now treated as unknown rather than a rejection. The continuous witness
search falls back to 0.10/0.20/0.30 m strokes, 0.05 m position and 5 degree
heading keys, with a bounded 900-node budget. When the lattice misses the
verified witness, its sampled poses seed the approximate cost field with
remaining path length. The runtime handoff and footprint margin are unchanged.
A CPU reproduction of the geometry/search found a valid witness on candidate
9. The complete repository regression and Isaac Sim smoke test still need
to run locally. A failed bank now reports rejection counts.
