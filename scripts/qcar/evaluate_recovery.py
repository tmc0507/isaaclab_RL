"""Balanced, deterministic-policy evaluation for Isaac-QCar-Recovery-v1 through v4.

Run from the IsaacLab root with ./isaaclab.sh -p scripts/qcar/evaluate_recovery.py.
No training, reward modification, or checkpoint writes.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import traceback
from collections import defaultdict
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from statistics import mean

OUTCOMES = ("success", "collision", "out_of_region", "timeout")


def aggregate(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    result = []
    for name, items in sorted(groups.items()):
        n = len(items)
        successes = [r for r in items if r["outcome"] == "success"]
        timeouts = [r for r in items if r["outcome"] == "timeout"]
        record = {key: name, "episodes": n}
        for outcome in OUTCOMES:
            count = sum(r["outcome"] == outcome for r in items)
            record[outcome + "_count"] = count
            record[outcome + "_rate"] = count / n
        record.update(
            mean_success_time_s=mean(r["time_s"] for r in successes) if successes else None,
            mean_episode_time_s=mean(r["time_s"] for r in items),
            mean_travel_m=mean(r["travel_m"] for r in items),
            mean_gear_changes=mean(r["gear_changes"] for r in items),
            mean_min_clearance_proxy_m=mean(r["min_clearance_proxy_m"] for r in items),
            mean_max_forward_m=mean(r["max_forward_m"] for r in items),
            timeout_ever_clear_count=sum(r["ever_clear"] for r in timeouts),
            timeout_never_clear_count=sum(not r["ever_clear"] for r in timeouts),
            timeout_mean_stationary_fraction=(
                mean(r["stationary_fraction"] for r in timeouts if r["stationary_fraction"] is not None)
                if any(r["stationary_fraction"] is not None for r in timeouts) else None
            ),
        )
        if "max_navigability_score" in items[0]:
            record["mean_max_navigability_score"] = mean(r["max_navigability_score"] for r in items)
        if "final_waypoint_error_deg" in items[0]:
            record["mean_final_waypoint_error_deg"] = mean(r["final_waypoint_error_deg"] for r in items)
            record["mean_success_waypoint_error_deg"] = mean(r["final_waypoint_error_deg"] for r in successes) if successes else None
            record["success_aligned_45_rate"] = mean(r["final_waypoint_error_deg"] <= 45. for r in successes) if successes else None
        if "final_front_clearance_m" in items[0]:
            record["mean_final_front_clearance_m"] = mean(r["final_front_clearance_m"] for r in items)
            record["mean_success_front_clearance_m"] = mean(r["final_front_clearance_m"] for r in successes) if successes else None
            record["ever_aligned_rate"] = mean(r["ever_aligned"] for r in items)
            record["qualified_success_rate"] = sum(r["final_waypoint_error_deg"] <= 45.001 and r["final_front_clearance_m"] >= .60-1e-5 for r in successes) / n
        result.append(record)
    return result


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def write_reports(output, rows, metadata, complete):
    overall = aggregate([{**r, "group": "all"} for r in rows], "group")
    by_type = aggregate(rows, "type_id")
    by_layout = aggregate(rows, "layout_id")
    by_strategy = aggregate(rows, "witness_strategy")
    report = {
        **metadata, "complete": complete, "episodes_completed": len(rows),
        "overall": overall[0] if overall else None,
        "by_type": by_type, "by_layout": by_layout, "by_witness_strategy": by_strategy,
    }
    if rows and "goal_sector" in rows[0]:
        report["by_goal_sector"] = aggregate(rows, "goal_sector")
        write_csv(output / "by_goal_sector.csv", report["by_goal_sector"])
    write_csv(output / "episodes.csv", rows)
    write_csv(output / "by_type.csv", by_type)
    write_csv(output / "by_layout.csv", by_layout)
    write_csv(output / "by_strategy.csv", by_strategy)
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    return report


def classify(flags):
    if len(flags) != 4 or sum(bool(x) for x in flags) != 1:
        raise RuntimeError(f"Expected exactly one terminal reason, got {flags}")
    return OUTCOMES[next(i for i, flag in enumerate(flags) if flag)]


def witness_strategy(gears):
    # Describes the sampled feasible witness, NOT a necessary maneuver.
    if len(set(gears)) > 1:
        return "multipoint_witness"
    if gears and gears[0] > 0:
        return "forward_only_witness"
    if gears and gears[0] < 0:
        return "reverse_only_witness"
    return "unknown_witness"


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("Isaac-QCar-Recovery-v1", "Isaac-QCar-Recovery-v2", "Isaac-QCar-Recovery-v3", "Isaac-QCar-Recovery-v4"), default="Isaac-QCar-Recovery-v1")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--split", choices=("train", "eval"), default="eval")
    parser.add_argument("--types", nargs="+", default=None, help="Subset of V1 family IDs.")
    parser.add_argument("--variants", type=int, default=8, help="Layouts per family.")
    parser.add_argument("--episodes-per-layout", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7103, help="Simulation RNG seed.")
    parser.add_argument("--layout-seed", type=int, default=42, help="Bank RNG seed.")
    parser.add_argument("--output", type=Path, default=None, help="New output directory.")
    parser.add_argument("--coarse-cost", action="store_true", help="V4 only: disable fine local cost for ablation.")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if min(args.num_envs, args.variants, args.episodes_per_layout) < 1:
        parser.error("num_envs, variants and episodes-per-layout must be positive")
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        parser.error(f"Checkpoint not found: {checkpoint}")
    output = args.output or checkpoint.parent / (
        f"eval_{checkpoint.stem}_{args.split}_{datetime.now():%Y%m%d_%H%M%S}"
    )
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)

    app = AppLauncher(args).app
    env = None
    rows = []
    metadata = {
        "task": args.task, "checkpoint": str(checkpoint),
        "split": args.split, "seed": args.seed, "layout_seed": args.layout_seed,
        "variants_per_type": args.variants, "episodes_per_layout": args.episodes_per_layout,
        "deterministic_policy": True, "sampling": "balanced_fixed_layout_batches",
        "notes": [
            "Eval split is unseen seeds of the same procedural families, not unseen families.",
            "Witness strategy describes one feasible path, not a proven required maneuver.",
            "Clearance is the V1 SAT separation proxy, not exact Euclidean distance.",
            "Stationary fraction uses nonterminal samples with planar speed below 0.03 m/s.",
            "Ever clear uses the task-specific local handoff geometry: straight in V1, useful two-arc forward continuation in V2; goal-conditioned continuation in V3/V4.",
            "Success is local handoff, not global navigation success.",
            "Repeated trials of a layout are not independent geometry samples.",
        ],
    }
    complete = False
    try:
        import gymnasium as gym
        import torch
        import isaaclab_assets.QS_car_v1  # Explicit registration, including manually copied packages.
        from isaaclab_tasks.utils import load_cfg_from_registry
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
        from rsl_rl.runners import OnPolicyRunner
        from isaaclab_assets.QS_car_v1.mixed.generalized_layouts import TYPES, HANDOFF_M
        from isaaclab_assets.QS_car_v1.mixed.layouts import TYPE_IDS
        from isaaclab_assets.QS_car_v1.mdp.task_state import task_signals

        v4 = args.task.endswith("-v4")
        v3 = v4 or args.task.endswith("-v3")
        v2 = v3 or args.task.endswith("-v2")
        if v2:
            from isaaclab_assets.QS_car_v1.mixed.navigation_layouts import TYPES, HORIZON
            HANDOFF_M = HORIZON
        types = tuple(dict.fromkeys(args.types or TYPES))
        if not set(types).issubset(TYPES):
            raise ValueError(f"Unsupported types: {set(types) - set(TYPES)}; choose from {TYPES}")
        task = metadata["task"]
        cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
        agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
        if args.coarse_cost and not v4:
            raise ValueError("--coarse-cost is only supported for V4")
        if v4:
            cfg.local_cost_enabled = not args.coarse_cost
            metadata["local_cost_enabled"] = cfg.local_cost_enabled
        cfg.scene.num_envs = min(args.num_envs, len(types) * args.variants)
        cfg.seed = args.seed
        cfg.sim.device = args.device or "cuda:0"
        agent.seed = args.seed
        agent.device = cfg.sim.device
        # Match Isaac Lab train/play: migrate legacy model and policy fields
        # before converting to the dictionary consumed by RSL-RL.
        installed_version = version("rsl-rl-lib")
        agent = handle_deprecated_rsl_rl_cfg(agent, installed_version)
        metadata["rsl_rl_version"] = installed_version
        print(f"[EVAL] RSL-RL {installed_version}: applied Isaac Lab config migration", flush=True)
        cfg.environment.enabled_types = types
        cfg.environment.split = args.split
        cfg.environment.layout_seed = args.layout_seed
        cfg.environment.variants_per_type = args.variants
        cfg.environment.randomize_on_reset = False
        cfg.environment.evaluation_class = "feasible"
        env = RslRlVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=agent.clip_actions)
        raw = env.unwrapped
        runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=agent.device)
        runner.load(str(checkpoint))
        policy = runner.get_inference_policy(device=raw.device)
        signals = task_signals(raw)
        n = raw.num_envs
        layouts = raw.layouts
        expected = len(layouts) * args.episodes_per_layout
        metadata.update(
            types=list(types), num_envs=n, layouts=len(layouts), expected_episodes=expected,
            step_dt_s=float(raw.step_dt), episode_length_s=float(raw.max_episode_length * raw.step_dt),
            measured_action_class=type(raw.action_manager.get_term("ackermann")).__name__,
            measured_lidar_class=type(raw.scene["lidar"]).__name__,
        )
        if v4 and hasattr(signals, "front_clearance_m"):
            metadata.update(local_revision="V4.2", handoff_heading_deg=45., handoff_front_m=.60)
        metadata["layout_manifest"] = [
            {"layout_id": i, "type_id": l.type_id, "witness_gears": list(l.gears),
             "witness_strategy": witness_strategy(l.gears), "start_pose": l.witness[0].tolist(),
             "goal_map_xy": list(l.goals[0][:2]) if v3 else None,
             "obstacles": [{"position": list(o.position), "size": list(o.size),
                            "yaw": o.yaw, "cylinder": o.cylinder} for o in l.obstacles]}
            for i, l in enumerate(layouts)
        ]
        print(f"[EVAL] {len(layouts)} layouts x {args.episodes_per_layout} trials = {expected} episodes", flush=True)

        with torch.inference_mode():
            for start in range(0, len(layouts), n):
                if not app.is_running():
                    break
                batch = list(range(start, min(start + n, len(layouts))))
                # All real slots have a fixed layout; padded slots are never counted.
                assignment = batch + [batch[-1]] * (n - len(batch))
                raw.fixed_layout_idx.copy_(torch.tensor(assignment, device=raw.device))
                env.reset()
                obs = env.get_observations()
                if isinstance(obs, tuple):
                    obs = obs[0]
                if raw.layout_idx.tolist() != assignment:
                    raise RuntimeError("Fixed layout assignment did not survive reset.")
                counts = [0] * len(batch)
                max_forward = torch.zeros(n, device=raw.device)
                ever_clear = torch.zeros(n, dtype=torch.bool, device=raw.device)
                stationary = torch.zeros(n, device=raw.device)
                observed = torch.zeros(n, device=raw.device)
                max_steps = args.episodes_per_layout * (int(raw.max_episode_length) + 2) + 2
                for _ in range(max_steps):
                    if not app.is_running():
                        break
                    if all(c >= args.episodes_per_layout for c in counts):
                        break
                    obs, _, done, extras = env.step(policy(obs))
                    done = done.reshape(-1).bool()
                    # V1 retains actual_traversable through reset; it describes the
                    # just-evaluated physics step even for a terminal slot.
                    forward = signals.actual_traversable * HANDOFF_M
                    max_forward = torch.maximum(max_forward, forward)
                    ever_clear |= signals.exit_corridor_clear if v2 else forward >= HANDOFF_M - 1e-5
                    # Robot state has already reset in done slots, so exclude those samples.
                    speed = raw.scene["robot"].data.root_link_lin_vel_b[:, :2].norm(dim=-1)
                    stationary += ((speed < 0.03) & ~done).float()
                    observed += (~done).float()
                    ids = done.nonzero(as_tuple=True)[0].tolist()
                    if not ids:
                        continue
                    cohort = extras.get("qcar_completed")
                    if cohort is None:
                        raise RuntimeError("Missing qcar_completed terminal metrics; check task version.")
                    data = {k: cohort[k].detach().cpu().tolist() for k in
                            ("type", "flags", "time", "travel", "gear_changes", "clearance")}
                    if v2:
                        # Capture episode-level values before auto-reset clears the signals.
                        for key in ("ever_navigable", "max_navigability"):
                            data[key] = cohort[key].detach().cpu().tolist()
                    if v4:
                        data["final_waypoint_error_deg"] = cohort["final_waypoint_error_deg"].detach().cpu().tolist()
                        for key in ("final_front_clearance_m", "ever_aligned"):
                            if key in cohort:
                                data[key] = cohort[key].detach().cpu().tolist()
                    if any(len(v) != len(ids) for v in data.values()):
                        raise RuntimeError("Terminal cohort size differs from done slots.")
                    # Isaac Lab resets done indices in ascending order; the task's
                    # reset() emits its cohort in that order. Verify type and layout.
                    diagnostics = torch.stack((max_forward, ever_clear.float(), stationary, observed), dim=-1)
                    diag = diagnostics[ids].cpu().tolist()
                    for j, slot in enumerate(ids):
                        layout_id = assignment[slot]
                        layout = layouts[layout_id]
                        if TYPE_IDS[data["type"][j]] != layout.type_id:
                            raise RuntimeError("Terminal type mismatch; refusing to mislabel results.")
                        if slot >= len(batch) or counts[slot] >= args.episodes_per_layout:
                            continue
                        counts[slot] += 1
                        outcome = classify(data["flags"][j])
                        best, clear, stopped, samples = diag[j]
                        if v2:
                            clear = bool(data["ever_navigable"][j])
                        row = dict(
                            layout_id=layout_id, type_id=layout.type_id,
                            trial=counts[slot], witness_strategy=witness_strategy(layout.gears),
                            outcome=outcome, time_s=float(data["time"][j]),
                            travel_m=float(data["travel"][j]), gear_changes=int(data["gear_changes"][j]),
                            min_clearance_proxy_m=float(data["clearance"][j]),
                            max_forward_m=float(best), ever_clear=bool(clear),
                            stationary_fraction=float(stopped / samples) if samples else None,
                        )
                        if v2:
                            row["max_navigability_score"] = float(data["max_navigability"][j])
                        if v3:
                            gx,gy = layout.goals[0][:2]
                            sx,sy,syaw = layout.witness[0]
                            bearing = math.atan2(gy-sy,gx-sx)-syaw
                            bearing = math.atan2(math.sin(bearing),math.cos(bearing))
                            row.update(goal_x_m=float(gx),goal_y_m=float(gy),
                                       initial_goal_distance_m=math.hypot(gx-sx,gy-sy),
                                       initial_goal_bearing_deg=math.degrees(bearing),
                                       goal_sector=("front" if abs(bearing)<math.pi/4 else "rear" if abs(bearing)>3*math.pi/4 else "left" if bearing>0 else "right"))
                        if v4:
                            row["final_waypoint_error_deg"] = float(data["final_waypoint_error_deg"][j])
                            if "final_front_clearance_m" in data:
                                row["final_front_clearance_m"] = float(data["final_front_clearance_m"][j])
                                row["ever_aligned"] = bool(data["ever_aligned"][j])
                        if any(isinstance(v, float) and not math.isfinite(v) for v in row.values()):
                            raise RuntimeError(f"Non-finite terminal metrics: {row}")
                        rows.append(row)
                    max_forward[ids] = 0.
                    ever_clear[ids] = False
                    stationary[ids] = 0.
                    observed[ids] = 0.
                write_reports(output, rows, metadata, False)
                print(f"[EVAL] {len(rows)}/{expected} episodes recorded", flush=True)
                if not all(c == args.episodes_per_layout for c in counts):
                    raise RuntimeError(f"Incomplete batch at layout {start}: {counts}")
        complete = len(rows) == expected
        if not complete:
            raise RuntimeError(f"Evaluation interrupted: {len(rows)}/{expected} episodes")
        report = write_reports(output, rows, metadata, True)
        print("\nType   N     Success   Collision   Timeout")
        for r in report["by_type"]:
            print(f'{r["type_id"]:5} {r["episodes"]:4} {r["success_rate"]:10.1%} '
                  f'{r["collision_rate"]:11.1%} {r["timeout_rate"]:9.1%}')
        print(f"[EVAL] Reports: {output}", flush=True)
    except BaseException:
        metadata["error"] = traceback.format_exc()
        raise
    finally:
        try:
            if not complete:
                write_reports(output, rows, metadata, False)
        finally:
            try:
                if env is not None:
                    env.close()
            finally:
                app.close()


if __name__ == "__main__":
    main()
