"""Quanser QCar and its dead-end driving environment."""

import gymnasium as gym

gym.register(
    id="Isaac-QCar-V1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qcar_v1_env_cfg:QCarV1EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:QCarV1PPORunnerCfg",
    },
)



# ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
#   --task Isaac-QCar-V1 \
#   --num_envs 1 \
#   --checkpoint logs/rsl_rl/qcar_v1/2026-12-04_16-48-49/model_100.pt\
#   --device cpu

gym.register(
    id="Isaac-QCar-Mixed-v0",
    entry_point=f"{__name__}.mixed.env:QCarMixedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mixed.env:QCarMixedEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:QCarMixedPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-QCar-Recovery-v0",
    entry_point=f"{__name__}.mixed.recovery:QCarRecoveryEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mixed.recovery:QCarRecoveryEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:QCarRecoveryPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-QCar-Recovery-Measured-v0",
    entry_point=f"{__name__}.mixed.recovery:QCarRecoveryEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mixed.measured:QCarMeasuredRecoveryEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:QCarRecoveryPPORunnerCfg",
    },
)


# ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
#   --task Isaac-QCar-Mixed-v0 --num_envs 64 --device cuda:0 --headless \
#   --max_iterations 100 --run_name mixed_first \
#   agent.save_interval=20



# ./isaaclab.sh -p scripts/qcar/mixed.py --mode evaluate \
#   --checkpoint logs/rsl_rl/qcar_mixed/2026-12-05_01-28-31_mixed_first/model_99.pt \
#   --split eval --evaluation-class feasible --seed 7103 \
#   --observations both --num_envs 32 --episodes 8 \
#   --device cuda:0 --headless \
#   --output logs/rsl_rl/qcar_mixed/2026-12-05_01-28-31_mixed_first/eval_model_99_seed7103.json




# ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
#   --task Isaac-QCar-Recovery-v0 \
#   --num_envs 400 --headless --device cuda:0 \
#   --seed 42 --max_iterations 2000 --run_name recovery_safe_scratch \
#   env.safe_handoff.enabled=true \
#   env.sim.physx.gpu_max_rigid_contact_count=262144 \
#   env.sim.physx.gpu_max_rigid_patch_count=65536




# ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
#   --task Isaac-QCar-Recovery-v0 --num_envs 1 --device cpu --real-time \
#   --checkpoint logs/rsl_rl/qcar_recovery/2026-12-05_08-42-20_recovery_safe_scratch/model_640.pt\
#   agent.device=cpu env.sim.use_fabric=false \
#   env.safe_handoff.enabled=true \
#   env.environment.split=eval env.environment.randomize_on_reset=true


gym.register(
    id="Isaac-QCar-Recovery-v1",
    entry_point=f"{__name__}.mixed.generalized:QCarGeneralizedRecoveryEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mixed.generalized:QCarGeneralizedRecoveryEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:QCarGeneralizedRecoveryPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-QCar-Recovery-v2",
    entry_point=f"{__name__}.mixed.navigation:QCarNavigationRecoveryEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mixed.navigation:QCarNavigationRecoveryEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:QCarNavigationRecoveryPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-QCar-Recovery-v3",
    entry_point=f"{__name__}.mixed.goal_recovery:QCarGoalRecoveryEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mixed.goal_recovery:QCarGoalRecoveryEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:QCarGoalRecoveryPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-QCar-Recovery-v4",
    entry_point=f"{__name__}.mixed.reorientation:QCarReorientationEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mixed.reorientation:QCarReorientationEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:QCarReorientationPPORunnerCfg",
    },
)
