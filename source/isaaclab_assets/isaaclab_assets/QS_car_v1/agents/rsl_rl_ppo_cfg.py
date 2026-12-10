"""RSL-RL PPO configuration for the Quanser QCar dead-end task."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class QCarV1PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    # Each rollout spans 6.4 seconds at the task's 10 Hz policy rate.
    num_steps_per_env = 64
    max_iterations = 3000
    save_interval = 100
    experiment_name = "qcar_v1"
    obs_groups = {"actor": ["policy"], "critic": ["policy", "privileged"]}
    clip_actions = 1.0

    actor = RslRlMLPModelCfg(
        hidden_dims=[128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[256, 128, 64], activation="elu", obs_normalization=True)

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1e-3,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class QCarMixedPPORunnerCfg(QCarV1PPORunnerCfg):
    experiment_name = "qcar_mixed"


@configclass
class QCarRecoveryPPORunnerCfg(QCarV1PPORunnerCfg):
    experiment_name = "qcar_recovery"
    save_interval = 20


@configclass
class QCarGeneralizedRecoveryPPORunnerCfg(QCarRecoveryPPORunnerCfg):
    experiment_name = "qcar_generalized_recovery"

@configclass
class QCarNavigationRecoveryPPORunnerCfg(QCarGeneralizedRecoveryPPORunnerCfg):
    experiment_name = "qcar_navigation_recovery"
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.6),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[256, 128, 64], activation="elu", obs_normalization=True)
    algorithm = QCarV1PPORunnerCfg().algorithm.replace(entropy_coef=0.01)


@configclass
class QCarGoalRecoveryPPORunnerCfg(QCarNavigationRecoveryPPORunnerCfg):
    experiment_name = "qcar_goal_recovery"


@configclass
class QCarReorientationPPORunnerCfg(QCarGoalRecoveryPPORunnerCfg):
    experiment_name = "qcar_waypoint_recovery"
