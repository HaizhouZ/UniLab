"""WujiHand manipulation registrations."""

from unilab.base import registry
from unilab.envs import ManagerBasedRlEnvCfg, make_manager_based_rl_env

registry.register_env_config("WujiGraspBall", ManagerBasedRlEnvCfg)
registry.register_env("WujiGraspBall", make_manager_based_rl_env, sim_backend="enjade")
