"""Exercise grasp scoring and the optional EnJade Manager lifecycle."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir

from unilab.base import registry
from unilab.base.config_adapter import EnvConfigAdapter
from unilab.tasks.manipulation.deformable_grasp import grasp_score

ROOT = Path(__file__).resolve().parents[3]


def test_success_requires_opposition_clearance_and_low_speed() -> None:
    state = torch.zeros(5, 12)
    state[:, 2] = 0.09
    state[:, 8] = 0.05
    state[1, 8] = 0.0  # One edge is up, the opposite edge is on the ground.
    state[2, 5] = 1.0  # An airborne object is not held.
    target = state[:, :3]
    first = target + torch.tensor([0.032, 0, 0])
    second = target - torch.tensor([0.032, 0, 0])
    second[3] = first[3]
    second[4, 0] -= 0.3
    reward, success = grasp_score(state, target, first, second, 0.032, 0.04)
    assert success.tolist() == [True, False, False, False, False]
    assert bool((reward[0] > reward[1:]).all())


@pytest.mark.slow
@pytest.mark.parametrize(
    ("slug", "asset", "actions", "width"),
    [("franka_grasp_cloth", "franka", 9, 48), ("wuji_grasp_ball", "wuji", 21, 81)],
)
def test_grasp_owner_rollout_and_selected_reset(slug, asset, actions, width) -> None:
    pytest.importorskip("enjade")
    if not torch.cuda.is_available() or not (ROOT / f"cache/enjade/{asset}.npz").is_file():
        pytest.skip("Prepare the native grasp models and select a CUDA GPU")
    registry.ensure_registries()
    with initialize_config_dir(config_dir=str(ROOT / "src/unilab/conf/ppo"), version_base="1.3"):
        cfg = compose("config", overrides=[f"task={slug}/enjade"])
    env = registry.make(
        cfg.training.task_name,
        sim_backend="enjade",
        env_cfg_override=EnvConfigAdapter(cfg, root_dir=ROOT).build_task_env_cfg_override(),
        num_envs=2,
    )
    try:
        obs, _ = env.reset(seed=123)
        # Keep both rows away from the randomized first timeout while probing reset.
        env.set_episode_length_buf(torch.zeros(2, dtype=torch.long, device=env.device))
        assert obs["obs"].shape == (2, width)
        assert env.action_manager.total_action_dim == actions

        def read_object():
            return env.scene.read_plan.sensor_tensor_views("robot", ("object",)).values["object"]

        initial = read_object().clone()
        for _ in range(4):
            state = env.step(torch.full((2, actions), 0.1, device=env.device))
            assert torch.isfinite(state.obs["obs"]).all()
            assert torch.isfinite(state.reward).all()
        before = read_object().clone()
        assert not torch.equal(before[0], initial[0])
        env.reset(env_ids=torch.tensor([0], device=env.device))
        torch.testing.assert_close(read_object()[0], initial[0])
        torch.testing.assert_close(read_object()[1], before[1])
        # A restart must clear the command integrator of just the selected row.
        control = env.action_manager.get_term("joints")
        zero = torch.zeros((2, actions), device=env.device)
        control.process_actions(zero)
        assert not torch.equal(control.processed_action[0], control.processed_action[1])
        control.reset()
        control.process_actions(zero)
        home = control.processed_action.clone()
        torch.testing.assert_close(home[0], home[1])
        if asset == "wuji":
            lift = control.target_names.index("lift")
            for _ in range(40):
                control.process_actions(torch.full_like(zero, 5.0))
            travel = control.processed_action[:, lift] - home[:, lift]
            assert bool(((travel > 0.04) & (travel <= 0.12)).all())
    finally:
        env.close()
