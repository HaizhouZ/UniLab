# Portable deformable training

The `soft_gripper_lift` task uses an authored MJCF articulation and a tetrahedral object in the same UniSim `SceneCfg`. Its position-controlled gripper has three actuators, and the actor and critic observe joint state and all four soft nodes' positions and velocities. The reward measures the lowest point of the deformable object above the ground.

Use a UniSim checkout with the coupled deformable adapters installed. From the UniLab checkout:

```bash
uv sync --frozen --extra newton
uv pip install --no-deps -e /path/to/unisim
uv run --no-sync train --algo ppo --task soft_gripper_lift --sim newton \
  algo.num_envs=2 algo.max_iterations=1
```

The model and mesh declaration are included in the repository. No robot asset download is needed. For longer training, increase `algo.max_iterations`. The default two-environment configuration is a small integration fixture rather than a tuned grasp benchmark.

The Newton adapter provides device-resident deformable views through `SimBackend.get_deformable_views`. The same interface is available to observation and reward terms; external nodal loads are set through `SimBackend.set_deformable_force_tensor`. The Manager environment's `reset_scene_to_default` event restores both joint and nodal state in the selected environment rows.

The same tetrahedral task has an Isaac Sim 5.1 owner. With an Isaac Sim and IsaacLab worker installed separately, select its Python interpreter through `UNISIM_ISAACSIM_PYTHON` and run:

```bash
uv run --no-sync train --algo ppo --task soft_gripper_lift --sim isaacsim \
  algo.num_envs=2 algo.max_iterations=1
```

The Isaac owner enables CUDA IPC for device-resident rigid and deformable observations. Native nodal force control is available on Newton; Isaac Sim publishes deformable state into GPU IPC buffers and supports selected nodal state commits.
