# Headless PPO with EnJade

These headless training configurations use one visible GPU per worker on Linux. Run commands
from the UniLab checkout. Use the `codex/enjade-g1` branch of both
[UniLab](https://github.com/HaizhouZ/UniLab/tree/codex/enjade-g1) and
[UniSim](https://github.com/HaizhouZ/unisim/tree/codex/enjade-g1) in sibling
directories. Build [EnJade](https://github.com/HaizhouZ/enjade) with box–triangle contact support
for the target GPU following its native build guide. The commands below use
its source tree and native build together.

## Prepare the environment

```bash
uv sync --frozen --extra mujoco
uv pip install --no-deps -e ../unisim
uv pip install 'nvidia-cutlass-dsl==4.6.1' 'cuda-bindings>=13,<14' 'yourdfpy>=0.0.60,<0.1' 'trimesh>=4'
export VERTEX_NATIVE_DIR="$PWD/../enjade/build/native"
export PYTHONPATH="$PWD/../enjade/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0
```

Use `uv run --no-sync` to keep the editable UniSim adapter. A normal sync
restores the released package from the lockfile. EnJade uses logical
`cuda:0`, so select the physical GPU before launching the process.

## Compile the G1 model once

```bash
mkdir -p cache/enjade
curl -fL https://raw.githubusercontent.com/unitreerobotics/unitree_ros/37e8cf528f1e2bded0cd615b63b7b66b6881b3cc/robots/g1_description/g1_29dof.urdf \
  -o cache/enjade/g1_29dof.urdf
uv run --no-sync python scripts/tools/prepare_enjade_g1.py --urdf cache/enjade/g1_29dof.urdf
```

An existing Unitree 29-DoF URDF also works as the input. EnJade loads the
URDF articulation and inertias. MuJoCo resolves UniLab's collision shapes
and PD gains during preparation. The compiler also applies the stand pose
and four excluded body pairs. Rebuild `cache/enjade/g1.npz` when these
inputs change. Training uses native EnJade physics with self-contact and
eight sphere/plane contact flags for the feet. Visual meshes are unnecessary.

## Train and resume G1WalkFlat

```bash
uv run --no-sync train --algo ppo --task g1_walk_flat --sim enjade \
  algo.max_iterations=100 algo.save_interval=20
```

The default batch contains 16 environments. The policy has 29 actions,
98 actor observations and 101 critic observations. Checkpoints are under
`logs/rsl_rl_ppo/G1WalkFlat/`. To continue from `model_99.pt`, replace
`RUN_DIRECTORY_NAME` below with the name of the completed run directory.

```bash
uv run --no-sync train --algo ppo --task g1_walk_flat --sim enjade \
  algo.load_run=RUN_DIRECTORY_NAME algo.checkpoint=99 algo.max_iterations=5
```

The task keeps the G1WalkFlat reward terms and reset randomization. The
native model uses Unitree inertias and EnJade's drive dynamics. MJCF joint
and actuator force limits are not reproduced. Treat reward and trajectory
comparisons with MuJoCo accordingly. Viser playback is unsupported.

For a two-GPU smoke test, expose both devices to the launcher. It starts
one worker per GPU. Each worker sees its own device as `cuda:0` and runs
64 environments, giving 128 environments in total.

```bash
CUDA_VISIBLE_DEVICES=0,1 uv run --no-sync train --algo ppo --task g1_walk_flat \
  --sim enjade algo.num_envs=64 algo.max_iterations=5 algo.save_interval=4
```

## Train the deformable grasp tasks

The two tasks use the same environment as G1WalkFlat. Each is independent
of the G1 model. Prepare the Panda and Wuji assets from the EnJade checkout
and the [official Wuji right hand](https://github.com/wuji-technology/wuji-hand-description/tree/bbc2f64eec834aae616eacc2db1f69016f860c2d).

```bash
uv pip install scipy
git clone https://github.com/wuji-technology/wuji-hand-description.git cache/enjade/wuji-hand-description
git -C cache/enjade/wuji-hand-description checkout bbc2f64eec834aae616eacc2db1f69016f860c2d
uv run --no-sync python scripts/tools/prepare_enjade_grasps.py
uv run --no-sync train --algo ppo --task franka_grasp_cloth --sim enjade algo.max_iterations=100
uv run --no-sync train --algo ppo --task wuji_grasp_ball --sim enjade algo.max_iterations=100
```

Use `--task franka` or `--task wuji` on the preparation command to build
just one model. The Franka task only needs the Panda assets and cloth
material from EnJade. Both models are local cache files. A compatible
native model with matching joints and sensor names can be selected with
`env.scene.model_file=path/to/model.npz`.

Regenerate `cache/enjade/wuji.npz` when upgrading the preparation script or
the EnJade build. Older caches can contain an incomplete ball surface or a
triangulated palm, or enable internal ball contacts. All 158 ball vertices
remain dynamic. Threefold symmetry places a level support triangle under the
center of mass to prevent rolling before the hand touches the ball.
The default model sets `ContactSettings(soft_self_contact=False)`.
Pass `--wuji-surface-self-contact` to the preparation command to enable
contact between nonadjacent ball surface features. Interior vertices and
feature pairs sharing a vertex remain excluded. Both modes retain hand–ball,
inter-digit and ground contacts. The following check verifies the configuration,
the analytic palm and tetrahedral boundary, then exercises both tasks and resets.

```bash
uv run --no-sync python scripts/tools/prepare_enjade_grasps.py --task wuji
uv run --no-sync pytest -o addopts='' -q -rs tests/tasks/manipulation/test_deformable_grasp.py
```

| Task | Policy inputs | Actions | Model |
| --- | ---: | ---: | --- |
| `franka_grasp_cloth` | 48 | 9 | Panda with independent fingers and an unpinned 19 × 19 cloth, 16.65 cm on a side |
| `wuji_grasp_ball` | 81 | 21 | Right hand with 20 joints on a vertical slide and a 158-node tetrahedral ball of radius 32 mm |

The controllers integrate filtered policy commands at 40 Hz. Each control
step can move the target by at most 2.5% of its configured excursion. The
Wuji slide has 12 cm of upward travel. The actor and
critic share joint state, last actions, fingertip positions and live object
measurements. Franka also observes a vertex on the grasp edge. Neither task
loads demonstrations. Dense rewards encourage opposing fingertips near the
target and reward lifting. The final success metric requires a stable hold
with the entire object at least 4 cm off the ground.

Franka starts near the edge and keeps the demo's cloth material, corner,
vertex spacing, gains and 120 Hz simulation. Wuji uses the published URDF
with an analytic box for the palm, capsule finger links, inter-digit contact, the stiff-64
drive gains and a 200 Hz simulation. The ball mesh, elastic properties and
initial pose were reconstructed for this task. The UniSim adapter uses
EnJade's six-coordinate rigid solver. These settings do not reproduce the
original affine-body replay exactly.

Start with the default batch size of two environments. Before increasing
the batch size, check that both tasks can reset individual rows and that
the ball stays within one radius of its initial center under zero actions
for the first 32 control steps. The Wuji configuration uses eight outer
sweeps and five inner iterations at each simulation step.

## Evaluate without rendering

Use a run directory from the corresponding task and the checkpoint number
from its filename. Evaluation writes `play_episode_report.json` beside the
checkpoint. A completed training run alone does not measure grasp success.

```bash
uv run --no-sync eval --algo ppo --task wuji_grasp_ball --sim enjade \
  --render-mode none --load-run RUN_DIRECTORY_NAME algo.checkpoint=99 \
  training.play_env_num=2 training.play_steps=200
```
