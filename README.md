# HARP and FLUTE for CARLA

This repository runs Bench2Drive and Fail2Drive through a Gymnasium wrapper around the CARLA leaderboard. HARP uses hindsight feedback to update the high-level driving policy. FLUTE uses a Qwen critic to select among candidate actions.

## Python setup

Use a Linux x86-64 machine with an NVIDIA driver that supports Vulkan, Git, Git LFS, `uv`, and Xvfb. On Ubuntu, install Xvfb and the Vulkan loader with `sudo apt install xvfb libvulkan1`. Run the commands below from the checkout unless a command specifies another directory. Use a filesystem with room for the simulators and model caches.

```bash
git clone git@github.com:harp-flute/harp-flute.git
cd harp-flute
GIT_LFS_SKIP_SMUDGE=1 uv sync --locked --python 3.11
```

Clone the official [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive/tree/0.0.3) evaluator for both benchmarks. Apply the compatibility patch for Python 3.11 and weather-file lookup outside the upstream checkout.

```bash
export BENCH2DRIVE_ROOT="$PWD/../Bench2Drive"
GIT_LFS_SKIP_SMUDGE=1 git clone --branch 0.0.3 https://github.com/Thinklab-SJTU/Bench2Drive.git "$BENCH2DRIVE_ROOT"
git -C "$BENCH2DRIVE_ROOT" checkout 2645714eb1f3a100217928dd113093cae0779f36
git -C "$BENCH2DRIVE_ROOT" apply "$PWD/patches/bench2drive-0.0.3.patch"
export SCENARIO_RUNNER_ROOT="$BENCH2DRIVE_ROOT/scenario_runner"
export PYTHONPATH="$BENCH2DRIVE_ROOT/leaderboard:$SCENARIO_RUNNER_ROOT${PYTHONPATH:+:$PYTHONPATH}"
```

Keep these environment variables set when running either benchmark. Install the FLUTE critic separately to use it in policy evaluation.

## Bench2Drive on CARLA 0.9.16

Download the Linux simulator and matching additional maps from the [CARLA 0.9.16 release](https://github.com/carla-simulator/carla/releases/tag/0.9.16). The additional maps contain Town12 and Town13, which the benchmark uses.

```bash
set -o pipefail
export CARLA_ROOT="$HOME/simulators/carla-0.9.16"
mkdir -p "$CARLA_ROOT"
carla_download=https://carla-releases.s3.us-east-005.backblazeb2.com/Linux
curl -fL "$carla_download/CARLA_0.9.16.tar.gz" | tar -xz -C "$CARLA_ROOT"
curl -fL "$carla_download/AdditionalMaps_0.9.16.tar.gz" | tar -xz -C "$CARLA_ROOT"
```

List routes, then run a short hardware check with CARLA’s BasicAgent. Choose an available Vulkan adapter with `--adapter`. The wrapper starts and shuts down its own CARLA and Xvfb processes.

```bash
.venv/bin/python smoke_test.py --list-routes bench2drive
.venv/bin/python smoke_test.py --route parking-cut-in-001 --adapter 0
```

## Fail2Drive on its packaged simulator

Clone the official [Fail2Drive repository](https://github.com/autonomousvision/fail2drive) for its routes and scenarios. Use the [official Fail2Drive simulator archive](https://huggingface.co/datasets/SimonGer/Fail2Drive) for all Fail2Drive scenarios, including animal routes. It is a modified CARLA 0.9.15 build with its own props, animal blueprints, and scenario behavior. Keep the 0.9.16 installation for Bench2Drive. If you previously set `CARLA_PYTHON_API_ROOT`, unset it when switching simulator installations.

```bash
set -o pipefail
export FAIL2DRIVE_ROOT="$HOME/simulators/fail2drive"
mkdir -p "$FAIL2DRIVE_ROOT"
curl -fL https://huggingface.co/datasets/SimonGer/Fail2Drive/resolve/main/fail2drive_simulator.tar.gz \
  | tar -xz -C "$FAIL2DRIVE_ROOT"

export FAIL2DRIVE_SOURCE="$PWD/../fail2drive"
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/autonomousvision/fail2drive.git "$FAIL2DRIVE_SOURCE"
git -C "$FAIL2DRIVE_SOURCE" checkout bceb18afb7d62e06e990739e013e750d92ad7a88
export FAIL2DRIVE_ROUTES_DIR="$FAIL2DRIVE_SOURCE/fail2drive_split"
export FAIL2DRIVE_SCENARIOS_DIR="$FAIL2DRIVE_SOURCE/scenario_runner/srunner/scenarios"

uv venv --python 3.10 .venv-carla-0915
uv pip install --python .venv-carla-0915/bin/python \
  'carla==0.9.15' 'numpy<2' 'setuptools<81' 'gymnasium==0.29.1' \
  'py-trees==0.8.3' 'opencv-python<4.12' pyyaml scipy absl-py \
  dictor requests pygame tabulate pexpect transforms3d networkx shapely psutil \
  xmlschema ephem matplotlib six simple-watchdog-timer
```

```bash
.venv-carla-0915/bin/python smoke_test.py --list-routes fail2drive
CARLA_ROOT="$FAIL2DRIVE_ROOT" .venv-carla-0915/bin/python smoke_test.py \
  --route generalization-wall-1097 --adapter 0
CARLA_ROOT="$FAIL2DRIVE_ROOT" .venv-carla-0915/bin/python smoke_test.py \
  --route generalization-animals-1076 --adapter 0 --steps 1500
```

Use `--steps` for a longer drive and `--output` to select the directory for leaderboard records. The default location is `exp/smoke`. The checks exercise the scenario, camera, and ego control. The output includes a camera frame. For simultaneous runs, assign each one a distinct `--port` and `--display`.

## Train or evaluate a driving policy

Install the optional policy dependencies.

```bash
GIT_LFS_SKIP_SMUDGE=1 uv sync --locked --extra steervla --extra simlingo
```

For Fail2Drive, export `CARLA_ROOT="$FAIL2DRIVE_ROOT"` and `CARLA_ENV_SUBPROCESS_PYTHON="$PWD/.venv-carla-0915/bin/python"`. For Bench2Drive, use the CARLA 0.9.16 directory and leave `CARLA_ENV_SUBPROCESS_PYTHON` unset. Choose available GPU indices with `--train-gpu` and `--render-adapter`.

### Frozen policy inference

Set the checkpoint variables for the policy you want to run.

| Policy | Planner and action model | Checkpoint variables | Config under `impls/configs/` |
| --- | --- | --- | --- |
| SteerVLA | Separate InternVL2 planner and action model | `STEERVLA_HL_CHECKPOINT`, `STEERVLA_LL_CHECKPOINT` | `simlingo_steervla_eval_config.py` |
| π0.5-AD | OpenPI π0.5 for both planning and actions | `OPENPI_CHECKPOINT` | `steervla_pi_eval_config.py` |
| Mixed (π0.5-AD–SteerVLA) | InternVL2 planner and OpenPI π0.5 actions | `STEERVLA_HL_CHECKPOINT`, `OPENPI_CHECKPOINT` | `steervla_mixed_eval_config.py` |

The `STEERVLA_*_CHECKPOINT` paths can point to run directories or weights files with their Hydra configs. `OPENPI_CHECKPOINT` points to the Orbax step directory containing `params/`. For a different Pi0-CoT checkpoint architecture, set `OPENPI_ACTOR_CONFIG` and match its ego-history setting in the policy config. OpenPI downloads its tokenizers on first use. Set `OPENPI_DATA_HOME` and `HF_HOME` to put the caches on a separate disk.

The example runs the mixed policy on one Bench2Drive route. To use another policy, select its config from the table and export its checkpoint paths.

```bash
export STEERVLA_HL_CHECKPOINT=/path/to/internvl2/checkpoint
export OPENPI_CHECKPOINT=/path/to/openpi/step
./run_carla.sh --agent-config impls/configs/steervla_mixed_eval_config.py \
  --route parking-cut-in-001 --train-mode rl --critic-mode none \
  --eval-only true --enable-updates false --train-gpu 0 --render-adapter 0 \
  -- --max_episodes=1
```

### HARP hindsight training

Set `STEERVLA_HL_CHECKPOINT` and `STEERVLA_LL_CHECKPOINT` for the base policy and `GEMINI_API_KEY` for the hindsight reviewer. To train the high-level policy on one Fail2Drive route, run:

```bash
./run_carla.sh --agent-config impls/configs/simlingo_steervla_cast_relabel_train_config.py \
  --route generalization-wall-1097 --train-mode rl --critic-mode none \
  --eval-only false --enable-updates true --train-gpu 0 --render-adapter 0
```

Set `STEERVLA_HL_REPLAY_ROOT` if you have an offline high-level replay pool. HARP writes relabeled training samples and high-level checkpoints to the run directory.

### FLUTE candidate selection

Set `STEERVLA_HL_CHECKPOINT` and `STEERVLA_LL_CHECKPOINT` for the base policy. Start the critic using the [FLUTE setup instructions](FLUTE/README.md), then run the FLUTE agent. It samples candidates from the frozen driving policy and executes the chunk selected by Qwen.

```bash
./run_carla.sh --agent-config impls/configs/simlingo_steervla_qwen_bon_eval_config.py \
  --route generalization-wall-1097 --train-mode rl --critic-mode none \
  --eval-only true --enable-updates false --train-gpu 0 --render-adapter 0 \
  --qwen-bon-url http://127.0.0.1:18765 \
  -- --bon_qwen_label_source=subtask
```

### Benchmark route sets

The paper's 16-route subsets are listed in `data/harp_flute_bench2drive.txt` and `data/harp_flute_fail2drive.txt`. To preview a leaderboard run, use:

```bash
.venv/bin/python run_leaderboard.py --dry-run --routes @data/harp_flute_bench2drive.txt
```

## Acknowledgments

The environment and leaderboard integrations build on [OGBench](https://github.com/seohongpark/ogbench), [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive), and [Fail2Drive](https://github.com/autonomousvision/fail2drive).
