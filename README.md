# SEIL

Implementation of [Self-evolved Imitation Learning in Simulated World](https://arxiv.org/abs/2509.19460), based on [BAKU](https://github.com/siddhanthaldar/BAKU).

SEIL trains a few-shot policy and its exponential moving average (EMA), records successful LIBERO rollouts, and uses a trajectory classifier to select demonstrations for the next round.

**Evaluation correction.** In the original public code, the action-repeat wrapper discarded the requested LIBERO initial state, even with a repeat count of one. Benchmark evaluation now verifies the restored state and logs each rollout. Use the same checkpoints and seeds for paired re-evaluation. The code correction alone cannot establish the effect on historical results.

## Installation

Run these commands from the repository root on Linux with Python 3.11 and EGL support. The dependency list covers the BAKU policy, selector and LIBERO simulator. For CPU testing, install the CPU builds of PyTorch 2.7.1 and torchvision 0.22.1 before installing the requirements, then add `device=cpu` to the policy commands.

```bash
python3.11 -m venv ~/.venvs/seil-libero
source ~/.venvs/seil-libero/bin/activate
python -m pip install -r SEIL/requirements-libero.txt

git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$VIRTUAL_ENV/src/LIBERO"
git -C "$VIRTUAL_ENV/src/LIBERO" checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
export PYTHONPATH="$VIRTUAL_ENV/src/LIBERO${PYTHONPATH:+:$PYTHONPATH}"
export LIBERO_CONFIG_PATH="$VIRTUAL_ENV/libero-config"
export MUJOCO_GL=egl
python -c 'from libero.libero import benchmark'
```

On first import, LIBERO prompts for a dataset location. The default is sufficient if you supply the dataset path below. Set the environment variables again in each new shell. Only load trusted demonstration pickles and policy files. Legacy checkpoints contain serialized Python objects.

## Data

Download the demonstrations using the [LIBERO instructions](https://github.com/Lifelong-Robot-Learning/LIBERO). Use `libero_10` for Long, or choose `libero_object`, `libero_goal` or `libero_spatial`. The example uses two expert demonstrations per task. Set the paths and run all commands below from the repository root.

```bash
RAW="$HOME/datasets/libero"
DATA="$HOME/datasets/libero-pkl"
RUN="$HOME/seil-runs/long-2shot"
SUITE=libero_10
K=2

python SEIL/baku/data_generation/generate_libero.py \
  --dataset-path "$RAW" --save-path "$DATA" --suites "$SUITE"
```

Skip conversion if you already have [BAKU-format data](https://github.com/siddhanthaldar/BAKU/blob/main/Instructions.md). Conversion reads `$RAW/<suite>/<task>_demo.hdf5` and writes `$DATA/<suite>/<task>.pkl`. Each file contains observations with both 128 × 128 RGB views, actions, states and a 384-dimensional task embedding. The first run downloads the MiniLM text encoder and selector training downloads ResNet-18 weights.

## Train and evolve

Train the policy from scratch and enable EMA with decay 0.999. The example uses the step 500000 snapshots produced by the default schedule.

```bash
python SEIL/baku/train.py root_dir="$DATA" suite/task="$SUITE" \
  num_demos_per_task=$K use_ema=true hydra.run.dir="$RUN/round0"

python SEIL/select/train.py data.data_path="$DATA" data.suite="$SUITE" \
  data.expert_shots=$K output_dir="$RUN/selector"
```

The selector uses the first global RGB image and the action sequence. It trains for 80 epochs with Adam, an initial learning rate of 0.001 and a two-layer LSTM with hidden size 256. Validation uses up to 20 held-out expert trajectories per task drawn with a fixed seed. Keep the trained selector fixed across rounds.

Record 25 rollouts per task for each policy. Distinct recording seeds vary the starting placements. Only successful trajectories enter the pool.

```bash
python SEIL/baku/record.py root_dir="$DATA" suite/task="$SUITE" \
  bc_weight="$RUN/round0/snapshot/500000.pt" env_aug=true record_seed=101 \
  record_path="$RUN/base0" hydra.run.dir="$RUN/record-base0"

python SEIL/baku/record.py root_dir="$DATA" suite/task="$SUITE" \
  bc_weight="$RUN/round0/ema_snapshot/500000.pt" env_aug=true record_seed=102 \
  record_path="$RUN/ema0" hydra.run.dir="$RUN/record-ema0"
```

Select up to 15 distinct successes per task from the combined pool, then train a new policy on the expert and selected data.

```bash
python SEIL/select/inference.py data.suite="$SUITE" \
  "inf_demo_path=[$RUN/base0,$RUN/ema0]" model_weight="$RUN/selector/best_model.pt" \
  select_mode=ascending num_to_save=15 save_dir="$RUN/selected0" \
  output_dir="$RUN/scores0"

python SEIL/baku/train.py root_dir="$DATA" suite/task="$SUITE" \
  num_demos_per_task=$K use_ema=true use_save_demo=true \
  "save_demo_path=[$RUN/selected0]" hydra.run.dir="$RUN/round1"
```

- `ascending` selects the lowest confidence for the known task, `descending` the highest, and `uniform` samples without replacement. Uniform selection also runs without a model file. `mixed` splits the quota between both ends, giving the extra sample to the low-confidence end.
- For action-only checkpoints, set `model.use_img=false` in both selector commands. Long task IDs follow the [BAKU configuration](SEIL/baku/cfgs/suite/task/libero_10.yaml). The stove and moka pot task fills the missing ID 0. Check the label order if using a custom checkpoint.
- In later rounds give each recording and selection a new directory. Pass all selected directories in order, e.g. `"save_demo_path=[$RUN/selected0,$RUN/selected1]"`. To cap each round, add `"num_demo_per_round=[15,15]"`. A task with no successes keeps its expert demonstrations.

## Evaluate

Use the same seed, data and suite for both policies. The default evaluation uses 50 benchmark initial states per task. The rollout horizon follows the longest demonstration in the loaded dataset.

```bash
for policy in snapshot ema_snapshot; do
  python SEIL/baku/eval.py root_dir="$DATA" suite/task="$SUITE" \
    bc_weight="$RUN/round1/$policy/500000.pt" benchmarking=true seed=10000 \
    experiment_label="round1-$policy" hydra.run.dir="$RUN/eval-round1-$policy"
done
```

Each output directory contains aggregate metrics in `eval.csv` and one row per rollout in `eval_episodes.jsonl`. Compare the task, initial-state index, reset seed and actual simulator state across runs before comparing success rates. Use `benchmarking=false` for random resets.

## Regression tests

Run from the repository root. The tests use synthetic trajectories and a simulator double, so they need no demonstration downloads or trained checkpoints.

```bash
OMP_NUM_THREADS=2 python -m unittest discover -s tests -v
```
