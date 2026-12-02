# TGIIF

Implementation of TGIIF for knowledge graph link prediction on WN18RR, including the full architecture with counterfactual (CF) training.

## Quickstart

Run the following commands from the directory containing this README. Linux or WSL, Conda, an NVIDIA GPU with a CUDA-compatible driver, and `g++` are required.

### 1. Set up the environment

The setup script creates the Python environment, installs dependencies and the local package, and checks GPU availability:

```bash
bash setup_v5c_cloud_env.sh
conda activate intersection_feature_cu128
```

### 2. Compile the C++ backend

```bash
(cd openke && bash make.sh)
```

The WN18RR dataset and the training CF cache are included in `benchmarks/WN18RR/` and `counterfactual_cache/`, respectively.

### 3. Train on WN18RR

The following command trains the full model for 1,000 epochs with seed 23 and the training configuration used by the retained main-experiment run. Other hyperparameters are supplied by the launcher.

```bash
export RUN_TAG="tgiif_full_s23_$(date +%Y%m%d_%H%M%S)"
ABLATION=full EPOCHS=1000 SEED=23 LR=0.005 OPTIMIZER=Adam \
  INVARIANT_MARGIN_FRACTION=0.005 RUN_EVAL=0 \
  bash run_v5c_wn18rr_cloud.sh
```

This runs training once and saves the checkpoint, configuration, and training history. Evaluation is performed separately below because the main experiment uses different training and evaluation fractions.

### 4. Evaluate on the test set

After training finishes, run the following command in the same shell. It performs one filtered test evaluation with `m=0.75` and evaluation fraction `0.0001`:

```bash
CHECKPOINT="./checkpoint/ctsnet_${RUN_TAG}_WN18RR_h1_0.005_Adam_ep1000.ckpt" \
  SPLIT=test M=0.75 INVARIANT_MARGIN_FRACTION=0.0001 \
  OUTPUT="./logs/${RUN_TAG}/eval_test_m0.75.log" \
  bash eval_v5c_wn18rr_cloud.sh
```

New outputs are saved in `logs/<RUN_TAG>/` and `checkpoint/`. The repository includes the original main-experiment logs and JSON records in `logs/v5c_full_f005_ep1000_s23_20261111/`; pretrained checkpoints are not included.

## Acknowledgements

This implementation builds on *Knowledge Graphs Can be Learned with Just Intersection Features* (ICML 2024) and [OpenKE](https://github.com/thunlp/OpenKE).
