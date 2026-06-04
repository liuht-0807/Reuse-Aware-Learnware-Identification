# Integrated Learnware Identification and Reuse via Reusability-Aware Metric Learning

## Introduction

Welcome to the source code for the paper "Integrated Learnware Identification and Reuse via Reusability-Aware Metric Learning".

This repository implements our reusability-aware identification approach. The system treats hosted learnwares in a learnware dock system as pseudo-user tasks, evaluates reuse performance among them through leave-one-out reuse evaluation, and learns a specification mapping that organizes learnwares in a reusability-aware space. In this evolved space, closer learnwares are expected to perform better after reuse, allowing identification and reuse to be optimized together.

## Reproduction

### Setup

To reproduce the experiments, you need to first install the necessary dependencies with the following command:

```bash
python -m pip install -r requirements.txt
```

### Data Preparation

The experiments use tabular datasets from the following sources. Please refer to their repositories or dataset pages for dataset preparation:

- `TabZilla`: https://github.com/naszilla/tabzilla
- `TabReD`: https://github.com/yandex-research/tabred
- `TALENT`: https://github.com/qile2000/LAMDA-TALENT
- `Predict Future Sales`: https://www.kaggle.com/competitions/competitive-data-science-predict-future-sales
- `M5 Forecasting`: https://www.kaggle.com/competitions/m5-forecasting-accuracy

Place the downloaded or preprocessed dataset files under `toolkit/benchmarks/{benchmark}/data/` following the corresponding benchmark source layout.

### Code Execution

To conduct the experiments, please execute the command below:

```bash
python main.py --dataset <dataset_name>
```

The supported dataset entries are defined in `toolkit/config.py`.

The command runs the default five seeds, evaluates the checkpoints, and writes:

```text
outputs/results/results.csv
outputs/results/figures/curve_sources.csv
outputs/results/figures/classification_curves.pdf
outputs/results/figures/regression_curves.pdf
```

The classification and regression PDFs are generated when the collected results contain the corresponding task type.

To plot labeled-data curves, pass multiple labeled sample sizes:

```bash
python main.py --dataset <dataset_name> --n_samples 10,50,100,200,500
```

The command uses CUDA device 0 by default. Pass `--cuda_idx <idx>` to select another GPU.
