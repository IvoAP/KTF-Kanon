# KTF-Kanon

Research/experimental code for generating **k-anonymized** versions of tabular datasets and evaluating the trade-off between privacy (generalization) and downstream **machine-learning utility**.

The repository includes three anonymization approaches:

- **K-Mondrian**: a simple Mondrian-style recursive partitioning / generalization implementation.
- **Top-Down Greedy**: a greedy, top-down splitting strategy based on a distance proxy.
- **KTA**: a clustering-based approach inspired by Gorilla Troops Optimization (GOA) + fuzzy memberships.

For each approach there is:

- a script to generate anonymized datasets for a chosen $k$ (or a loop of $k$ values) and compute utility/privacy metrics;
- a script to train/evaluate a set of ML models on the generated anonymized datasets.

## Repository layout

- `data/`
	- Raw input datasets.
	- `adults.csv` (Adult Income)
	- IoT Medical datasets (CSV files such as `Attack.csv`, `environmentMonitoring.csv`, `patientMonitoring.csv`). Note: some of these files can be large.
- `src/`
	- `k_mondrian/` (Mondrian anonymization + metrics + ML evaluation)
	- `top_down_greedy/` (Top-Down Greedy anonymization + metrics + ML evaluation)
	- `kta/` (KTA anonymization + metrics + ML evaluation)
- `datasets/`
	- Output anonymized datasets (`anon_k_<k>.csv`) produced by the anonymization scripts.
- `metrics/`
	- Per-method consolidated metric files (one CSV per method).
	- Note: the K-Mondrian method writes to `metrics/mondrian/`.
- `results/`
	- ML evaluation outputs produced by the `ml.py` scripts (per-model CSVs + `all_results.csv`).
	- Note: the K-Mondrian method writes to `results/mondrian/`.

## Quick start

### 1) Create a Python environment

Python 3.9+ is recommended.

Install dependencies:

```bash
pip install pandas numpy scikit-learn xgboost
```

### 2) Generate anonymized datasets + metrics

All anonymization scripts are **interactive**: they will ask you to select the dataset and the mode (single $k$ or loop).

Run from the repository root:

```bash
python src/k_mondrian/anon.py
python src/top_down_greedy/anon.py
python src/kta/anon.py
```

Outputs:

- Anonymized datasets:
	- K-Mondrian: `datasets/k_mondrian/anon_k_<k>.csv`
	- Top-Down Greedy: `datasets/top_down_greedy/anon_k_<k>.csv`
	- KTA: `datasets/kta/anon_k_<k>.csv`
- Metric summary CSV:
	- K-Mondrian: `metrics/mondrian/mondrian_metrics.csv`
	- Top-Down Greedy: `metrics/top_down_greedy/top_down_greedy_metrics.csv`
	- KTA: `metrics/kta/kta_metrics.csv`

### 3) Run ML utility evaluation

After generating anonymized datasets, run:

```bash
python src/k_mondrian/ml.py
python src/top_down_greedy/ml.py
python src/kta/ml.py
```

Each `ml.py` will:

- load all `anon_k_*.csv` from `datasets/<method>/`
- train/evaluate multiple classifiers using cross-validation
- write results to `results/<method>/` (including `all_results.csv`)

## Metrics

The anonymization scripts compute a few common generalization / information-loss metrics, including:

- **NCP** (Normalized Certainty Penalty)
- **GCP** (Global Certainty Penalty)
- **GenIL** (Information Loss)
- **CAVG** (Average Equivalence Class Size)

See `src/*/metrics.py` for the exact definitions used.

## Notes / caveats

- For `k_mondrian` and `top_down_greedy`, the interactive dataset menu may list options that are not currently wired in the `dataset_config`. Out-of-the-box, these scripts are configured for the `adults` dataset.
- For `kta`, two dataset options are supported: `adults` and `iot_medical`.
- The IoT Medical CSVs can be large; runtime and memory usage will depend on your machine.