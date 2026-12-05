# HDFS Log Anomaly Detection

Unsupervised anomaly detection on Hadoop Distributed File System (HDFS) logs, built for FC305 AI Essentials for Cybersecurity at the University of Prince Mugrin. Three models learn what normal HDFS behaviour looks like and flag blocks that deviate from it. A Streamlit app runs all three models on a raw log file and presents the results as a ranked alert list for a SOC analyst.

## Overview

HDFS writes every operation on a data block (allocation, replication, confirmation, deletion) to its logs. A failing block leaves a trail that differs from the normal pattern, either in which events occur or in the order they occur. The project groups log lines by block ID and checks each block with three models:

| Model | What it looks at | Decision rule |
| --- | --- | --- |
| Isolation Forest | Event counts per block | Anomaly score above the threshold chosen on validation (0.3567) |
| Autoencoder | Event counts per block | Reconstruction error above the threshold chosen on validation (0.1203, bottleneck 32) |
| LSTM (DeepLog-style) | Event order within a block | Next-event prediction: an event is a miss if it is not in the top 5 predictions; one miss flags the block (window 10, hidden size 64) |

All models are trained on normal blocks only. A block that contains an event never seen in normal training data is flagged by all three models.

## Dataset

[HDFS_v1](https://github.com/logpai/loghub) from LogHub: 11,175,629 log lines collected over 38.7 hours on a 203-node cluster, with block-level labels.

| Split | Blocks | Anomalies |
| --- | --- | --- |
| Train | 345,036 | 11,158 |
| Validation | 115,012 | 4,000 |
| Test | 115,013 | 1,680 |

The split is 60/20/20 by each block's first timestamp, so training data always comes before validation and test data. Log lines were parsed into 47 event templates with Drain3.

## Results

Test set, 115,013 blocks:

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR |
| --- | --- | --- | --- | --- | --- | --- |
| Isolation Forest | 0.023 | 0.954 | 0.044 | 0.748 | 0.446 | 0.6073 |
| Autoencoder | 0.922 | 0.998 | 0.959 | 0.9998 | 0.989 | 0.0012 |
| LSTM | 0.797 | 0.649 | 0.715 | 0.824 | 0.623 | 0.0025 |

Model agreement on the test set:

| Rule | Precision | Recall |
| --- | --- | --- |
| At least 1 model | 0.024 | 1.000 |
| At least 2 models | 0.875 | 0.999 |
| All 3 models | 0.896 | 0.602 |

The Autoencoder is the strongest single model. Isolation Forest finds most anomalies but flags too many normal blocks to be used alone. The LSTM is the only model that checks event order, and it explains each alert by showing the event it expected and the event that occurred. Requiring at least two models to agree keeps almost all anomalies while removing most false alarms, which is why the app ranks alerts by agreement.

## Triage app

The Streamlit app takes a raw HDFS log (the included demo log or an uploaded file) and:

- matches each line to an event template and groups lines by block ID
- scores every block with the three models
- assigns a priority by the number of models that flag it: High (3), Medium (2), Low (1), Clear (0)
- explains each alert: which models flagged it and why, the event sequence, where the order broke, and the related log lines with IP addresses partly masked
- lets the analyst confirm an anomaly or mark it as a false alarm

The demo log (`data/demo/demo_hdfs.log`) contains 200 blocks from the test set: 180 normal and 20 anomalies.

## Repository structure

```
app/            Streamlit triage app
data/
  demo/         Demo log and its labels
  raw/          Original HDFS_v1 files (not included, see below)
models/         Trained models, thresholds, tuning results and figures
notebooks/
  01_parse.ipynb             Parsing with Drain3, EDA and time-based split
  02_features.ipynb          Event vocabulary and count features
  03_isolation_forest.ipynb  Isolation Forest training and tuning
  04_autoencoder.ipynb       Autoencoder training and tuning
  05_lstm.ipynb              LSTM training, tuning, evaluation and error analysis
  06_evaluation.ipynb        Comparison of all models on the test set
src/
  parse.py           Log parsing helpers
  matcher.py         Template matcher used by the app to parse new logs
  count_models.py    Loading and scoring of Isolation Forest and the Autoencoder
  lstm_detector.py   LSTM model, scoring and alert explanations
  make_demo_log.py   Builds the demo log from test blocks
.streamlit/     App theme
```

## Getting started

Requirements: Python 3.12.

```
git clone https://github.com/GhaidaAlharbi-H/hdfs-log-anomaly-detection.git
cd hdfs-log-anomaly-detection
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

Run the app:

```
python -m streamlit run app/app.py
```

Choose "Demo log" in the sidebar and click "Analyse log".

## Reproducing the results

The processed data files in `data/` let notebooks 02 to 06 run directly. To rebuild everything from the raw logs:

1. Download `HDFS_v1.zip` from [LogHub on Zenodo](https://zenodo.org/records/8196385) and extract it into `data/raw/`, so that `data/raw/HDFS.log` and `data/raw/preprocessed/anomaly_label.csv` exist.
2. Run the notebooks in order, from `01_parse.ipynb` to `06_evaluation.ipynb`.
3. Optionally rebuild the demo log with `python src/make_demo_log.py`.

The raw dataset is about 1.5 GB and is not stored in this repository.

## Limitations

- The models learn the normal behaviour of one HDFS cluster and would need retraining for another system.
- The LSTM was trained on a sample of 50,000 normal blocks because of CPU limits.
- Drain3 merged a normal event ("PacketResponder ... terminating") and a failure event ("... Interrupted") into one template.
- The app runs locally on uploaded files; it does not read live log streams and has no user accounts.

## Team

| Member | Contribution |
| --- | --- |
| [Name] | Log parsing, EDA and data split |
| [Name] | Feature engineering, Isolation Forest and Autoencoder |
| Ghaida Alharbi | LSTM model, Streamlit app and repository |
| [Name] | Model evaluation and deployment |

## References

- Du, M., Li, F., Zheng, G., & Srikumar, V. (2017). DeepLog: Anomaly detection and diagnosis from system logs through deep learning. ACM CCS.
- Xu, W., Huang, L., Fox, A., Patterson, D., & Jordan, M. I. (2009). Detecting large-scale system problems by mining console logs. ACM SOSP.
- Zhu, J., He, S., He, P., Liu, J., & Lyu, M. R. (2023). Loghub: A large collection of system log datasets for AI-driven log analytics. IEEE ISSRE.
