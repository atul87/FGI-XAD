# FGI-XAD

## Federated Generative Intelligence for Explainable and Autonomous Cyber Defence in Critical Infrastructures

This repository is the research implementation accompanying the paper:

> Atul, B. A. Mohammed, V. Shukla, V. Shukla, M. K. Das and D. Mishra, "Federated Generative Intelligence for Explainable and Autonomous Cyber Defence in Critical Infrastructures," *2025 2nd International Conference on Intelligent Systems for Cybersecurity (ISCS)*, Gurugram, India, 2025, pp. 1-6. DOI: [10.1109/ISCS69371.2025.11386415](https://doi.org/10.1109/ISCS69371.2025.11386415).

**Keywords:** Federated Learning, Generative Models, Explainable AI, Deep Reinforcement Learning, Cybersecurity, Critical Infrastructures, Anomaly Detection.

## Research Overview

FGI-XAD addresses four connected challenges in cyber defence for distributed critical infrastructure:

- **Privacy:** operational data cannot be freely centralized across sites.
- **Detection:** static rules are weak against changing and previously unseen attacks.
- **Trust:** opaque anomaly detectors are difficult for analysts to validate.
- **Response:** manual decisions increase the time between detection and mitigation.

The framework combines federated learning, generative anomaly detection, explainable AI, and autonomous response. Raw data remains at local client nodes; model updates are aggregated centrally; anomaly explanations become part of the response agent's state.

## Paper-to-Implementation Mapping

| Paper component | Repository implementation |
| --- | --- |
| Distributed data processing | `src/data/loaders.py`, `src/data/preprocessing.py` |
| Feature selection | `src/data/feature_engineering.py` |
| Federated clients and FedAvg | `src/federated/client.py`, `src/federated/server.py`, `src/federated/simulation.py` |
| Generative anomaly detection | `src/models/lstm_vae.py` |
| Differential privacy | `src/privacy/differential_privacy.py` |
| SHAP explainability and DRL state features | `src/xai/shap_explainer.py` |
| Autonomous defence environment and agents | `src/drl/environment.py`, `src/drl/agents.py` |
| End-to-end FGI-XAD orchestration | `src/pipeline.py` |
| Experimental validation and ablation | `src/evaluation/` |
| REST API and dashboard | `backend/`, `frontend/` |

## Architecture

```text
Critical-infrastructure sites
        |
        v
Local data buffer -> preprocessing -> feature selection
        |
        +--> local LSTM-VAE training -- model updates --> Federated aggregator
        |                                                   |
        +<-------------------- global model ---------------+
        |
        v
Anomaly score and calibrated threshold
        |
        v
SHAP feature attributions -> DRL state -> defence action
                                      |
                                      v
                  PASS / RATE_LIMIT / BLOCK_IP / ISOLATE_SUBNET / REAUTHENTICATE
```

### End-to-end data flow

1. Each site loads and preprocesses its own network or industrial-control data.
2. Features are selected using variance and mutual-information criteria.
3. Local LSTM-VAE models learn normal behaviour; reconstruction error provides an anomaly score.
4. Client models are combined with federated averaging. Optional DP-SGD noise protects updates.
5. The decision threshold is calibrated on validation data using Youden's $J$ statistic.
6. SHAP values identify the features driving each alert.
7. The DRL agent receives anomaly and explanation features and selects a mitigation action.

## Implemented Capabilities

- Synthetic and CICIDS2017 data loading, preprocessing, and feature engineering.
- IID and Dirichlet non-IID client partitioning.
- Federated LSTM-VAE training with Flower/FedAvg simulation.
- Optional differential privacy accounting and gradient noise.
- SHAP-based feature attribution and an explanation-to-policy state bridge.
- Gymnasium cyber-defence environment with DQN and PPO agents.
- Baseline comparisons, ablation studies, leakage audits, bootstrap confidence intervals, and leave-one-attack-family-out evaluation.
- FastAPI endpoints for detection, metrics, and federated status.
- React/Vite dashboard for interactive inspection of the platform.

## Reported Paper Results

These values are the results reported in the IEEE paper and are included for reference. They are not automatically reproduced by every default repository command.

### CICIDS2017

| Model | Accuracy | Precision | Recall | F1 | FPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Signature-IDS | 84.2 | 82.5 | 80.1 | 81.3 | 12.4 |
| Centralized GAN | 92.8 | 91.4 | 90.2 | 90.8 | 7.1 |
| FedAvg-IDS | 94.1 | 93.5 | 92.8 | 93.1 | 5.9 |
| FGI (proposed) | **96.4** | **95.8** | **96.0** | **95.9** | **4.8** |

### SWaT and WADI

| Model | Dataset | Precision | Recall | F1 | TaPR-Rec. |
| --- | --- | ---: | ---: | ---: | ---: |
| LSTM-VAE | SWaT | 0.941 | 0.915 | 0.928 | 0.908 |
| LSTM-VAE | WADI | 0.902 | 0.887 | 0.894 | 0.875 |
| FedAvg-MLP | SWaT | 0.823 | 0.754 | 0.787 | 0.740 |
| FedAvg-MLP | WADI | 0.795 | 0.711 | 0.751 | 0.699 |
| FGI-XAD (proposed) | SWaT | **0.935** | **0.918** | **0.926** | **0.912** |
| FGI-XAD (proposed) | WADI | **0.896** | **0.891** | **0.893** | **0.880** |

### Explainability comparison

| Method | Accuracy | FPR | Fidelity |
| --- | ---: | ---: | ---: |
| Centralized AI | 94.1 | 5.2 | 65.3 |
| FL without generative model | 89.7 | 7.8 | 68.9 |
| FL + XAI | 90.5 | 6.3 | 82.4 |
| FGI (proposed) | **92.3** | **3.5** | **87.5** |

## Independent Repository Validation

The checked-in validation artifact at [`results/metrics/rigorous_validation_results.json`](results/metrics/rigorous_validation_results.json) records an independent synthetic-data evaluation:

- Five-seed F1: **0.9932 +/- 0.0083**, with a 95% bootstrap interval of **[0.9864, 1.0000]**.
- Five-seed ROC-AUC: **1.0000**.
- Leave-one-attack-family-out mean F1: **0.9900 +/- 0.0173** across PortScan, DoS/DDoS, Botnet, and Infiltration rotations.
- Data audit: no duplicate rows, no train/test row overlap, training-only scaler fitting, and test-isolated threshold calibration.
- DRL stress tests compare a rule-based policy, DQN, and PPO over threat densities from 10% to 90%.

These results validate the repository's synthetic and controlled experiments; they should not be interpreted as a new reproduction of the paper's physical ICS deployment claims. Real SWaT, WADI, and CICIDS2017 experiments require the corresponding datasets and their licensing or access conditions.

## Datasets and Experimental Ingestion

### 1. CICIDS2017 (Network Intrusion Benchmark)

The primary network intrusion benchmark for reproducing the paper's 96.4% F1 and 4.8% FPR claims is the official **CICIDS2017** dataset from the **Canadian Institute for Cybersecurity (University of New Brunswick)**.

- **Official UNB Dataset Page:** [CICIDS2017 — Canadian Institute for Cybersecurity, UNB](https://www.unb.ca/cic/datasets/ids-2017.html)
- **Target Archive:** `MachineLearningCSV.zip`
- **Official UNB MD5 Checksum:** `4f83860afbf29cac8163854095bf6cf7`
- **Target Extraction Directory:** `data/raw/cicids2017/`

#### UNB Dataset Citation
```bibtex
@inproceedings{sharafaldin2018toward,
  title={Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization},
  author={Sharafaldin, Iman and Lashkari, Arash Habibi and Ghorbani, Ali A.},
  booktitle={Proceedings of the 4th International Conference on Information Systems Security and Privacy (ICISSP)},
  pages={108--116},
  year={2018}
}
```

### 2. SWaT & WADI (Industrial Control System Testbeds)

- **Secure Water Treatment (SWaT)** and **Water Distribution (WADI)** datasets originate from the **iTrust Centre for Research in Cyber Security** at Singapore University of Technology and Design (SUTD).
- **Access Protocol:** Requires an academic or industrial data access agreement submitted to iTrust ([iTrust Dataset Request](https://itrust.sutd.edu.sg/itrust-labs_datasets/)).
- **Target Directories:** `data/raw/SWaT/` and `data/raw/WADI/`.


## Installation

The supported runtime is **Python 3.11**.

## Repository Layout

```text
FGI-XAD/
├── backend/                 FastAPI research API
├── configs/                 YAML experiment configuration
├── data/                    Raw, processed, and partitioned datasets
├── docs/                    Research validity and methodology notes
├── experiments/             Reproducible experiment entry points
├── frontend/                React/Vite dashboard
├── results/                 Metrics, plots, checkpoints, and explanations
├── src/
│   ├── data/                Loading, preprocessing, features, partitioning
│   ├── models/              LSTM-VAE and baseline models
│   ├── federated/           Client, server, and simulation code
│   ├── privacy/             Differential privacy utilities
│   ├── xai/                 SHAP explanations and DRL state features
│   ├── drl/                 Environment and response agents
│   └── evaluation/          Metrics, ablation, and validation
└── tests/                   Unit and integration tests
```

## Research Scope and Limitations

This is a research platform and evaluation scaffold, not a drop-in production controller for safety-critical infrastructure. The current implementation uses simulation and synthetic data for several validation paths. Before operational use, it would require site-specific data governance, secure aggregation, authenticated model distribution, adversarial and poisoning-resilient aggregation, human approval policies, fail-safe controls, and testing in a representative ICS testbed.

The paper identifies future work in blockchain-assisted trust, real-time physical deployment, multimodal data fusion, advanced DRL policies such as PPO/SAC, adversarial robustness, cross-sector threat intelligence, adaptive privacy, quantum-resilient cryptography, and additional generative models.

## License

The project is distributed under the MIT license declared in `pyproject.toml`. Dataset access, dataset licenses, and the IEEE paper remain subject to their respective owners and terms.
