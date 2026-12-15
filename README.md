# IIoT Federated Intrusion Detection System (CNN-GRU)

Privacy preserving federated intrusion detection for simulated Industrial IoT, using a CNN-GRU architecture, Flower federated learning simulation and SHAP explainability.

This is a final year project. The core pipeline is implemented. Full project documentation lives in the project-docs folder.

## Repository layout

- src/preprocessing: dataset loading, encoding and normalization
- src/partitioning: non IID data partitioning for federation
- src/models: the CNN-GRU model definition
- src/centralized: centralized baseline training
- src/federated: Flower client and server applications
- src/evaluation: metrics and centralized versus federated comparison
- src/explainability: SHAP utilities
- src/utils: configuration loading, data IO, logging and seeding
- experiments: runnable pipeline scripts
- dashboard: Streamlit dashboard
- configs: project configuration files
- project-docs: design specification, compliance audit and phase documents

## Requirements

- Python 3.10
- See requirements.txt for pinned dependencies

For Google Colab, see requirements_colab.txt. It is an alternative Python 3.12 dependency set and does not replace requirements.txt.

## Run order

1. experiments/run_preprocessing.py
2. experiments/run_centralized.py
3. experiments/run_federated.py
4. experiments/run_evaluation.py
5. experiments/run_explainability.py
6. streamlit run dashboard/app.py

## Documentation

- project-docs/SDS.md: software design specification
- project-docs/AI_Coding_Contract.md: implementation contract
- project-docs/COMPLIANCE_AUDIT.md: compliance audit
- project-docs/Phase_Implementation_Prompts.md: phase implementation plan
