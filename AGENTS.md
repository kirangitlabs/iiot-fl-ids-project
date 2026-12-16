# SecureNet-IIoT
Privacy-preserving federated intrusion detection for simulated Industrial IoT using a lightweight CNN-GRU.

## Stack
Python, TensorFlow/Keras, Flower (FedProx via `flwr.server.strategy.FedProx`; `federated.proximal_mu: 0.0` reduces it to exact FedAvg), Pandas, NumPy, Scikit-learn, SHAP, Streamlit, Pytest. Dataset: Edge-IIoTset.

## Status
Unknown until audited. The description above is the goal, not proof that it is built.

## Structure and commands
Fill in from the real repository after /audit. Never guess.

## Rules
- Read only files needed for the task. Never load whole datasets, model weights, logs or virtual environments.
- Inspect data with small samples (nrows) or summaries.
- Make small changes. Do not rewrite working code. Do not delete files or data without asking.
- Never invent metrics or results. Report only what a command actually produced.
- Fit encoders, scalers, feature selection and resampling on training data only.
- Fix random seeds and keep settings in a config file.
- After a change, run the related tests, then update docs/STATUS.md.

## Read only when needed
- docs/STATUS.md: what works, what is broken, next step
- docs/AUDIT.md: full audit findings
- docs/ARCHITECTURE.md: modules and data flow
