---
name: deploy-monitor
description: Use for the Streamlit dashboard, Pytest tests and monitoring.
---
- Dashboard loads saved artifacts and never retrains on startup.
- Validate uploaded input and show clear errors.
- Test preprocessing, input shapes, a client round and prediction using tiny synthetic data.
- Document drift checks and when to retrain.
