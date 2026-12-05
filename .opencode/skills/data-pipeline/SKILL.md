---
name: data-pipeline
description: Use for problem definition, Edge-IIoTset loading, EDA and preprocessing.
---
- Define the task (binary or multiclass), classes and success metrics in docs/DATA.md.
- Check missing values, duplicates, class balance and data types.
- Review identifier-like columns (timestamps, IP addresses, ports, raw payloads) for leakage.
- Remove duplicates, split (stratified) into train/validation/test, then fit transforms on train only.
- Resample or weight classes on train only.
- Document how tabular rows are shaped into CNN-GRU input.
