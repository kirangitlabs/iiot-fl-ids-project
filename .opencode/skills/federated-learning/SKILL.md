---
name: federated-learning
description: Use for Flower, FedProx, client partitioning and aggregation.
---
- Check the installed Flower version before using its API.
- The FedProx strategy only sends proximal_mu. Verify the Keras client adds the proximal term to its loss.
- Test IID and non-IID client splits.
- Compare centralized, FedAvg and FedProx on the same test set.
- Check whether preprocessing statistics require pooled raw data, and report it.
- Keeping data local does not by itself guarantee privacy; list this limitation unless secure aggregation or differential privacy is implemented.
