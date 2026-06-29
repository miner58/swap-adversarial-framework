# A Swap-Adversarial Framework for Improving Domain Generalization in Electrocorticography-Based Parkinson's Disease Classification

This repository provides the model and augmentation code for the Swap-Adversarial Framework (SAF), which combines inter-subject balanced channel swap (ISBCS) with domain-adversarial learning (DAL).

## Included Code

- `src/models`: EEGNet backbone and domain-adversarial model
- `src/models/components`: temporal, spatial, and separable feature extraction layers
- `src/data/augmentation`: class-consistent channel swapping across subjects (ISBCS)
- `src/utils/domain_adaptation`: gradient reversal layer for domain-adversarial learning
