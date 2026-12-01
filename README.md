# Attention-Based Multiple Instance Learning: ABMIL vs. Gated ABMIL

## Overview

This project implements and compares standard Attention-Based Multiple Instance Learning (ABMIL) and Gated ABMIL using PyTorch and a simplified MNIST-based MIL dataset.

The central question is whether the increased expressiveness of the gated attention mechanism translates into improved bag-level classification accuracy.

## Dataset

The experiment uses MNIST in a Multiple Instance Learning setting.

- Each bag contains multiple digit images.
- A bag is labelled positive if it contains at least one digit 9.
- Otherwise, the bag is labelled negative.

The dataset contains 800 training bags and 200 testing bags.

## Methodology

Both models use a convolutional neural network for instance-level feature extraction, followed by an attention mechanism and a bag-level classifier.

The main architectural difference is in the attention mechanism:

- **Standard ABMIL:** Uses a Tanh transformation to calculate attention scores.
- **Gated ABMIL:** Combines Tanh and Sigmoid transformations through element-wise multiplication before calculating attention scores.

The gated mechanism introduces additional flexibiity in how instance features contribute to attention scores.

Both models were trained for 20 epochs using the Adam optimizer, a learning rate of 0.0005 and weight decay of 0.0001.

Performance was evaluated across five random seeds using test loss and classification accuracy.

## Experimental Results

### Test Accuracy

| Seed | Standard ABMIL | Gated ABMIL |
|---|---:|---:|
| 42 | 96.0% | 96.5% |
| 123 | 97.5% | 98.5% |
| 7 | 96.5% | 97.5% |
| 21 | 98.0% | 97.0% |
| 100 | 97.0% | 97.5% |
| **Mean** | **97.00%** | **97.40%** |
| **Std. Dev.** | **0.79 pp** | **0.74 pp** |

### Test Loss

| Seed | Standard ABMIL | Gated ABMIL |
|---|---:|---:|
| 42 | 0.1039 | 0.0902 |
| 123 | 0.1579 | 0.0967 |
| 7 | 0.1305 | 0.0995 |
| 21 | 0.1424 | 0.0975 |
| 100 | 0.1956 | 0.0703 |

### Discussion

Gated ABMIL achieved a slightly higher mean test accuracy of 97.40%, compared to 97.00% for standard ABMIL.

It also achieved higher accuracy in four out of the five experimental runs. Both models showed relatively consistent performance, with standard deviations below one percentage point.

Within this experimental setup, the results favour Gated ABMIL, although the observed difference is smal and does not establish that gated attention is  superior.

## Limitations

- MNIST is a simplified dataset and does not represent the complexity of whole slide images in computational pathology.
- The experiment focuses on binary bag-level classification.
- Only five random seeds were evaluated.
- Full execution histories for all five runs were not retained. The notebooks contain the implementation and execution history for seed 100; the remaining seed results are recorded in the comparison tables above.

## Repository Structure

```text
ABMIL-and-Gated-ABMIL/
│
├── README.md
│
└── notebooks/
    ├── ABMIL.ipynb
    └── Gated_ABMIL.ipynb
```

## References

Ilse, M., Tomczak, J. M., & Welling, M. (2018). *Attention-based Deep Multiple Instance Learning.*

[Original paper](https://arxiv.org/abs/1802.04712)
