# Gendered Pronoun Resolution on the GAP Dataset

This project was developed by ITMO University Master's students from group M4145: Polina Derevitskaia and Maria Guseva.

This repository contains the code for resolving gendered ambiguous pronouns (Gendered Pronoun Resolution) on the **GAP** corpus. The task is framed as a three-class classification problem: determine whether a target pronoun refers to candidate **A**, candidate **B**, or **Neither**.
https://www.kaggle.com/competitions/gendered-pronoun-resolution/overview

## Key Features

*   **Model:** Fine-tuning of the pre-trained `microsoft/deberta-v3-large` model (trained in `float32` mode to prevent `NaN` gradient issues often encountered under mixed precision).
*   **Entity Markers:** Insertion of special tokens `[P]`, `[A]`, and `[B]` directly before the pronoun and candidate names in the raw text to ensure precise localization of their hidden state representations.
*   **Interaction Features:** Concatenation of the hidden states $h_A$, $h_B$, $h_P$, their element-wise products ($h_A \odot h_P$, $h_B \odot h_P$), and the global mean-pooled context representation.
*   **Dynamic Augmentation:**
    *   *Name Anonymization (*p* = 0.5):* Replacing the original candidate names with random, gender-neutral placeholder names.
    *   *Name Swapping (*p* = 0.5):* Randomly swapping the candidate positions in the text along with their corresponding targets to mitigate positional bias.
*   **Overfitting Regularization:**
    *   **Multi-Sample Dropout:** Utilizing an ensemble of 5 parallel dropout layers with rates $p \in \{0.1, 0.2, 0.3, 0.4, 0.5\}$ and averaging their output logits.
    *   **EMA (Exponential Moving Average):** Accumulating smoothed model weights during training with a decay rate of $0.99$.
    *   **Label Smoothing:** Applying label smoothing with a coefficient of $0.05$.
*   **Validation:** Stratified 5-Fold Cross-Validation.

## Requirements

To run the code, the following libraries are required:

```bash
pip install -U "transformers>=4.44" sentencepiece scikit-learn 
```

## Results

Based on the 5-fold cross-validation, the model achieves the following multi-class cross-entropy (Log Loss) scores:

*   **CV (Out-of-Fold) Log Loss:** `0.2803`
*   **GAP Test Log Loss:** `0.2359`

## Open the project notebook in Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1acpJPFLIPPoYr4mI-5WLhH6H_uLOSL1Q?usp=sharing)
