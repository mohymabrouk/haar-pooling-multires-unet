# Pooling as Haar Projection in U-Net‑Style Multi‑Resolution Networks

## Authors
Mabrouk Mohy, Achour Malik  
Sorbonne Université

## Overview
This technical report provides a signal‑processing‑grounded investigation of pooling operations in encoder–decoder neural networks. We demonstrate that average pooling with stride two is mathematically equivalent (up to normalization) to projection onto the low‑frequency subspace of the Haar wavelet transform. This equivalence frames pooling not as an ad‑heuristic downsampling step, but as a structured frequency‑selective operation that systematically retains coarse signal components while discarding high‑frequency detail.

Building on this interpretation, we analyze how additive Gaussian noise redistributes energy across Haar subbands, showing that noise rapidly populates high‑frequency bands while structured signal energy remains concentrated in the low‑frequency component. This observation provides a concrete frequency‑domain explanation for the robustness of multi‑resolution architectures.

We then conduct a controlled architectural comparison between a Residual U‑Net with a learned encoder and a Multi‑Resolution Network (Multi‑ResNet) in which the encoder is replaced by a fixed, non‑learned multi‑resolution projection. On a synthetic segmentation benchmark with near‑saturated performance, both architectures achieve essentially identical test Dice scores, suggesting that explicit multi‑resolution structure combined with skip‑based fusion can substitute for a learned encoder in this controlled regime.

Extensive ablations and diagnostics—including skip‑connection removal, projection‑basis substitution, overfitting checks, gradient‑flow analysis, and feature‑correlation measurements—reveal that skip connections are structurally indispensable when using fixed encoders, and that performance parity does not imply representational equivalence.

## Key Findings
1. **Pooling as Haar Projection**: Average pooling with stride two is exactly proportional (up to a scalar factor) to the Haar low‑frequency (LL) coefficients. This equivalence is exact under orthonormal Haar conventions and remains extremely tight under scale‑invariant least‑squares alignment.

2. **Noise Redistributes to High Frequencies**: Additive Gaussian noise preferentially populates high‑frequency Haar subbands (LH, HL, HH), while structured signal energy remains concentrated in the low‑frequency (LL) component. This provides a principled frequency‑domain rationale for multi‑scale processing in noisy settings.

3. **Fixed Projectors Can Match Learned Encoders**: In a controlled synthetic segmentation task, a Multi‑ResNet with a fixed multi‑resolution projector achieves performance indistinguishable from a learned‑encoder Residual U‑Net, despite differing inductive biases and parameter allocation.

4. **Skip Connections Are Structurally Essential**: Removing skip connections causes catastrophic performance degradation in the Multi‑ResNet but only mild degradation in the U‑Net. This confirms that skip connections act as indispensable information‑bypass channels when irreversible low‑frequency projections are used.

5. **Basis Choice Matters Less Than Multi‑Resolution Structure**: Within the studied benchmark, performance is largely insensitive to the specific choice of low‑pass projection basis (Haar vs. average pooling) provided a multi‑resolution pyramid is retained.

## Report Structure
The report is organized into six main sections:

1. **Introduction**: Motivates the study and outlines the research questions.
2. **Mathematical Background**: Formalizes the Haar wavelet transform, average pooling as linear operators, and their equivalence up to scaling.
3. **Wavelet and Frequency Results**: Empirical validation of the pooling–Haar equivalence and analysis of energy redistribution under noise.
4. **Architectural Comparison**: Controlled comparison between a Residual U‑Net and a Multi‑ResNet, including training dynamics and parameter allocation.
5. **Ablation Studies and Diagnostics**: Targeted removal of architectural components (skips, projection basis) and diagnostic tests to establish mechanistic understanding.
6. **Discussion and Conclusion**: Synthesis of findings, limitations, and implications for architectural design.

## Accompanying Code
The experimental work is organized into three Jupyter notebooks:

1. **Notebook 1: Wavelet Intuition and Experimental Validation**  
   Implements forward/inverse Haar transforms, validates the pooling–Haar equivalence, and analyzes noise‑induced energy redistribution.

2. **Notebook 2: Controlled U‑Net vs. Multi‑ResNet Comparison**  
   Implements and trains both architectures under matched conditions, reporting performance metrics and training dynamics.

3. **Notebook 3: Ablations and Diagnostics**  
   Performs skip‑connection removal, projection‑basis substitution, overfitting checks, gradient‑flow analysis, and feature‑correlation measurements.

## Dependencies
The code requires standard Python scientific and deep‑learning libraries:
- NumPy
- PyTorch (with CUDA if available)
- Matplotlib
- scikit‑image (for image utilities)
- Jupyter

## How to Use
1. Clone the repository.
2. Install the required dependencies (see `requirements.txt` or environment.yml if provided).
3. Run the notebooks in order (1 → 2 → 3) to reproduce the experiments.
4. Refer to the LaTeX report for detailed mathematical background and interpretation.