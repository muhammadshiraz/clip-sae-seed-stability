# Seed stability of sparse-autoencoder concepts in CLIP

A small-scale reproduction and extension of *Interpreting CLIP with Hierarchical Sparse Autoencoders* (Zaigrajew, Baniecki & Biecek, ICML 2025, [arXiv:2502.20578](https://arxiv.org/abs/2502.20578)).

**Question:** the paper (Appendix H) reports the *average* seed stability of SAE dictionaries. Which individual latents come back when only the random seed changes, and does this differ between a Matryoshka (nested-k) SAE and a TopK SAE at the same k?

## Results

CLIP ViT-B/32 embeddings of CIFAR-100, three seeds, k = 32. "Recovered" means that the best cross-seed decoder cosine is above 0.9.

| | TopK, n = 4096 | MSAE, n = 4096 | TopK, n = 1024 | MSAE, n = 1024 |
|---|---|---|---|---|
| FVU (lower is better) | 0.191 | **0.163** | 0.172 | **0.161** |
| Latents recovered | 1.8% | **4.3%** | 13.4% | **23.6%** |
| Recovered, among the 10% most used | 13.6% | **33.0%** | 42.8% | **54.9%** |
| Mean matched cosine | **0.420** | 0.383 | 0.582 | **0.614** |

Most latents are not recovered in either method. The recovered ones are mostly the frequently used ones, and dictionary size matters more than the choice of method.

![Stability](results/fig2_stability.png)

## Rerun everything

Needs Python 3.11 and about 6 GB of free disk space. An NVIDIA GPU is recommended (tested on 4 GB).

Windows (PowerShell), from this folder:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run_all.py
```

Linux: use `python3.11 -m venv .venv` and `.venv/bin/python` in place of `.venv\Scripts\python`.
Without an NVIDIA GPU, leave out `--index-url ...`; it runs on the CPU, but much more slowly.

On Windows, keep the project in a short path such as `C:\work\clip-sae`. In a deeply nested folder PyTorch fails to load with `WinError 206: The filename or extension is too long`.

`run_all.py` can be stopped and started again: it reuses finished embeddings and models. To train from scratch, delete the `results` folder.

Add `--control` to `run_all.py` to also run the smaller dictionary (n = 1024).

## Pipeline

| Step | Script | Output |
|---|---|---|
| CLIP ViT-B/32 embeddings of CIFAR-100 | `src/embed.py` | `embeddings/` |
| Train TopK (k = 16, 32, 64) and Matryoshka SAEs, 3 seeds each | `src/train.py` | `results/metrics.json`, `results/models/` |
| First stability analysis, with max-cosine and Hungarian matching | `src/analyze.py` | `results/stability*.json` |
| Stability by threshold and frequency, chance level | `src/robustness.py` | `results/robustness.json` |
| Report figures | `src/figures.py` | `results/fig1_reconstruction.png`, `results/fig2_stability.png` |

`results_e20/` keeps an earlier 20-epoch run that was undertrained (see the report). It is not used for any conclusion.

## Differences from the authors' implementation

Compared with the paper and [WolodjaZ/MSAE](https://github.com/WolodjaZ/MSAE):

- **Data:** 50k CIFAR-100 images and ViT-B/32, instead of CC3M with ViT-L/14 and ViT-B/16.
- **Nested k:** 16, 32, 64, 128 with uniform weights. The authors' default code starts at k = 64.
- **Optimiser:** Adam, learning rate 1e-3, batch 1024. The authors use AdamW at 1e-4 (MSAE) or 5e-4 (TopK), batch 4096, learning-rate decay, gradient clipping and decoder-gradient projection.
- **Input scaling:** each centred embedding is scaled to unit norm, instead of one scale for the whole dataset. The pre-encoder bias starts at the median, not at zero.

## Use of AI

The code was written, and the experiments were set up and analysed, with extensive help from Claude (an AI assistant).
