# Seed stability of sparse-autoencoder concepts in CLIP

A small-scale reproduction and extension of *Interpreting CLIP with Hierarchical Sparse Autoencoders* (Zaigrajew, Baniecki & Biecek, ICML 2025, [arXiv:2502.20578](https://arxiv.org/abs/2502.20578)).

**Question:** do SAE concepts learned on CLIP embeddings reappear when the SAE is retrained with a different random seed? Is a Matryoshka (nested-k) SAE more stable than a plain TopK SAE?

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

## Pipeline

| Step | Script | Output |
|---|---|---|
| CLIP ViT-B/32 embeddings of CIFAR-100 (+ class text prompts) | `src/embed.py` | `embeddings/` |
| Train TopK (k = 16/32/64) and Matryoshka SAEs, 3 seeds each, n = 4096 | `src/train.py` | `results/metrics.json`, `results/models/` |
| Cross-seed decoder matching, concept naming, figures | `src/analyze.py` | `results/stability.json`, `results/*.png` |

## Differences from the paper

- Much smaller scale: CIFAR-100 instead of ImageNet/CC3M, ViT-B/32, n = 4096.
- `src/sae.py` is a simplified reimplementation. [List concrete differences from the authors' code here.]
- Concepts are named only by the nearest CIFAR-100 class prompt, which is a coarse vocabulary.

## Results

See `results/` and the report PDF. [Paste the headline table here once it has run.]
