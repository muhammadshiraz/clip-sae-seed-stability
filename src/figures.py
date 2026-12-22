"""Two figures for the report, from results/metrics.json and the saved models."""
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import decoder

OUT = Path("results")
STYLE = {"topk": ("TopK", "#2a6fbb", "o"), "msae": ("Matryoshka (MSAE)", "#d1610f", "s")}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

M = json.loads((OUT / "metrics.json").read_text())
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
for meth, (name, col, mk) in STYLE.items():
    for i, (key, scale) in enumerate([("fvu", 1), ("zs_acc_recon", 100)]):
        v = [[scale * m[key] for m in M[1:] if m["method"] == meth and m["k"] == k] for k in (16, 32, 64)]
        ax[i].errorbar([16, 32, 64], [np.mean(x) for x in v], yerr=[np.std(x, ddof=1) for x in v],
                       marker=mk, color=col, label=name, capsize=3)
ax[1].axhline(100 * M[0]["zs_acc"], ls="--", c="0.4", lw=1, label="original embeddings")
for i, lab in enumerate(["FVU (lower is better)", "zero-shot accuracy, %"]):
    ax[i].set_xscale("log", base=2)
    ax[i].set_xticks([16, 32, 64], ["16", "32", "64"])
    ax[i].set(xlabel="active latents k", ylabel=lab)
ax[0].legend(frameon=False, fontsize=8)
ax[1].legend(frameon=False, fontsize=8, loc="lower right")
plt.tight_layout()
plt.savefig(OUT / "fig1_reconstruction.png", dpi=220)

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
for g, meth in (("topk_k32", "topk"), ("msae", "msae")):
    name, col, mk = STYLE[meth]
    cos, dec = [], []
    for s1, s2 in itertools.combinations(range(3), 2):
        f1, f2 = (np.load(OUT / f"models/{g}_s{s}_freq_k32.npy") for s in (s1, s2))
        c = (decoder(OUT / f"models/{g}_s{s1}.pt")[f1 > 0] @ decoder(OUT / f"models/{g}_s{s2}.pt")[f2 > 0].T).max(1).values.numpy()
        cos.append(c)
        dec.append([100 * (c[b] > 0.9).mean() for b in np.array_split(np.argsort(f1[f1 > 0]), 10)])
    ax[0].hist(np.concatenate(cos), bins=np.linspace(0, 1, 51), histtype="step", density=True, color=col, lw=1.4, label=name)
    ax[1].errorbar(range(1, 11), np.mean(dec, 0), yerr=np.std(dec, 0, ddof=1), marker=mk, color=col, capsize=3, label=name)
ax[0].axvline(0.9, ls="--", c="0.4", lw=1)
ax[0].set(xlabel="best cross-seed decoder cosine", ylabel="density")
ax[1].set(xlabel="activation-frequency decile (10 = most used)", ylabel="latents with cosine > 0.9, %")
ax[1].set_xticks(range(1, 11))
ax[1].legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.savefig(OUT / "fig2_stability.png", dpi=220)
