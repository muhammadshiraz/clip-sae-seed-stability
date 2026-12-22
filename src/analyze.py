"""Cross-seed stability of SAE dictionaries + figures."""
import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def decoder(path):
    W = torch.load(path, map_location="cpu")["dec.weight"]  # (d, n)
    return F.normalize(W, dim=0).T  # (n, d) unit rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--emb", default="embeddings")
    p.add_argument("--out", default="results")
    p.add_argument("--k", type=int, default=32, help="k used to define live latents / frequency")
    p.add_argument("--thr", type=float, default=0.9)
    p.add_argument("--hungarian", action="store_true")
    a = p.parse_args()
    out, mdir = Path(a.out), Path(a.out) / "models"
    sfx = "_hungarian" if a.hungarian else ""

    T = F.normalize(torch.tensor(np.load(Path(a.emb) / "text_T.npy")), dim=-1)
    classes = (Path(a.emb) / "classes.txt").read_text().split("\n")

    groups = defaultdict(list)  # method tag (without seed) -> list of seed tags
    for f in sorted(mdir.glob("*.pt")):
        groups[f.stem.rsplit("_s", 1)[0]].append(f.stem)

    rows, hist, scatter = [], {}, {}
    for g, tags in groups.items():
        cos_all, freq_all, same_name = [], [], []
        for t1, t2 in itertools.combinations(tags, 2):
            D1, D2 = decoder(mdir / f"{t1}.pt"), decoder(mdir / f"{t2}.pt")
            # TopK runs use their own k; Matryoshka runs are evaluated at --k
            kk = int(g.split("_k")[1]) if "_k" in g else a.k
            f1 = np.load(mdir / f"{t1}_freq_k{kk}.npy")
            f2 = np.load(mdir / f"{t2}_freq_k{kk}.npy")
            live1, live2 = np.where(f1 > 0)[0], np.where(f2 > 0)[0]
            S = (D1[live1] @ D2[live2].T).numpy()
            if a.hungarian:
                r, c = linear_sum_assignment(-S)
                best, j = np.zeros(len(live1)), np.zeros(len(live1), int)
                best[r], j[r] = S[r, c], c
            else:
                best, j = S.max(1), S.argmax(1)
            # concept names (nearest class prompt) — crude, note this in the report
            n1 = (D1[live1] @ T.T).argmax(1).numpy()
            n2 = (D2[live2[j]] @ T.T).argmax(1).numpy()
            cos_all.append(best)
            freq_all.append(f1[live1])
            same_name.append(n1 == n2)
        if not cos_all:
            continue
        c, fr, sn = map(np.concatenate, (cos_all, freq_all, same_name))
        stable = c > a.thr
        rows.append({
            "group": g,
            "live_latents_mean": int(len(c) / len(cos_all)),
            "stable_frac": float(stable.mean()),
            "median_match_cos": float(np.median(c)),
            "same_name_frac_stable": float(sn[stable].mean()) if stable.any() else None,
            "same_name_frac_unstable": float(sn[~stable].mean()) if (~stable).any() else None,
        })
        hist[g], scatter[g] = c, (fr, c)
        print(rows[-1])

    (out / f"stability{sfx}.json").write_text(json.dumps(rows, indent=2))

    plt.figure(figsize=(5, 3.5))
    for g, c in hist.items():
        plt.hist(c, bins=50, histtype="step", density=True, label=g)
    plt.axvline(a.thr, ls="--", c="k")
    plt.xlabel("best cross-seed decoder cosine"); plt.ylabel("density"); plt.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(out / f"stability_hist{sfx}.png", dpi=200)

    plt.figure(figsize=(5, 3.5))
    for g, (fr, c) in scatter.items():
        plt.scatter(fr, c, s=2, alpha=0.3, label=g)
    plt.xscale("log"); plt.xlabel("activation frequency (test, k=%d)" % a.k)
    plt.ylabel("best cross-seed cosine"); plt.legend(fontsize=7, markerscale=5)
    plt.tight_layout(); plt.savefig(out / f"stability_vs_freq{sfx}.png", dpi=200)

    # Pareto figure from metrics.json
    M = json.loads((out / "metrics.json").read_text())
    orig = M[0]["zs_acc"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    for meth in ["topk", "msae"]:
        ks = sorted({m["k"] for m in M[1:] if m["method"] == meth})
        for i, key in enumerate(["fvu", "zs_acc_recon"]):
            mean = [np.mean([m[key] for m in M[1:] if m["method"] == meth and m["k"] == k]) for k in ks]
            std = [np.std([m[key] for m in M[1:] if m["method"] == meth and m["k"] == k]) for k in ks]
            ax[i].errorbar(ks, mean, yerr=std, marker="o", label=meth, capsize=3)
    ax[1].axhline(orig, ls="--", c="k", label="original embeddings")
    for i, lab in enumerate(["FVU (lower better)", "zero-shot acc from reconstruction"]):
        ax[i].set_xscale("log", base=2); ax[i].set_xlabel("k (L0)"); ax[i].set_ylabel(lab); ax[i].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(out / "pareto.png", dpi=200)


if __name__ == "__main__":
    main()
