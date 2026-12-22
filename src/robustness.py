"""Seed stability in detail: chance level, thresholds, activation frequency, mean matched cosine.

Every pair of seeds is compared. TopK runs use their own k, Matryoshka runs are evaluated at each k.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from analyze import decoder

THR = (0.5, 0.7, 0.8, 0.9)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results")
    a = p.parse_args()
    m = Path(a.out) / "models"
    rows = []
    for g in sorted({f.stem.rsplit("_s", 1)[0] for f in m.glob("*.pt")}):
        tags = sorted(f.stem for f in m.glob(f"{g}_s*.pt"))
        D = {t: decoder(m / f"{t}.pt") for t in tags}
        ks = sorted(int(f.stem.split("_freq_k")[1]) for f in m.glob(f"{tags[0]}_freq_k*.npy"))
        hung = []
        for t1, t2 in itertools.combinations(tags, 2):
            S = (D[t1] @ D[t2].T).numpy()
            r, c = linear_sum_assignment(-S)
            hung.append(float(S[r, c].mean()))
        gen = torch.Generator().manual_seed(0)
        R = [torch.nn.functional.normalize(torch.randn(*D[tags[0]].shape, generator=gen), dim=1) for _ in range(2)]
        chance = float((R[0] @ R[1].T).max(1).values.median())
        for k in ks:
            cos, fr, top = [], [], []
            for t1, t2 in itertools.combinations(tags, 2):
                f1, f2 = (np.load(m / f"{t}_freq_k{k}.npy") for t in (t1, t2))
                c = (D[t1][f1 > 0] @ D[t2][f2 > 0].T).max(1).values.numpy()
                f = f1[f1 > 0]
                cos.append(c), fr.append(f)
                top.append(float((c[np.argsort(-f)[: len(f) // 10]] > 0.9).mean()))
            c, f = np.concatenate(cos), np.concatenate(fr)
            row = {
                "group": g.split("_k")[0], "k": k,
                "stable_frac_by_threshold": {str(t): round(float((c > t).mean()), 4) for t in THR},
                "stable_frac_per_seed_pair": [round(float((x > 0.9).mean()), 4) for x in cos],
                "stable_frac_top10pct_by_frequency": round(float(np.mean(top)), 4),
                "share_of_activations_from_stable": round(float(f[c > 0.9].sum() / f.sum()), 4),
                "median_max_cos": round(float(np.median(c)), 4),
                "chance_median_max_cos": round(chance, 4),
                "mean_hungarian_cos_all_latents": round(float(np.mean(hung)), 4),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    (Path(a.out) / "robustness.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
