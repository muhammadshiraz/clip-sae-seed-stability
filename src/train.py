"""Train TopK / Matryoshka SAEs on CLIP embeddings over several seeds and evaluate them."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sae import MatryoshkaSAE, TopKSAE


def load(emb):
    e = Path(emb)
    Xtr, Xte = np.load(e / "train_X.npy"), np.load(e / "test_X.npy")
    mu = Xtr.mean(0, keepdims=True)
    prep = lambda X: F.normalize(torch.tensor(X - mu, dtype=torch.float32), dim=-1)
    T = torch.tensor(np.load(e / "text_T.npy"), dtype=torch.float32)
    # keep per-sample norms of the centred test vectors so reconstructions can be mapped back
    te_norm = torch.tensor(np.linalg.norm(Xte - mu, axis=1, keepdims=True), dtype=torch.float32)
    back = {"mu": torch.tensor(mu, dtype=torch.float32), "norm": te_norm}
    return prep(Xtr), prep(Xte), torch.tensor(np.load(e / "test_y.npy")), T, back


def zero_shot_acc(X_unit, back, T, y):
    """Zero-shot accuracy after undoing centring/normalisation (original CLIP space)."""
    img = F.normalize(X_unit * back["norm"] + back["mu"], dim=-1)
    txt = F.normalize(T, dim=-1)
    return (img @ txt.T).argmax(-1).eq(y).float().mean().item()


@torch.no_grad()
def evaluate(sae, X, k, back, T, y, device):
    X = X.to(device)
    xh, z = sae(X, k)
    fvu = ((X - xh) ** 2).sum() / ((X - X.mean(0)) ** 2).sum()
    cos = F.cosine_similarity(X, xh).mean()
    freq = (z > 0).float().mean(0)
    return {
        "k": k,
        "fvu": fvu.item(),
        "cos": cos.item(),
        "dead_frac": (freq == 0).float().mean().item(),
        "zs_acc_recon": zero_shot_acc(xh.cpu(), back, T, y),
    }, freq.cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--emb", default="embeddings")
    p.add_argument("--out", default="results")
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--bs", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--ks", type=int, nargs="+", default=[16, 32, 64])
    p.add_argument("--only", nargs="+", help="train only these groups, e.g. topk_k32 msae")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    Xtr, Xte, yte, T, back = load(a.emb)
    Xtr = Xtr.to(device)  # 100 MB, avoids a CPU-to-GPU copy at every step
    out = Path(a.out)
    (out / "models").mkdir(parents=True, exist_ok=True)
    # finished models are reused on a rerun, but only if they were trained with the same settings
    cfg = {"n": a.n, "epochs": a.epochs, "bs": a.bs, "lr": a.lr, "ks": a.ks}
    cfg_file = out / "models" / "config.json"
    if cfg_file.exists():
        if json.loads(cfg_file.read_text()) != cfg:
            raise SystemExit(f"{out} holds models trained with other settings; use a new --out folder")
    elif any((out / "models").glob("*.pt")):
        raise SystemExit(f"{out} holds models with unknown settings; use a new --out folder")
    cfg_file.write_text(json.dumps(cfg))
    metrics = [{"method": "original", "zs_acc": zero_shot_acc(Xte, back, T, yte)}]
    print(metrics[0])

    configs = [("topk", k) for k in a.ks] + [("msae", None)]
    if a.only:
        configs = [(m, k) for m, k in configs if (f"{m}_k{k}" if k else m) in a.only]
    for method, k in configs:
        for seed in a.seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            d = Xtr.shape[1]
            sae = (TopKSAE(d, a.n, k) if method == "topk" else MatryoshkaSAE(d, a.n, ks=tuple(a.ks) + (2 * max(a.ks),))).to(device)
            init = sae.dec.weight.detach().clone()
            tag = f"{method}_k{k}_s{seed}" if k else f"{method}_s{seed}"
            ckpt = out / "models" / f"{tag}.pt"
            cached = ckpt.exists()
            if cached:
                print(f"{tag}: reusing finished model", flush=True)
                sae.load_state_dict(torch.load(ckpt, map_location=device))
            else:
                print(f"{tag}: training", flush=True)
            with torch.no_grad():
                if not cached:
                    sae.b_pre.copy_(Xtr.median(0).values)
            opt = torch.optim.Adam(sae.parameters(), lr=a.lr)
            g = torch.Generator().manual_seed(seed)
            for ep in range(0 if cached else a.epochs):
                perm = torch.randperm(len(Xtr), generator=g).to(device)
                for i in range(0, len(Xtr), a.bs):
                    xb = Xtr[perm[i:i + a.bs]]
                    loss = sae.loss(xb)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    sae.normalize_decoder()
            if not cached:
                tmp = ckpt.with_suffix(".tmp")  # write then rename, so an interrupted save is never reused
                torch.save(sae.state_dict(), tmp)
                tmp.replace(ckpt)
            # near 1 means the decoder barely left its random start, i.e. undertrained
            cos_init = F.cosine_similarity(init, sae.dec.weight.detach(), dim=0).median().item()
            for ek in ([k] if k else a.ks):
                m, freq = evaluate(sae, Xte, ek, back, T, yte, device)
                m.update(method=method, seed=seed, tag=tag, median_cos_to_init=cos_init)
                metrics.append(m)
                np.save(out / "models" / f"{tag}_freq_k{ek}.npy", freq)
                print(m, flush=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
