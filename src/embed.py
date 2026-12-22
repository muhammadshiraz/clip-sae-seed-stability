"""Compute CLIP ViT-B/32 image embeddings for CIFAR-100 plus class-prompt text embeddings."""
import argparse
from pathlib import Path

import numpy as np
import open_clip
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR100


@torch.no_grad()
def embed_split(model, preprocess, root, train, device, bs):
    ds = CIFAR100(root=root, train=train, download=True, transform=preprocess)
    dl = DataLoader(ds, batch_size=bs, num_workers=2)
    feats, labels = [], []
    for x, y in dl:
        f = model.encode_image(x.to(device)).float()
        feats.append(f.cpu())
        labels.append(y)
    return torch.cat(feats).numpy(), torch.cat(labels).numpy(), ds.classes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="embeddings")
    p.add_argument("--bs", type=int, default=256)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    model = model.to(device).eval()
    tok = open_clip.get_tokenizer("ViT-B-32")
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    for name, train in [("train", True), ("test", False)]:
        X, y, classes = embed_split(model, preprocess, a.data, train, device, a.bs)
        np.save(out / f"{name}_X.npy", X)
        np.save(out / f"{name}_y.npy", y)
        print(name, X.shape)

    with torch.no_grad():
        t = tok([f"a photo of a {c.replace('_', ' ')}" for c in classes]).to(device)
        T = model.encode_text(t).float().cpu().numpy()
    np.save(out / "text_T.npy", T)
    (out / "classes.txt").write_text("\n".join(classes))


if __name__ == "__main__":
    main()
