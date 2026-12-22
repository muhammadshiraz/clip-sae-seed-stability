"""Run the whole experiment: python run_all.py

Safe to stop and rerun: finished embeddings and finished models are reused.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(script, *args):
    print(f"\n=== {script} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, str(ROOT / "src" / script), *args], cwd=ROOT, check=True)


if (ROOT / "embeddings" / "text_T.npy").exists():
    print("Embeddings already computed, skipping.")
else:
    run("embed.py", "--data", "data", "--out", "embeddings")
run("train.py", "--emb", "embeddings", "--out", "results", "--epochs", "150")
run("analyze.py", "--emb", "embeddings", "--out", "results", "--k", "32")
run("analyze.py", "--emb", "embeddings", "--out", "results", "--k", "32", "--hungarian")
print("\nDone. See the results folder.")
