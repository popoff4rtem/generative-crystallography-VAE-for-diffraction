"""Fetch the official research inputs with pinned revisions and content verification."""
import argparse
import hashlib
import os
from pathlib import Path
from urllib.request import Request, urlopen

HF = "https://huggingface.co/datasets/popoff4rtem/Diffraction-Dataset-For-Generative-Models/resolve/c0650b853d86ea47227fcd7c0e9596d2f557c500/datasets/"
LFS = "https://media.githubusercontent.com/media/popoff4rtem/generative-crystallography-VAE-for-diffraction/82535581e39dc0fc34785e4848ed81101f2ecf29/models/"
SOURCES = (
    (HF, "seg_maps_dataset.pkl", "0ad22ae3df7b52982db4fc5752d9f49777c4530c652c062c3170c1f2eac94234"),
    (LFS, "Conditional_ViT_VAE_bound_state_fine_tuned.pth", "73d9c5cef9fd3441687ccbc8fce933058653157cc39061d5c669efb1a73af1ab"),
    (LFS, "ResNet_18_classifier_diffractions.pth", "ef549acb7020e44fabb266d566516c25dea9fbaf03595e5127d8610dd51909d7"),
)


def fetch(root):
    root.mkdir(parents=True, exist_ok=True)
    for url, name, expected in SOURCES:
        dest = root / name
        if dest.exists():
            with dest.open("rb") as src:
                if hashlib.file_digest(src, "sha256").hexdigest() == expected:
                    continue
            raise ValueError(f"Existing file differs from official hash: {dest}")
        part = dest.with_suffix(dest.suffix+".part")
        digest = hashlib.sha256()
        with urlopen(Request(url+name, headers={"User-Agent":"diffraction-research"}), timeout=90) as src, part.open("wb") as f:
            while block := src.read(1024*1024):
                digest.update(block)
                f.write(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Incomplete or altered download: {part}")
        os.replace(part, dest)
        print(dest)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("directory",type=Path)
    fetch(parser.parse_args().directory)