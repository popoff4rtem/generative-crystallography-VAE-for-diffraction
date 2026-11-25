"""Run the predeclared diagnostic arms in sequence on a single GPU."""
import argparse
from pathlib import Path
from types import SimpleNamespace

from Experiments.dit_audit.run import main as train
from Experiments.dit_audit.plot import main as plot


ARMS = [
    ("fixed",       "fixed",        "sample", False, 1200),
    ("random-noise","random-noise", "sample", False, 600),
    ("random-time", "random-time",  "sample", False, 600),
    ("sample",      "full",         "sample", False, 1800),
    ("mean",        "full",         "mean",   False, 1800),
    ("sample-scaled","full",        "sample", True,  1800),
    ("mean-scaled",  "full",        "mean",   True,  1800),
]


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--latents",required=True)
    parser.add_argument("--out",default="results/dit")
    parser.add_argument("--arms",nargs="+",choices=[a[0] for a in ARMS])
    args=parser.parse_args()
    latent=Path(args.latents)
    out=Path(args.out)
    for name, mode, representation, scale, steps in ARMS:
        if args.arms and name not in args.arms:
            continue
        train(SimpleNamespace(train=str(latent/"latents_train.pt"),val=str(latent/"latents_val.pt"),
                              out=str(out/name),mode=mode,representation=representation,standardize=scale,
                              steps=steps,batch=16,width=128,depth=3,heads=4,patch=4,lr=1e-4,
                              seed=42,log_every=50))
    plot(out)


if __name__=="__main__":
    main()