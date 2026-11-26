"""RTX 4070 experiment. Run inside the pinned research checkout."""
import hashlib
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from Experiments.square.core import load_checkpoint
from Experiments.square.data import load_data
from Experiments.square.metrics import evaluate, load_classifier
from Experiments.square.run import export, train_epoch

out = Path("run4070")
out.mkdir(exist_ok=True)
warm = Path("results/square/full_sweep/stage1.pt")
with warm.open("rb") as stream:
    assert hashlib.file_digest(stream, "sha256").hexdigest() == "578d1141cc386158de1d186ed09ea45847f40d75d1591c19843e41c37839d273"
args = SimpleNamespace(seed=406, batch=8, accum=1, steps=0)
torch.set_num_threads(2)
splits, classes = load_data("inputs/seg_maps_dataset.pkl", "results/square/manifest.csv")
classifier = load_classifier("inputs/ResNet_18_classifier_diffractions.pth", len(classes))
pairs = list(itertools.product([0.2, 0.8], [0.00042, 0.01, 0.05]))

def record(filename, row):
    with (out / filename).open("a", encoding="utf8") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")

def fit(pair, stage, start, stop, source, label, interval, patience):
    pull, push = pair
    torch.manual_seed(args.seed)
    model, meta = load_checkpoint(source)
    assert meta["classes"] == classes
    if stage == 2:
        model.freeze_encoder()
    path = out / (label + ".pt")
    summary = out / (label + ".json")
    if summary.exists() and path.exists():
        return json.loads(summary.read_text())["best_fid"], path
    learning_rate = (8e-5 if stage == 1 else 6e-5)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=learning_rate, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", init_scale=256.)
    best, best_epoch = float("inf"), start
    def assess(epoch):
        nonlocal best, best_epoch
        val = evaluate(model, splits["val"], args.batch, args.seed, classifier)
        fid = val["mean_fid"]
        record("validation.jsonl", dict(label=label, epoch=epoch, pull=pull, push=push, **val))
        print(label, epoch, "validation FID", round(fid, 3), flush=True)
        if fid < best:
            best, best_epoch = fid, epoch
            tmp = path.with_suffix(".part")
            torch.save(dict(model=model.state_dict(), architecture=meta["architecture"], classes=classes,
                            seed=args.seed, epoch=epoch, pull=pull, push=push), tmp)
            tmp.replace(path)
    if label in ("joint", "decoder"):
        assess(start)
    for epoch in range(start + 1, stop + 1):
        # Warm start has already passed the ramps of the original 30-epoch schedule.
        torch.manual_seed(args.seed + epoch)
        row = train_epoch(model, splits["train"], opt, scaler, args, epoch-1, stage,
                          pull if stage == 1 else 0., push if stage == 1 else 0., 12., 30)
        record("history.jsonl", dict(label=label, **row))
        if epoch % interval == 0 or epoch == stop:
            assess(epoch)
            if epoch - best_epoch >= patience:
                break
    summary.write_text(json.dumps(dict(best_fid=best, best_epoch=best_epoch, last_epoch=epoch,
                                       pair=pair, lr=learning_rate)), encoding="utf8")
    return best, path

def matching_path(pair, phase):
    return f"{phase}_pull{pair[0]}_push{pair[1]}"

if __name__ == "__main__":
    first = []
    for pair in pairs:
        score, path = fit(pair, 1, 30, 36, warm, matching_path(pair, "screen"), 3, 100)
        first.append((score, pair, path))
    finalists = []
    for _, pair, path in sorted(first)[:2]:
        start = torch.load(path, map_location="cpu", weights_only=True)["epoch"]
        score, path = fit(pair, 1, start, start + 18, path, matching_path(pair, "finalist"), 3, 100)
        finalists.append((score, pair, path))
    _, pair, selected = min(finalists)
    start = torch.load(selected, map_location="cpu", weights_only=True)["epoch"]
    _, joint = fit(pair, 1, start, 300, selected, "joint", 5, 30)
    _, decoder = fit(pair, 2, 0, 60, joint, "decoder", 2, 12)
    model, meta = load_checkpoint(decoder)
    before = torch.load(joint, map_location="cpu", weights_only=True)["model"]
    for name, value in model.state_dict().items():
        if name.startswith(("encoder.", "fc_mu.", "fc_logvar.")):
            assert torch.equal(value.cpu(), before[name])
    export(model, splits, out, args.batch)
    print("selected pull/push", pair, flush=True)
