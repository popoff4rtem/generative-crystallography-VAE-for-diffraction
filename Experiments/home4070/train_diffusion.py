import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from Experiments.dit_audit.run import build_model, draw_batch, load_data, moments, schedule
from Experiments.dit_audit.generation import generate
from Experiments.square.core import load_checkpoint
from Experiments.square.data import load_data as image_data
from Experiments.square.metrics import load_classifier

root = Path("run4070")
import time
while not (root/"decoder-ready.json").exists():
    time.sleep(5)
cfg = SimpleNamespace(width=256, depth=6, heads=8, patch=2, classes=30)
torch.set_num_threads(2)
torch.manual_seed(406)
rng = torch.Generator(device="cuda").manual_seed(407)
train = load_data(root / "latents_train.pt")
splits, classes = image_data("inputs/seg_maps_dataset.pkl", "results/square/manifest.csv")
assert set(train[3]) == set(splits["train"].rows.key)
vae, meta = load_checkpoint(root / "decoder.pt")
assert classes == meta["classes"]
classifier = load_classifier("inputs/ResNet_18_classifier_diffractions.pth", len(classes))
alpha = schedule()
center, scale = moments(train, "mean")
cfg.center, cfg.scale = center.flatten().tolist(), scale.flatten().tolist()
model = build_model(cfg, cfg.classes)
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(.9,.95), weight_decay=.01)
scaler = torch.amp.GradScaler("cuda", init_scale=256.)
best, best_epoch = float("inf"), 0
updates = 0
for epoch in range(1, 151):
    model.train()
    losses = []
    for ids in torch.randperm(len(train[0]), device="cuda", generator=rng).split(16):
        noisy, t, labels, noise = draw_batch(train, alpha, (center, scale), ids, rng, "mean")
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.float16):
            pred = model(noisy, t, labels)
        loss = (pred.float()-noise).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite loss in DiT")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        old_scale = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        updates += int(scaler.get_scale() >= old_scale)
        losses.append(loss.item())
    row = dict(epoch=epoch, updates=updates, mse=sum(losses)/len(losses))
    if epoch == 1 or epoch % 10 == 0:
        current = root / "dit-current.pt"
        torch.save(dict(model=model.state_dict(), config=vars(cfg), epoch=epoch), current)
        val, _ = generate(current, vae, classifier, splits["val"], 50, 406, 8)
        fid = val["mean_class_fid"]
        assert math.isfinite(fid)
        row["validation_fid"] = fid
        if fid < best:
            best, best_epoch = fid, epoch
            current.replace(root / "dit.pt")
        print("DiT", epoch, "validation FID", round(fid, 3), flush=True)
    with (root / "diffusion-history.jsonl").open("a", encoding="utf8") as stream:
        stream.write(json.dumps(row) + "\n")
    if epoch - best_epoch >= 40:
        break
(root / "diffusion-selection.json").write_text(json.dumps(dict(best_epoch=best_epoch,
    last_epoch=epoch, validation_fid=best, updates=updates)), encoding="utf8")
