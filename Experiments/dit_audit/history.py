"""Recover the historical notebook curve; optionally measure its posterior-noise floor."""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np


def archive(out):
    notebook = json.loads(Path("Experiments/Latent_DiT_train.ipynb").read_text(encoding="utf-8"))
    logs = []
    for cell in notebook["cells"]:
        for output in cell.get("outputs", []):
            logs.extend(re.findall(r"Train Loss: ([0-9.]+)", "".join(output.get("text", []))))
    a = np.cumprod(1.0 - np.linspace(1e-4, 0.02, 700))
    losses = np.asarray(logs, dtype=float)
    with open(out / "archived_curve.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "optimizer_step_at_epoch_end", "mean_training_epsilon_mse"])
        writer.writerows((i, i * 162, loss) for i, loss in enumerate(losses, 1))
    result = {"source": "Experiments/Latent_DiT_train.ipynb, saved cell outputs",
              "epoch_count": len(losses), "epoch_1": losses[0], "epoch_2": losses[1],
              "epochs_3_to_end_mean": losses[2:].mean(), "epochs_3_to_end_min": losses[2:].min(),
              "epochs_3_to_end_max": losses[2:].max(), "gaussian_epsilon_mse": a.mean(),
              "gaussian_quartiles_of_time": [v.mean() for v in np.array_split(a,4)]}
    (out / "historical.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def reference(pkl, checkpoint, out):
    import pandas as pd
    import torch
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    from Spatial_Conditional_ViT_VAE_model import ViTVAEForLatentMaps
    from Experiments.dit_audit.run import diagnostics, schedule, sha256

    df = pd.read_pickle(pkl)
    df = df[df.Stats.isin([1e8,2e8,5e8])]
    labels = LabelEncoder().fit_transform(df.Crystal)
    # Same row order and unstratified split as cell 6 of the historical notebook.
    train, hold = train_test_split(np.arange(len(df)), test_size=.1, random_state=42)
    model = ViTVAEForLatentMaps(img_size=(250,480), patch_size=(10,16), in_channels=1,
                                embed_dim=512, depth=6, num_heads=8, num_classes=30,
                                latent_channels=32, dropout=.1).cuda().eval()
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    values = [[], []]
    sums = torch.zeros(30,32,25,30,device="cuda")
    squares = torch.zeros_like(sums)
    counts = torch.bincount(torch.as_tensor(labels[train]), minlength=30).cuda()
    with torch.inference_mode(), torch.autocast("cuda", torch.float16):
        for part, indices in (("train", train), ("hold", hold)):
            for idx in np.array_split(indices, (len(indices)+7)//8):
                x = torch.from_numpy(np.stack(df.Matrix.iloc[idx])).cuda().float().unsqueeze(1) * 2 - 1
                y = torch.from_numpy(labels[idx]).cuda()
                latent = model.encoder(x, y)
                m, l = model.fc_mu(latent).float(), model.fc_logvar(latent).float()
                if part == "train":
                    sums.index_add_(0,y,m)
                    squares.index_add_(0,y,m.square()+l.exp())
                else:
                    values[0].append(m)
                    values[1].append(l)
    mu, lv = (torch.cat(items) for items in values)
    result = diagnostics((mu, lv), schedule(), (torch.tensor(0.), torch.tensor(1.)), "sample")
    cls_mean = sums / counts[:,None,None,None]
    cls_var = (squares / counts[:,None,None,None] - cls_mean.square()).clamp_min(0)
    y = torch.as_tensor(labels[hold],device="cuda")
    bias2 = (mu-cls_mean[y]).square()
    variance = lv.exp()
    # Expected MSE of the feasible, class-conditioned linear Gaussian estimator.
    # Integrate posterior and diffusion noise analytically over the full schedule.
    def feasible_risk(alpha):
        b = 1 - alpha
        coef = b.sqrt() / (b + alpha * cls_var[y])
        return float(((1-coef*b.sqrt()).square()+coef.square()*alpha*(variance+bias2)).mean())
    feasible = [feasible_risk(v) for v in schedule()]
    result["class_linear_gaussian_expected_epsilon_mse_all_700_t"] = sum(feasible)/len(feasible)
    result["class_linear_gaussian_quartiles_of_time"] = [float(v.mean()) for v in np.array_split(feasible,4)]
    result.update({"matrix_rows": hold.tolist(), "n": len(hold), "checkpoint_sha256": sha256(checkpoint),
                   "shape": list(mu.shape), "mean_between_matrix_spatial_variance": float(mu.var(dim=0,unbiased=False).mean())})
    (out / "historical_posterior.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--out", default="results/dit")
    p.add_argument("--pkl")
    p.add_argument("--checkpoint")
    args = p.parse_args()
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    print(archive(folder))
    if args.pkl:
        reference(args.pkl, args.checkpoint, folder)
