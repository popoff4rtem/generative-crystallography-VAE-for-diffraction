"""Render the physical experiment from saved model outputs, without using the GPU."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_plot(out):
    summary = json.loads((out / "comparison.json").read_text())
    data = np.load(out / "stage2-generation.npz")
    real = json.loads((out / "real-test-lines.json").read_text())
    fig = plt.figure(figsize=(12.5, 6.5), layout="constrained")
    grid = fig.add_gridspec(2, 4, height_ratios=(1, 1.2))
    indices = np.rint(np.linspace(0, len(data["values"])-1, 4)).astype(int)
    for column, i in enumerate(indices):
        ax = fig.add_subplot(grid[0, column])
        ax.imshow(data["fixed_noise"][i], vmin=0, vmax=1, origin="lower", aspect="auto",
                  extent=(-170, 170, .1, 10), cmap="magma", interpolation="nearest")
        ax.set(xlabel="2θ (degrees)", title=f"d = {data['values'][i]:.2f} Å")
        if column == 0:
            ax.set_ylabel("Wavelength (Å)")
    ax = fig.add_subplot(grid[1, :2])
    r = np.asarray(real["requested"])
    ax.plot([r.min(), r.max()], [r.min(), r.max()], color="0.65", lw=.8)
    ax.scatter(r, real["detected"], color="0.55", marker=".", s=12, label="Held-out maps")
    for name, color, marker in [("control", "#396089", "x"), ("stage2", "#ac4829", "o")]:
        response = summary[name]["generation"]["fixed_noise"]
        observed = np.array(response["detected"], dtype=float)
        ax.scatter(response["requested"], observed, color=color, s=22, marker=marker,
                   label="Control, class labels" if name == "control" else "Property decoder")
    ax.set(xlabel="Target d (Å)", ylabel="Largest detected d (Å)")
    ax.legend(frameon=False, fontsize=8)
    ax = fig.add_subplot(grid[1, 2:])
    models = ["control", "zero-geometry-stage1", "stage1", "stage2"]
    labels = ["Control", "Weight 0", "Stage 1", "Stage 2"]
    models, labels = zip(*[(m,l) for m,l in zip(models,labels) if m in summary])
    bars = [summary[m]["geometry"]["rho"] for m in models]
    ax.bar(labels, bars, color=["#396089", "#9aa7a3", "#d0805b", "#ac4829"][:len(bars)])
    ax.axhline(0, color="0.5", lw=.7)
    ax.set(ylim=(-1, 1), ylabel="Spearman ρ on cluster distances")
    for i, value in enumerate(bars):
        if value is not None:
            ax.text(i, value + (.03 if value >= 0 else -.1), f"{value:.2f}", ha="center", fontsize=9)
    fig.savefig(out / "physical-response.png", dpi=180)
    plt.close(fig)


def make_table(out):
    summary = json.loads((out / "comparison.json").read_text())
    config = json.loads((out / "config.json").read_text())
    baseline_csv = Path(config["control"]).parent / "comparison.csv"
    with baseline_csv.open(encoding="utf-8-sig", newline="") as stream:
        published = {row["metric"]: row["paper"] for row in csv.DictReader(stream)}
    models = ["control", "zero-geometry-stage1", "stage1", "stage2"]
    models = [m for m in models if m in summary]
    metrics = list(published) + ["spearman_full_mu", "permutation_p_positive", "n_compounds",
                                 "n_distinct_properties", "last_line_sweep_detected",
                                 "last_line_sweep_rho", "last_line_sweep_median_error_A",
                                 "fixed_property_last_line_sd_A", "fixed_property_pixel_sd"]
    with (out / "comparison.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "paper_original_grid_all_30", *models])
        for key in metrics:
            vals = []
            for name in models:
                s = summary[name]
                geometry = s["geometry"]
                gen = s.get("generation", {})
                matched = gen.get("fixed_noise", {})
                conditional = gen.get("fixed_condition", {})
                value = s.get(key, {
                    "spearman_full_mu": geometry["rho"], "permutation_p_positive": geometry["p_positive"],
                    "n_compounds": geometry["n_compounds"], "n_distinct_properties": geometry["n_distinct_property_vectors"],
                    "last_line_sweep_detected": matched.get("n_detected"),
                    "last_line_sweep_rho": matched.get("spearman_descriptive"),
                    "last_line_sweep_median_error_A": matched.get("median_abs_error_angstrom"),
                    "fixed_property_last_line_sd_A": conditional.get("feature_sd_angstrom"),
                    "fixed_property_pixel_sd": conditional.get("mean_pixel_sd"),
                }.get(key))
                if key.startswith("real_resnet_"):
                    value = s.get("real_classifier", {}).get(key.removeprefix("real_resnet_"))
                if isinstance(value, dict) and "ci95" in value:
                    value = f"{value['mean']:.5f} [{value['ci95'][0]:.5f}, {value['ci95'][1]:.5f}]"
                vals.append(value)
            writer.writerow([key, published.get(key), *vals])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    directory = p.parse_args().directory
    make_plot(directory)
    make_table(directory)
