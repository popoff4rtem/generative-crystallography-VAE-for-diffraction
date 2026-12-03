# Powder VAE and conditional DiT

[Отчёт, тестовые метрики и результаты контроля MnO](REPORT.md) · [Релиз с весами и рассчитанными отражениями](https://github.com/popoff4rtem/generative-crystallography-VAE-for-diffraction/releases/tag/powder-physics-vae-dit-v1)

The trained VAE encodes an observed diffraction without crystal information. The DiT can generate an independent map using a specified structure. The released directory `run/` contains the selected checkpoints, preprocessing constants, original histories and evaluation artifacts. The supplementary zip contains the same four selected weights. The digital inputs are McStas maps. Experimental HRPT profiles are used only for the held-out MnO comparison.

## Use the trained model

Run from this directory. The inference dependencies are PyTorch, NumPy and SciPy. Processing raw detector maps also requires pandas and the repository's `peak_shapes.py` and `d_intervals.py`. The fitted models work directly on the published detector calibration. The default device is CUDA where available and CPU otherwise.

```sh
python inference.py --weights run --observed detector.npz --out processed.npz
python inference.py --weights run --condition mno-control.json --laz ../magnetic-mno/MnO_2K.laz --seed 4070 --out generated.npz
python inference.py --weights run --latent generated.npz --out decoded.npz
```

For an observed image store the nonnegative 512 × 512 detector matrix as `I` in the input NPZ. Alternatively supply a 1,241-bin `shape` and optionally the observed folded `I_sum` on `run/schema.npz`'s d grid. For radial data from other instruments an instrument-specific calibration is needed. A single JSON record from the dataset condition catalog is the input for generation. The optional LAZ file supplies structural powder lines. Known moments and atomic coordinates are inputs for magnetic phases.

The output includes the shape map, relative-intensity map, d axis, ordered apices, count, peak-height ratios, folded profiles, two physical readouts and the internal and calibrated latent. In both `cell_and_volume` arrays the order is a, b, c (Å), α, β, γ (degrees), V (Å³). To decode a path, linearly interpolate the `latent_calibrated` arrays, save each vector under that same key and pass it to `--latent`. The original VAE auxiliary head is `cell_and_volume`. The auxiliary head trained subsequently on the full latent is `cell_and_volume_all_latents`. Its error depends on the physical parameter.

## Reproduce training and evaluation

Use Python with PyTorch/CUDA, NumPy, SciPy and scikit-learn. The report additionally uses matplotlib and pandas. The published data release provides `shape-bank.npz`, `raw-profiles.npz` and `conditions.jsonl.gz`. Put those three files in `combined`. Download `structural-sticks.npz` from the model release. It contains the aligned features for the structural conditioning experiment. The schema stores physical means and standard deviations calculated in training-record order and the original d grid and pixel lookup. Train on a fresh output directory so that resumable checkpoints from a previous experiment cannot affect epoch selection.

```sh
python train.py --stage vae --data combined --out repeat --epochs 45 --batch 192
python train.py --stage dit --data combined --out repeat --epochs 50 --batch 128
python reflect_dit.py --data combined --out repeat --sticks structural-sticks.npz --epochs 60
python assess.py --data combined --out repeat --sticks structural-sticks.npz
python mno.py --data combined --out repeat --reference ../magnetic-mno
python latent_fit.py --data combined --out repeat
```

The VAE validation criterion is the composite objective. Diffusion uses validation v-MSE. Only the lowest-validation checkpoints are distributed. The final physical readout uses an independently trained coordinate transformation fitted on train. It preserves the pre-existing VAE and DiT predictions. Evaluation used the published group partitions, no Mn–O training composition, global seed 4070 for training, fixed noise per structure for generation and 32 common noise draws per MnO condition. Per-sample metrics and per-seed observations are in `run/results`. Run `report.py` against the repository layout to reproduce the figures.
