"""Draw raw and labelled powder maps alongside their actual d-bin sums."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm, Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from d_intervals import CENTERS, geometry


ROOT = Path(__file__).resolve().parent
NAMES = {
    'AlN_sg186': 'AlN', 'CaCO3_sg62': 'CaCO₃', 'CaF2_sg225': 'CaF₂',
    'Cu2O_sg224': 'Cu₂O', 'MgO': 'MgO', 'NaCl_sg225': 'NaCl',
    'SiO2-alpha_sg154': 'α-SiO₂', 'TiO2_sg136': 'TiO₂',
    'ZnO_sg186': 'ZnO', 'ZrO2_sg14': 'ZrO₂',
}


def d_sum(image):
    d, bins = geometry(image.shape)
    keep = np.isfinite(d) & (d <= 7.5)
    summed = np.zeros(len(CENTERS), dtype=np.float32)
    np.add.at(summed, bins[keep], np.asarray(image[keep], dtype=np.float32))
    return summed


def draw_map(fig, ax, image, raw):
    dy = 9.9 / (image.shape[0] - 1) / 2
    dx = 340 / (image.shape[1] - 1) / 2
    vmax = float(image.max())
    norm = FuncNorm((np.log1p, np.expm1), vmin=0, vmax=vmax) if raw else Normalize(0, 1)
    artist = ax.imshow(image, origin='lower', aspect='auto', cmap='magma', norm=norm,
                       interpolation='nearest', extent=(-170-dx, 170+dx, .1-dy, 10+dy))
    ax.set(xlabel='Угол детектора, °', ylabel='Длина волны λ, Å',
           xticks=[-150, -75, 0, 75, 150], yticks=[.1, 2, 4, 6, 8, 10])
    bar = fig.colorbar(artist, ax=ax, pad=.025, fraction=.045)
    ticks = [v for v in [0, 1, 10, 100, 1000, 10000] if v <= vmax] if raw else [0, .5, 1]
    bar.set_ticks(ticks, labels=[f'{v:g}' for v in ticks])
    bar.ax.tick_params(labelsize=8, length=2)


def draw_profile(ax, values, dots, zoom):
    shown = CENTERS < 1 if zoom else np.ones(len(CENTERS), dtype=bool)
    if not zoom:
        ax.axvspan(0, 1, color='#f1f3f5', zorder=0)
    ax.plot(CENTERS[shown], values[shown], color='#244e68', lw=1.05)
    if dots is not None:
        ids = dots[shown[dots]]
        ax.scatter(CENTERS[ids], values[ids], s=30 if zoom else 25, c='#e3252f',
                   edgecolors='white', linewidths=.5, zorder=3)
    ax.set(xlim=(0, 1 if zoom else 7.5), ylim=(0, max(1., values[shown].max()*1.14)),
           xlabel='d, Å', ylabel='Сумма по каналу d')
    ax.set_xticks(np.arange(0, 1.01, .2) if zoom else [0, 1, 2, 3, 4, 5, 6, 7])
    ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
    ax.ticklabel_format(axis='y', style='plain', useOffset=False)
    ax.grid(axis='y', color='#dce2e5', lw=.65)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)


def render(case, output):
    raw = pd.read_pickle(ROOT/'pilot512-raw'/case/'000.pkl').Matrix.iloc[0]
    base = ROOT/'labeling-generative/pilot'/case
    row = pd.read_pickle(base/'generation_targets.pkl').iloc[0]
    peaks = pd.read_csv(base/'peaks.csv')
    profile = pd.read_csv(base/'profile-000.csv')
    target = row.Matrix
    original, labelled = d_sum(raw), d_sum(target)
    dots = np.array([np.argmin(abs(CENTERS-d)) for d in peaks.d_I_sum_peak_A], dtype=int)
    assert raw.shape == target.shape == (512, 512)
    assert len(dots) == row.peak_count == len(np.unique(dots))
    np.testing.assert_array_equal(profile.I_sum.to_numpy(dtype=np.float32), original)
    np.testing.assert_allclose(original[dots], peaks.I_sum_peak, rtol=2e-6)
    np.testing.assert_array_equal(profile.peak_id.to_numpy()[dots], peaks.peak_id)
    d, bins = geometry(target.shape)
    occupancy = np.bincount(bins[d<=7.5], minlength=len(CENTERS))
    np.testing.assert_allclose(labelled, occupancy*profile.shape_unit, rtol=1e-5, atol=1e-5)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.6),
                             gridspec_kw={'width_ratios': [1.12, 1.24, .8]})
    fig.subplots_adjust(left=.052, right=.985, bottom=.128, top=.856, hspace=.51, wspace=.28)
    fig.text(.052, .948, NAMES[case], fontsize=25, color='#152f40', weight='bold')
    fig.text(.052, .909, f'Порошковая дифракция McStas   ·   512 × 512   ·   '
             f'Найдено пиков: {len(dots)}, из них при d < 1 Å: {sum(peaks.d_peak_A < 1)}',
             fontsize=11, color='#3f525e')
    for i, (image, values, labels) in enumerate([(raw, original, dots), (target, labelled, None)]):
        ax, full, zoom = axes[i]
        draw_map(fig, ax, image, raw=(i==0))
        draw_profile(full, values, labels, zoom=False)
        draw_profile(zoom, values, labels, zoom=True)
        for panel, title in zip((ax, full, zoom), (
            'Исходная дифракция' if i == 0 else 'Размеченная карта',
            'I(d) исходной карты' if i == 0 else 'I(d) размеченной карты',
            'Увеличение при d < 1 Å')):
            panel.set_title(title, loc='left', fontsize=13, weight='bold', color='#223e50', pad=9)
    fig.text(.052, .050, '●', color='#e3252f', fontsize=14)
    fig.text(.067, .052, 'Максимум исходной I(d) внутри каждого найденного пика.   '
             'Яркость исходной карты показана в шкале ln(1 + I), обе свёртки — в линейной.',
             fontsize=10, color='#3f525e')
    fig.savefig(output/f'{case}.png', dpi=160, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        render(name, args.output)
