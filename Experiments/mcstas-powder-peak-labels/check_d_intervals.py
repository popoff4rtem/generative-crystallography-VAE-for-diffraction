"""Compare d-interval labels to published masks and independent simulator histories."""
import argparse
import ast
import hashlib
import io
import pickle
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from d_intervals import CENTERS, detect
from score import score

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'labeling-d'


def checked_file(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Expected pinned upstream revision for {path}')
    return data


def manual_check(test_file, gui_file):
    import torch
    data = checked_file(test_file, '057b68b695f870d6e2c0587f3a8444e545a75483862ba6470ed6ffc2ef40da4c')
    with patch('torch.storage._load_from_bytes', lambda s: torch.load(io.BytesIO(s), map_location='cpu', weights_only=True)):
        test = pickle.loads(data)
    gui = checked_file(gui_file, '5ade412fbd45fb7577cd92005ce2550706605e69f42dc39bab58949f70c83c3f')
    tree = ast.parse(gui)
    tree.body = [node for node in tree.body if getattr(node, 'name', '') in ('QwrapperNP', 'compute_d_map')]
    reference = {'np': np}
    exec(compile(tree, str(gui_file), 'exec'), reference)
    proj = reference['QwrapperNP'](fixed_centers=CENTERS)
    rows = []
    examples = []
    for name, pair, human in zip(test['crystal_structure'], test['diffractions_error_matrix'], test['binary_masks']):
        image = pair[0].numpy()
        human = human.numpy().astype(bool)
        mask, bands, profile = detect(image)
        verify_gui(image, bands, profile, mask, proj, reference)
        overlap = (mask & human).sum()
        rows.append(dict(crystal=name, peaks=len(bands), iou=overlap/(mask | human).sum(),
                         precision=overlap/mask.sum(), recall=overlap/human.sum()))
        if name in ('Si', 'Al2O3_sapphire'):
            examples.append((name, human, mask))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/'published.csv', index=False)
    print(frame.round(3).to_string(index=False))
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), layout='constrained')
    for (name, human, mask), row in zip(examples, axes):
        for ax, im, label in zip(row, (human, mask), ('Авторская разметка', 'Выбор по I(d)')):
            draw_matrix(ax, im, f'{name} · {label}', 'Greys')
    fig.savefig(OUT/'published.png', dpi=145)
    plt.close(fig)
    return proj, reference


def verify_gui(image, bands, profile, mask, proj, reference):
    expected = proj.tensor_to_d(image[None, None])[0]['I']
    np.testing.assert_array_equal(expected, profile.I_sum)
    d = reference['compute_d_map']((-170, 170), (.1, 10), *image.shape)
    ref_mask = np.zeros(image.shape, dtype=bool)
    for row in bands.itertuples():
        ref_mask |= (d >= float(row.d_low_A)) & (d <= float(row.d_high_A))
    np.testing.assert_array_equal(ref_mask, mask)


def draw_matrix(ax, im, title, cmap):
    ax.imshow(im, origin='lower', extent=(-170, 170, .1, 10), aspect='auto',
              interpolation='nearest', cmap=cmap)
    ax.set(title=title, xlabel='Угол детектора, °', ylabel='λ, Å')


def labr_plot(raw, mask, bands, profile):
    previous = pd.read_pickle(ROOT/'new-elements/LaBr3/smooth-500M/LaBr3.pkl').Matrix.iloc[0]
    fig = plt.figure(figsize=(13.5, 7.5), layout='constrained')
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.12])
    ax = fig.add_subplot(gs[0, :])
    ax.semilogy(profile.d_A, profile.I_sum.where(profile.I_sum > 0), color='#26486e', lw=1)
    for row in bands.itertuples():
        ax.axvspan(row.d_low_A, row.d_high_A, color='#40966c' if row.profile=='full' else '#d87627', alpha=.27)
    ax.set_xlim(0.45, 7.5)
    ax.set_ylim(.3, max(profile.I_sum)*1.7)
    ax.set(xlabel='Межплоскостное расстояние d, Å', ylabel='Суммарная I(d), лог. шкала',
           title='Зелёный — интервал общего профиля, оранжевый — дополнительный интервал при |угол| ≥ 110°')
    draw_matrix(fig.add_subplot(gs[1, 0]), np.log1p(raw), 'Интенсивность · log(1 + I)', 'magma')
    draw_matrix(fig.add_subplot(gs[1, 1]), previous, 'Прежняя маска по событиям', 'Greys')
    draw_matrix(fig.add_subplot(gs[1, 2]), mask, 'Новая бинарная маска по I(d)', 'Greys')
    fig.suptitle('LaBr₃  ·  512 × 512  ·  500 млн историй, SPLIT 16', fontsize=16)
    fig.savefig(OUT/'LaBr3.png', dpi=150)
    plt.close(fig)


def check_stack(stack_path, masks_path):
    stack_data = checked_file(stack_path, 'd1826541bc2b0e0909e52fe65f40ff549c6130d30739a19d62db17b72506dca0')
    stack = np.load(io.BytesIO(stack_data))
    label_data = checked_file(masks_path, '6a11c72b0d637207df277fffd36ab5b3026947198e7db2c9bda35db18ab6e33b')
    labels = pd.read_pickle(io.BytesIO(label_data))
    assert len(stack) == len(labels)
    stats = []
    for image, row in zip(stack, labels.itertuples()):
        mask, bands, _ = detect(image)
        intersection = (mask & row.Mask).sum()
        stats.append(dict(assumed_crystal=row.Crystal, candidates=len(bands),
                          iou=intersection/(mask | row.Mask).sum(),
                          precision=intersection/mask.sum(), recall=intersection/row.Mask.sum()))
    frame = pd.DataFrame(stats)
    frame.to_csv(OUT/'published-by-row.csv', index=False)
    print('30-row check, assuming matching order:', frame.iou.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('published_test', type=Path)
    ap.add_argument('labeler_gui', type=Path)
    ap.add_argument('--archive-pair', nargs=2, type=Path, metavar=('STACK', 'MASKS'))
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    proj, reference = manual_check(args.published_test, args.labeler_gui)
    if args.archive_pair:
        check_stack(*args.archive_pair)
    noise_rows = []
    for shape in ((250, 480), (512, 512)):
        for v in (0, 100):
            assert not detect(np.full(shape, v))[0].any()
        for seed in range(12):
            rng = np.random.default_rng(seed)
            noise = rng.normal(100, 20, shape).clip(0)
            mask, bands, _ = detect(noise)
            noise_rows.append(dict(height=shape[0], width=shape[1], seed=seed,
                                   false_peaks=len(bands), positive_fraction=mask.mean()))
    pd.DataFrame(noise_rows).to_csv(OUT/'noise.csv', index=False)
    control = ROOT/'new-elements/LaBr3'
    cases = [(p.parent.name, p, ROOT/'pilot512-events') for p in sorted((ROOT/'pilot512-raw').glob('*/000.pkl'))]
    cases.append(('LaBr3', control/'raw-500M-split16/LaBr3/000.pkl', control/'control-500M'))
    summaries, all_lines = [], []
    for name, src, events_dir in cases:
        raw = pd.read_pickle(src).Matrix.iloc[0]
        mask, bands, profile = detect(raw)
        verify_gui(raw, bands, profile, mask, proj, reference)
        with np.load(events_dir/(name+'.npz')) as events:
            lines, background = score(name, mask, events)
        lines.sort(key=lambda line: line['intensity'])
        n = len(lines)//4
        weak = lines[:n]
        summaries.append(dict(crystal=name, candidates=len(bands), tested=len(lines),
                              found=sum(line['detected'] for line in lines), weak=len(weak),
                              weak_found=sum(line['detected'] for line in weak), background_fraction=background))
        all_lines.extend(lines)
        if name == 'LaBr3':
            labr_plot(raw, mask, bands, profile)
            comparison = []
            for run in ('raw', 'raw-500M', 'raw-500M-split16'):
                image = pd.read_pickle(control/run/'LaBr3/000.pkl').Matrix.iloc[0]
                target, intervals, _ = detect(image)
                with np.load(events_dir/(name+'.npz')) as histories:
                    result, fp = score(name, target, histories)
                comparison.append(dict(input=run, peaks=len(intervals), tested=len(result),
                                       found=sum(r['detected'] for r in result), background_fraction=fp))
            pd.DataFrame(comparison).to_csv(OUT/'LaBr3-statistics.csv', index=False)
    frame = pd.DataFrame(summaries)
    print(frame.round(4).to_string(index=False))
    frame.to_csv(OUT/'simulation.csv', index=False)
    pd.DataFrame(all_lines).to_csv(OUT/'lines.csv', index=False)


if __name__ == '__main__':
    main()
