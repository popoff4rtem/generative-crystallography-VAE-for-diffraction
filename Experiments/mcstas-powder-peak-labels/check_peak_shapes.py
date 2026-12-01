"""Generate and validate the shape-labelled pilot and the named SwinWNet examples."""
import argparse
import io
import pickle
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from check_d_intervals import checked_file
from d_intervals import CENTERS, STEP, bank_profiles, detect, geometry
from peak_shapes import export_shapes, generative_target
from score import score

ROOT = Path(__file__).resolve().parent


def check_row(raw, row, bands, profile):
    n = row.peak_count
    assert len(bands) == n
    assert np.all(np.diff(row.peak_d_A) > 0)
    for attr in ['peak_height_ratio', 'peak_height_raw', 'peak_group', 'peak_detector_height',
                 'peak_detector_height_ratio', 'peak_net_height_ratio']:
        assert len(getattr(row, attr)) == n
    for target in [row.Matrix, row.Matrix_native_shape]:
        assert target.shape == raw.shape and target.dtype == np.float32
        assert np.isfinite(target).all() and target.min() >= 0 and target.max() <= 1
    d, bins = geometry(raw.shape)
    owner = np.where(d <= 7.5, profile.peak_id.to_numpy()[bins], 0)
    mask = owner > 0
    assert not row.Matrix[~mask].any() and not row.Matrix_native_shape[~mask].any()
    if not n:
        return
    assert np.allclose(row.peak_height_ratio, row.peak_height_raw / row.peak_height_raw.max())
    np.testing.assert_array_equal(profile.shape_unit.to_numpy()[bands.apex_bin], np.ones(n))
    np.testing.assert_array_equal(profile.peak_id.to_numpy()[bands.apex_bin], bands.peak_id)
    for peak in bands.itertuples():
        region = owner == peak.peak_id
        assert row.Matrix[region].max() == 1 and row.Matrix_native_shape[region].max() == 1
        assert np.isclose(peak.I_sum_peak, profile.I_sum[profile.peak_id == peak.peak_id].max())
    recovered = row.Matrix_native_shape[mask] * row.peak_detector_height[owner[mask]-1]
    np.testing.assert_allclose(recovered, raw[mask], rtol=2e-6, atol=1e-10)


def run_case(path, output, support=None):
    raw = pd.read_pickle(path)
    export_shapes(path, output, support)
    dataset = pd.read_pickle(output/'generation_targets.pkl')
    peaks = pd.read_csv(output/'peaks.csv')
    for i, row in enumerate(dataset.itertuples()):
        profile = pd.read_csv(output/f'profile-{i:03d}.csv')
        check_row(np.asarray(raw.Matrix.iloc[i]), row, peaks[peaks.row == i], profile)
    return dataset, peaks


def reference_intervals(mask):
    d, bins = geometry(mask.shape)
    ok = d <= 7.5
    count = np.bincount(bins[ok], minlength=len(CENTERS))
    votes = np.bincount(bins[ok], weights=mask[ok], minlength=len(CENTERS))
    keep = (count > 0) & (votes >= .5 * count)
    return np.flatnonzero(np.diff(np.r_[False, keep, False])).reshape(-1, 2)


def manual_checks(test_file, output):
    import torch
    data = checked_file(test_file, '057b68b695f870d6e2c0587f3a8444e545a75483862ba6470ed6ffc2ef40da4c')
    with patch('torch.storage._load_from_bytes',
               lambda s: torch.load(io.BytesIO(s), map_location='cpu', weights_only=True)):
        source = pickle.loads(data)
    images = [pair[0].numpy() for pair in source['diffractions_error_matrix']]
    masks = np.stack([m.numpy() for m in source['binary_masks']])
    names = source['crystal_structure']
    sub = output/'SwinWNet'
    sub.mkdir(exist_ok=True)
    file = sub/'named-intensities.pkl'
    support = sub/'manual-support.npy'
    pd.DataFrame({'Crystal': names, 'Matrix': images}).to_pickle(file)
    np.save(support, masks)
    _, blind = run_case(file, sub/'automatic')
    _, guided = run_case(file, sub/'with-manual-bands', support)
    stats = []
    for i, (name, image, mask) in enumerate(zip(names, images, masks)):
        intervals = reference_intervals(mask)
        midpoints = (CENTERS[intervals[:,0]] + CENTERS[intervals[:,1]-1])/2
        old = detect(image)[1].d_peak_A.to_numpy()
        for method, centers in [('previous', old), ('automatic', blind.d_peak_A[blind.row==i].to_numpy()),
                                ('with_manual_bands', guided.d_peak_A[guided.row==i].to_numpy())]:
            for low in [True, False]:
                selected = intervals[(midpoints < 1) == low]
                hit = [np.any((centers >= CENTERS[l]-STEP/2) & (centers <= CENTERS[r-1]+STEP/2))
                       for l,r in selected]
                outside = sum(not np.any((CENTERS[intervals[:,0]]-STEP/2 <= d)
                                    & (CENTERS[intervals[:,1]-1]+STEP/2 >= d))
                              for d in centers[(centers<1)==low])
                stats.append(dict(crystal=name, method=method, region='low' if low else 'high',
                                  manual_bands=len(hit), bands_hit=sum(hit), outside_all_bands=outside))
    pd.DataFrame(stats).to_csv(output/'manual-check.csv', index=False)


def controls(output):
    rows = []
    for shape in [(250,480),(512,512)]:
        d,_ = geometry(shape)
        for v in [0, 100]:
            target, peaks, _ = generative_target(np.full(shape,v))
            assert not len(peaks) and not target.any()
        for seed in range(24, 48):
            noise = np.random.default_rng(seed).normal(100,20,shape).clip(0)
            for mode, centers in [('previous',detect(noise)[1].d_peak_A),
                                  ('automatic',generative_target(noise)[1].d_peak_A)]:
                rows.append(dict(ny=shape[0],seed=seed,method=mode,
                                 false_low=sum(centers < 1), false_high=sum(centers >= 1)))
        x = np.full(shape, 8.)
        for center,height,sigma in [(.65,20,.017),(.79,30,.022),(.85,17,.018),
                                   (1.,12,.013),(1.34,10,.020),(1.35,7,.020),(1.7,100,.035)]:
            x += height*np.exp(-.5*((d-center)/sigma)**2)
        mat, bands, p = generative_target(x)
        assert len(bands)==6 and sum(abs(bands.d_peak_A-1.)<.015)==1
        pair=bands[(bands.d_peak_A>.77)&(bands.d_peak_A<.87)]
        assert len(pair)==2 and pair.group_id.nunique()==1
        lo,hi=pair.apex_bin.to_numpy()
        trough=p.shape_unit.iloc[lo:hi+1].min()
        assert 0 < trough < .95
        np.testing.assert_allclose(bands.height_ratio, generative_target(x*3)[1].height_ratio,rtol=3e-6)
        cropped=bands[(bands.d_peak_A>1.3)&(bands.d_peak_A<1.38)]
        assert len(cropped)==1
        p.to_csv(output/f'doublet-{shape[0]}.csv',index=False)
    pd.DataFrame(rows).to_csv(output/'noise-check.csv',index=False)


def repeat_low_d(output, events):
    """Compare measured local maxima on two independent LaBr3 simulations."""
    ny, nx = map(int, events['shape'])
    index = events['y'].astype(int) * nx + events['x'].astype(int)
    image = np.bincount(index, weights=events['w'], minlength=ny*nx).reshape(ny, nx)
    d, bins = geometry(image.shape)
    repeat, _ = bank_profiles(image, bins, d <= 7.5)
    local_tops = find_peaks(repeat)[0]
    profile = pd.read_csv(output/'LaBr3/profile-000.csv')
    peaks = pd.read_csv(output/'LaBr3/peaks.csv')
    weak = peaks.loc[peaks.d_peak_A < 1., ['peak_id','apex_bin','d_peak_A','height_ratio']].copy()
    nearest = np.array([local_tops[np.argmin(abs(local_tops - p))] for p in weak.apex_bin], dtype=int)
    weak['repeat_d_A'] = CENTERS[nearest]
    weak['offset_bins'] = nearest - weak.apex_bin
    weak.to_csv(output/'LaBr3/repeat-low-d.csv', index=False)
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7.3), layout='constrained')
    lo, hi = .65, 1.02
    zoom = profile.d_A.between(lo, hi)
    for curve, name, color in [(profile.I_per_pixel_smoothed, 'Карта для разметки', '#195979'),
                               (repeat, 'Независимая симуляция', '#ad5128')]:
        axes[0].plot(profile.d_A[zoom], curve[zoom]/curve[zoom].max(), label=name, color=color)
    for center in weak.d_peak_A:
        for ax in axes:
            ax.axvline(center, color='#62666a', ls=':', alpha=.5, lw=.9)
    axes[0].set(title='LaBr₃ · слабые максимумы в двух расчётах McStas', ylabel='I(d) на пиксель¹')
    axes[0].legend(fontsize=9)
    axes[1].plot(profile.d_A[zoom], profile.shape_unit[zoom], color='#14614b', marker='.', ms=3)
    axes[1].set(ylabel='Высота в разметке', ylim=(-.08, 1.12))
    axes[2].scatter(weak.d_peak_A, weak.height_ratio, color='#195979', s=30)
    axes[2].vlines(weak.d_peak_A, 0, weak.height_ratio, color='#195979')
    axes[2].set(xlim=(lo, hi), ylim=(0, max(.3, 1.2*weak.height_ratio.max())),
                xlabel='Межплоскостное расстояние d, Å', ylabel='Пиковая I / Iₘₐₓ²')
    for r in weak.itertuples():
        axes[2].annotate(f'{r.d_peak_A:.3f} Å', (r.d_peak_A, r.height_ratio),
                         xytext=(0, 7), textcoords='offset points', ha='center', fontsize=9)
    fig.supxlabel('¹ Каждый профиль приведён к своему максимуму в окне.     '
                  '² Высоты отнесены к сильнейшему пику всей карты.', fontsize=9)
    fig.savefig(output/'LaBr3-low-d.png', dpi=150)
    plt.close(fig)


def plot_example(output):
    p=pd.read_csv(output/'LaBr3/profile-000.csv')
    peaks=pd.read_csv(output/'LaBr3/peaks.csv')
    raw=pd.read_pickle(ROOT/'new-elements/LaBr3/raw-500M-split16/LaBr3/000.pkl').Matrix.iloc[0]
    old=detect(raw)[1]
    row=pd.read_pickle(output/'LaBr3/generation_targets.pkl').iloc[0]
    fig,axes=plt.subplots(2,2,figsize=(13,7.8),layout='constrained')
    ax=axes[0,0]
    ax.plot(p.d_A,p.I_per_pixel_smoothed,color='#263c53',lw=1.6)
    for r in old.itertuples():
        if r.d_peak_A<1: ax.axvspan(r.d_low_A,r.d_high_A,color='#718096',alpha=.25)
    weak=peaks[peaks.d_peak_A<1]
    ax.scatter(weak.d_peak_A,weak.I_per_pixel_peak,color='#bd4818',s=30,zorder=3,label='Новые метки')
    ax.set(xlim=(.65,1.008),ylim=(0,4.6),title='LaBr₃ · поиск в области d < 1 Å',ylabel='Интенсивность на пиксель',xlabel='d, Å')
    ax.plot([],[],c='#b5bac0',lw=7,label='Прежние интервалы');ax.legend(fontsize=8,loc='upper left')
    ax=axes[0,1]
    doublet=pd.read_csv(output/'doublet-512.csv')
    ax.plot(doublet.d_A,doublet.shape_unit,color='#007658',lw=2,label='Целевая форма')
    raw=doublet.I_per_pixel_smoothed-8
    ax.plot(doublet.d_A,raw/raw[doublet.d_A.between(.75,.89)].max(),color='#315981',ls='--',label='Измеренная форма над фоном')
    ax.set(xlim=(.72,.92),ylim=(-.02,1.08),xlabel='d, Å',ylabel='Относительная высота',title='Контрольный дублет · общая впадина сохранена');ax.legend(fontsize=8)
    for ax,im,title in zip(axes[1],[row.Matrix,row.Matrix_native_shape],
                           ['LaBr₃ · профиль пика вдоль дуги','LaBr₃ · измеренные интенсивности внутри дуг']):
        ax.imshow(im,vmin=0,vmax=1,origin='lower',extent=(-170,170,.1,10),aspect='auto',cmap='magma',interpolation='nearest')
        ax.set(xlabel='Угол детектора, °',ylabel='Длина волны, Å',title=title)
    fig.savefig(output/'comparison.png',dpi=150)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--published-test',type=Path)
    args=parser.parse_args()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    lab=ROOT/'new-elements/LaBr3'
    cases=[(p.parent.name,p,ROOT/'pilot512-events') for p in sorted((ROOT/'pilot512-raw').glob('*/000.pkl'))]
    cases.append(('LaBr3',lab/'raw-500M-split16/LaBr3/000.pkl',lab/'control-500M'))
    stats=[]
    for name,file,events_dir in cases:
        sub=out/'pilot'/name if name!='LaBr3' else out/name
        dataset,peaks=run_case(file,sub)
        img=pd.read_pickle(file).Matrix.iloc[0]
        old,bands,_=detect(img)
        profile=pd.read_csv(sub/'profile-000.csv')
        d,b=geometry(img.shape)
        mask=(d<=7.5)&(profile.peak_id.to_numpy()[b]>0)
        with np.load(events_dir/(name+'.npz')) as ev:
            if name == 'LaBr3':
                repeat_low_d(out, ev)
            for mode,m,bb in [('previous',old,bands),('automatic',mask,peaks)]:
                lines,background=score(name,m,ev)
                stats.append(dict(crystal=name,method=mode,peaks=len(bb),
                                  peaks_low=sum(bb.d_peak_A<1),tested=len(lines),
                                  found=sum(l['detected'] for l in lines),background_fraction=background))
    pd.DataFrame(stats).to_csv(out/'simulation-check.csv',index=False)
    if args.published_test:
        manual_checks(args.published_test,out)
    controls(out)
    plot_example(out)


if __name__=='__main__':
    main()
