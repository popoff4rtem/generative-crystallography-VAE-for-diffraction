"""Offline cross-checks for the published checkpoints, measures and split provenance."""
import json
from pathlib import Path
import numpy as np
import torch

from model import DetectorBasis, MapVAE
from motion import action
from reconstruct import read_map

HERE = Path(__file__).resolve().parent
RUN = HERE / 'run'


def read(name):
    return json.loads((RUN / name).read_text())


def checkpoint(name):
    return torch.load(RUN / (name + '.pt'), weights_only=True, map_location='cpu')


@torch.inference_mode()
def verify():
    torch.set_num_threads(4)
    with np.load(HERE / 'geometry.npz') as g:
        assert len(set(g['keys'])) == 20005
        groups = {s: set(g['keys'][g['split'] == s]) for s in np.unique(g['split'])}
    with np.load(RUN / 'basis.npz') as basis:
        assert len(set(basis['training_keys'])) == 1536
        assert set(basis['training_keys']) <= groups['train']
        assert basis['pixel_code'].shape == (512, 512)
    with np.load(RUN / 'operator-train-keys.npz') as a:
        assert len(set(a['keys'])) == 3072 and set(a['keys']) <= groups['train']
    for group, n in [('train', 640), ('validation', 80), ('test', 80)]:
        with np.load(RUN / (group + '-series.npz')) as x:
            meta = json.loads(str(x['metadata']))
            keys = {r['key'] for r in meta}
            assert len(keys) == n == len(meta) and keys <= groups[group]
            assert not any(k.endswith(('/mp-1017627', '/mp-1006256')) for k in keys)
            maps = x['labels']
            assert maps.shape == (n, 5, 1242) and maps.min() >= 0 and maps.max() <= 1
            active = (maps.max(-1) > 0).all(1)
            print(group, n, 'series,', int(active.sum()), 'with five nonempty maps')
    for scores, source, frames in [('strain-scores.npz', 'strain-test.json', 3),
                                   ('one-map-scores.npz', 'one-map.json', 4)]:
        summary = read(source)
        with np.load(RUN / scores) as a:
            assert json.loads(str(a['metadata'])) == meta
            assert np.array_equal(a['active'], active)
            for axis in ['isotropic', 'a-only']:
                mask = np.array([r['axis'] == axis for r in meta])
                for subset, use in [(axis, mask), (axis+'_nonempty', mask & active)]:
                    for name, values in summary[subset].items():
                        if name in ('n_structures', 'paired_delta_ssim'):
                            continue
                        x = a[name][use]
                        assert x.shape == (int(use.sum()), frames, 6) and np.isfinite(x).all()
                        assert np.isclose(x[:, :, 1].mean(), values['ssim'])
                        assert np.isclose(-10*np.log10(x[:, :, 0].mean()), values['psnr'])
                        ref, pred, matched, err = x[:, :, 2:].sum((0, 1))
                        assert np.isclose(matched/pred, values['precision'])
                        assert np.isclose(matched/ref, values['recall'])
                        assert np.isclose(err/matched, values['mean_abs_d_A'])
    test = {**read('test.json'), **read('path-test.json'), **read('split-test.json')}
    basis = DetectorBasis.load(RUN / 'basis.npz', 'cpu')
    operators = checkpoint('operators')
    original = read_map(RUN / 'example-input.npz', 'cpu')
    examples = np.load(RUN / 'one-map-examples.npz')
    assert np.array_equal(original[0, 0].numpy().astype('f2'), examples['truth'][0, 2])
    for name, result in test.items():
        history = [json.loads(s) for s in (RUN / (name+'-history.jsonl')).read_text().splitlines()]
        best = min(history, key=lambda step: step['validation'][0])['epoch']
        snapshot = checkpoint(name)
        assert best == result['epoch'] == snapshot['epoch']
        assert len(history) == (40 if name == 'path' else 80)
        prefix = name + '-' if name in ['path', 'split'] else ''
        with np.load(RUN / (prefix+'per-map.npz')) as v:
            assert len(v['keys']) == 2035 and set(v['keys']) == groups['test']
            for title, x in [('all', v[name]), ('nonempty', v[name][v['active']])]:
                assert len(x) == result[title]['n']
                assert np.isclose(-10*np.log10(x[:, 0].mean()), result[title]['psnr'])
                assert np.isclose(x[:, 1].mean(), result[title]['ssim'])
        model = MapVAE(snapshot.get('cell_dims', 0)).eval()
        model.load_state_dict(snapshot['model'])
        args = basis, snapshot['mean'], snapshot['sd']
        code = model.encode_image(original, *args)[0]
        weights = operators['weights'][name]
        assert torch.equal(code, action(code, 0, weights))
        z = torch.cat([action(code, step, weights) for step in [-.04, -.02, .02, .04]])
        predicted = model.decode_image(z, *args)[:, 0].numpy()
        err = abs(predicted - examples[name][0]).max()
        assert err < .001, (name, err)
        print(name, 'selected epoch', best, 'max CPU vs stored CUDA example difference', float(err))
    examples.close()
    with np.load(RUN / 'mno-shifts.npz') as traces:
        for name, peaks in read('mno-test.json').items():
            indices = [0,1,3,4] if name.endswith('_one_map') or name in ('static','direct','track_direct') else [1,2,3]
            for j, peak in enumerate(('M1', 'M3')):
                values = traces[name][:, indices, j]
                error = np.abs(values - traces['reference'][:, indices, j])
                assert np.isclose(np.nanmean(error), peaks[peak]['mae'])
                assert int((np.diff(traces[name][:, :, j], axis=1)>0).all(1).sum()) == peaks[peak]['increasing_all_five']
    print('All checks passed.')


if __name__ == '__main__':
    verify()
