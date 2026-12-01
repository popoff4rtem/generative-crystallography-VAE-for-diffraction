"""Transport on the original powder instrument. One atomic DataFrame per scan."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
STATS = [10_000_000, 20_000_000, 50_000_000, 100_000_000, 200_000_000, 500_000_000]
PULSES = np.linspace(10, 300, 20).tolist()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def discover():
    binary = os.getenv('MCRUN') or shutil.which('mcrun')
    if not binary:
        apps = Path('/Applications')
        candidates = [p for pattern in ('*/bin/mcrun', 'mcstas/*/bin/mcrun')
                      for p in apps.glob('McStas*.app/Contents/Resources/' + pattern)]
        if len(candidates) != 1:
            raise ValueError('Set MCRUN to the mcrun executable of the desired installation')
        binary = candidates[0]
    binary = Path(binary).resolve(strict=True)
    prefix = binary.parent.parent
    search = [Path(os.environ['MCSTAS'])] if 'MCSTAS' in os.environ else [
        prefix / 'share/mcstas/resources', prefix, prefix / 'resources']
    resources = next((p for p in search if (p / 'samples/PowderN.comp').is_file()), None)
    if not resources:
        raise ValueError('Set MCSTAS to the directory containing samples/PowderN.comp')
    env = dict(os.environ, MCSTAS=str(resources), OMP_NUM_THREADS='1')
    # Conda McStas packages expand compiler flags against their own prefix.
    if (prefix / 'conda-meta').is_dir():
        env['CONDA_PREFIX'] = str(prefix)
    python_dir = os.getenv('MCRUN_PYTHON_DIR')
    if not python_dir and importlib.util.find_spec('yaml'):
        python_dir = str(Path(sys.executable).parent)
    env['PATH'] = os.pathsep.join(filter(None, [python_dir,
                                              str(binary.parent), env['PATH']]))
    return binary, resources, env


GRIDS = {'legacy': (250, 480), '512': (512, 512)}


def instrument(grid, sample_split=1):
    source = (ROOT/'Diffraction_imshow.instr').read_text()
    old = 'bins = 480 lambda limits = [0.1 10]] bins 250'
    if source.count(old) != 1:
        raise ValueError('Unexpected detector definition')
    if sample_split < 1:
        raise ValueError('Sample split must be positive')
    if sample_split > 1:
        component = 'COMPONENT powdern = PowderN('
        if source.count(component) != 1:
            raise ValueError('Unexpected powder component')
        source = source.replace(component, f'SPLIT {sample_split} {component}')
    ny, nx = GRIDS[grid]
    return source.replace(old, f'bins = {nx} lambda limits = [0.1 10]] bins {ny}')


def detector(path, shape=None):
    header = {}
    with path.open() as f:
        for line in f:
            if not line.startswith('#'):
                break
            key, sep, value = line[2:].partition(':')
            if sep:
                header[key] = value.strip()
    expected = {'component': 'Detector', 'xlabel': 'Longitude [deg]',
                'ylabel': 'Wavelength [Angs]', 'variables': 'I I_err N'}
    if any(header.get(k) != v for k, v in expected.items()) or (
        list(map(float, header['xylimits'].split())) != [-170, 170, .1, 10]
        or not re.fullmatch(r'array_2d\(\d+,\s*\d+\)', header['type'])):
        raise ValueError(f'Unexpected detector coordinates in {path}')
    nx, ny = map(int, re.findall(r'\d+', header['type'].split('(')[1]))
    if (ny,nx) not in GRIDS.values() or (shape and (ny,nx) != shape):
        raise ValueError(f'Unexpected detector shape {(ny,nx)}')
    data = np.loadtxt(path)
    if data.shape != (3*ny, nx) or not np.isfinite(data).all() or data.min() < 0:
        raise ValueError(f'Invalid detector blocks in {path}')
    return data.reshape(3, ny, nx)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--legacy', action='store_true')
    src.add_argument('--samples', nargs='+', type=Path)
    src.add_argument('--list', type=Path, help='One reflection path per line, relative to the list')
    ap.add_argument('--grid', choices=GRIDS, default='512')
    ap.add_argument('--sample-split', type=int, default=1,
                    help='Weighted scattering trials per incoming ray at PowderN')
    ap.add_argument('--workers', type=int, default=1, help='Concurrent single-core simulations')
    ap.add_argument('--ncount', type=int, nargs='+', default=STATS)
    ap.add_argument('--pulse', type=float, nargs='+', default=PULSES)
    ap.add_argument('--replicates', type=int, default=1)
    ap.add_argument('--seed', type=int, default=12345)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--keep-monitor', action='store_true')
    ap.add_argument('--plan', action='store_true')
    args = ap.parse_args()
    if args.legacy:
        samples = [ROOT/'legacy'/s for s in (ROOT/'legacy.txt').read_text().splitlines()]
    elif args.list:
        samples = [args.list.parent / s.strip() for s in args.list.read_text().splitlines() if s.strip()]
    else:
        samples = args.samples
    samples = [p.resolve(strict=True) for p in samples]
    if not samples or len({p.stem for p in samples}) != len(samples):
        ap.error('Sample stems must be unique, list must be nonempty')
    settings = list(product(args.ncount, args.pulse))
    count = len(samples) * len(settings) * args.replicates
    if (args.workers < 1 or args.sample_split < 1 or args.replicates < 1 or min(args.ncount) < 1 or len(set(settings)) != len(settings)
            or not all(math.isfinite(x) and x > 0 for x in args.pulse)
            or not 0 < args.seed <= 2**31-count):
        ap.error('Invalid worker count, seed range or scan settings')
    settings *= args.replicates
    print(f'{len(samples)} samples x {len(settings)} scans = {count}; '
          f'{min(args.workers,len(samples))} workers', flush=True)
    if args.plan:
        return
    binary, resources, env = discover()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out/'.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    instr = ROOT/'Diffraction_imshow.instr'
    source = instrument(args.grid, args.sample_split)
    ny, nx = GRIDS[args.grid]
    manifest = dict(instrument_sha256=hashlib.sha256(source.encode()).hexdigest(), mcrun=str(binary),
                    version=subprocess.check_output([binary, '--version'], env=env,text=True).strip(),
                    resources=str(resources), samples=[dict(path=str(p),sha256=digest(p)) for p in samples],
                    ncount=args.ncount, pulse_us=args.pulse, first_seed=args.seed,
                    keep_monitor=args.keep_monitor, axes=['lambda_A','longitude_deg'],
                    edges=[[0.1,10,ny],[-170,170,nx]])
    if args.replicates != 1:
        manifest['replicates'] = args.replicates
    if args.sample_split != 1:
        manifest['sample_split'] = args.sample_split
    conf = out/'run.json'
    if conf.exists() and json.loads(conf.read_text()) != manifest:
        raise ValueError('Output belongs to a different plan. Choose a new directory.')
    tmpconf = out/'run.json.tmp'
    tmpconf.write_text(json.dumps(manifest, indent=2))
    tmpconf.replace(conf)
    with tempfile.TemporaryDirectory(prefix='mcstas-build-') as td:
        build = Path(td)
        (build/instr.name).write_text(source)
        with (out/'build.log').open('w') as log:
            subprocess.run([binary, '-c', '-n', '0', instr.name], cwd=build, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        exe = build/(instr.stem+'.out')
        if not exe.is_file():
            raise RuntimeError(f'Compilation failed, see {out}/build.log')

        def simulate(entry):
            index, sample = entry
            group = out/sample.stem
            group.mkdir(exist_ok=True)
            for j, (n, pulse) in enumerate(settings):
                job = group/f'{j:03d}.pkl'
                if job.exists():
                    continue
                seed = args.seed + index*len(settings) + j
                with tempfile.TemporaryDirectory(dir=group, prefix='scan-') as wd:
                    work = Path(wd)
                    (work/'sample.laz').symlink_to(sample)
                    cmd = [exe, f'--seed={seed}', f'--ncount={n}', '--dir=det',
                           'sample=sample.laz', f'pulse_us={pulse!r}']
                    logfile = group/f'{j:03d}.log'
                    with logfile.open('w') as log:
                        subprocess.run(cmd, cwd=work, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, check=True)
                    logtext = logfile.read_text()
                    if not re.search(r'Read [1-9]\d* reflections', logtext):
                        raise ValueError(f'PowderN did not load sample, see {logfile}')
                    monitor, = (work/'det').glob('Detector*.th_L')
                    intensity, _, _ = detector(monitor,(ny,nx))
                    row = {'Matrix':intensity.copy(), 'Crystal':f'"{sample.name}"',
                           'Stats':float(n), 'Pulce duration':pulse}
                    pd.DataFrame([row]).to_pickle(work/'row.pkl', protocol=4)
                    if args.keep_monitor:
                        monitor.replace(group/f'{j:03d}.th_L')
                    (work/'row.pkl').replace(job)
            print(sample.stem, flush=True)

        # External McStas processes do the CPU work. The Python threads only supervise.
        with ThreadPoolExecutor(max_workers=min(args.workers,len(samples))) as pool:
            for _ in pool.map(simulate, enumerate(samples)):
                pass


if __name__ == '__main__':
    main()
