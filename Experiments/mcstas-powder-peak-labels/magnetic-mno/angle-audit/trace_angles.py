"""Follow the same MnO neutrons from PowderN to the cylindrical detector (serial McStas 3.5.1)."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
from generate import detector, discover, instrument

# Only store rays for the two magnetic families used in the published comparison.
# Adding this observer does not draw random numbers or alter neutron state.
AT_REFLECTION = """
audit_d = 2*PI*K2V / line_info.q_v[line];
audit_before[0]=vx; audit_before[1]=vy; audit_before[2]=vz;
audit_point[0]=x; audit_point[1]=y; audit_point[2]=z;
"""
AT_DETECTOR = """
if (!strcmp(Vars->compcurname, "Detector") &&
    (audit_d > 5.0 || (audit_d > 2.02 && audit_d < 2.04))) {
    static FILE *audit_file;
    if (!audit_file) audit_file = fopen("rays.bin", "wb");
    if (!audit_file) abort();
    double row[] = {pp, audit_d, i, j, _particle->x, _particle->y, _particle->z,
                    _particle->vx, _particle->vy, _particle->vz,
                    audit_before[0], audit_before[1], audit_before[2],
                    audit_point[0], audit_point[1], audit_point[2], 2*PI*K2V};
    if (fwrite(row, sizeof(double), 17, audit_file) != 17) abort();
}
"""


def insert_before(code, anchor, content):
    if code.count(anchor) != 1:
        raise ValueError(f'Unsupported McStas version at {anchor}')
    return code.replace(anchor, content + '\n' + anchor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    mcrun, _, env = discover()
    reference = HERE.parent
    with tempfile.TemporaryDirectory() as td:
        build = Path(td)
        name = 'Diffraction_imshow'
        source = build / f'{name}.instr'
        source.write_text(instrument('512', 16))
        with (out / 'build.log').open('w') as log:
            def compile_instrument(flags):
                subprocess.run([mcrun, *flags, '-n', '0', source.name], cwd=build, env=env,
                               check=True, stdout=log, stderr=subprocess.STDOUT)
            compile_instrument(['-c'])
            exe = build / f'{name}.out'
            exe.unlink()
            cfile = build / f'{name}.c'
            code = insert_before(cfile.read_text(), 'if(intersect && t3 >0)', 'audit_d = 0;')
            code = insert_before(code, 'if (line_info.w_v[line])', AT_REFLECTION)
            code = insert_before(code, 'double p2 = pp*pp;\n            #pragma acc atomic', AT_DETECTOR)
            cfile.write_text('static double audit_d, audit_before[3], audit_point[3];\n' + code)
            compile_instrument([])

        def trace(seed):
            job = out / str(seed)
            job.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=job) as td_run:
                run = Path(td_run)
                (run / 'sample.laz').symlink_to(reference / 'MnO_2K.laz')
                with (job / 'trace.log').open('w') as log:
                    subprocess.run([exe, f'--seed={seed}', '--ncount=150000000', '--dir=det',
                                    'sample=sample.laz', 'pulse_us=300.0'], cwd=run,
                                   env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
                monitor, = (run / 'det').glob('Detector*.th_L')
                intensity, _, _ = detector(monitor, (512, 512))
                with np.load(reference / 'four-runs.npz') as maps:
                    np.testing.assert_array_equal(intensity, maps[maps.files[seed-9201]])
                (run / 'rays.bin').replace(job / 'rays.bin')
                print(f'{seed}: all 262144 intensity bins match the released run', flush=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(trace, range(9201, 9205)))


if __name__ == '__main__':
    main()
