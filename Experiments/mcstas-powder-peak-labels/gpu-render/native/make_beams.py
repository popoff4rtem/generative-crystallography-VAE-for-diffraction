"""Write sample-frame phase space from the official McStas beamline, before any sample physics."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
sys.path.insert(0,str(PROJECT))
from generate import discover, instrument

NCOUNT=150_000_000
SEEDS=(715000,715001,715002,715003,715004)
HOOK="""static FILE *beam_stream;
    if (!beam_stream) beam_stream=fopen("beam.raw","wb");
    double beam_row[]={x,y,z,vx,vy,vz,p};
    if (!beam_stream || fwrite(beam_row,sizeof(double),7,beam_stream)!=7) abort();
    ABSORB;
"""


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    mcrun,_,env=discover()
    with tempfile.TemporaryDirectory() as td:
        build=Path(td);instr=build/'Diffraction_imshow.instr'
        instr.write_text(instrument('512',1))  # sample split is performed by the CUDA kernel
        def compile_instrument(flags):
            subprocess.run([mcrun,*flags,'-n','0',instr.name],cwd=build,env=env,check=True,
                           stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        compile_instrument(['-c'])
        exe=instr.with_suffix('.out');exe.unlink()
        source=instr.with_suffix('.c');code=source.read_text()
        anchor='double d_phi_thread = d_phi;'
        assert code.count(anchor)==1
        source.write_text(code.replace(anchor,HOOK+'\n'+anchor))
        compile_instrument([])
        def run(seed):
            with tempfile.TemporaryDirectory() as tmp:
                subprocess.run([exe,f'--seed={seed}',f'--ncount={NCOUNT}','--dir=det',
                                'pulse_us=300','sample='+str(PROJECT/'magnetic-mno'/'MnO_2K.laz')],cwd=tmp,
                               check=True,stdout=subprocess.DEVNULL)
                data=np.fromfile(Path(tmp)/'beam.raw').reshape(-1,7)
                assert np.isfinite(data).all() and (data[:,6]>=0).all() and len(data)>100_000
                name=args.out/f'beam-{seed}.npz'
                np.savez_compressed(name,rays=data,upstream_ncount=NCOUNT,seed=seed)
                print(seed,len(data),name.stat().st_size,flush=True)
        with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(run,SEEDS))


if __name__=='__main__':main()
