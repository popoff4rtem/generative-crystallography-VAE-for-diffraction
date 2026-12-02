"""Generate portable C for the published McStas 3.5.1 geometry, with ray-local GPU state."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from generate import discover, instrument

BASE_SHA = 'f69d8678ea210d8a8b518f3120e17e5decf2779804fd021cbbb901f2a267af59'


def replace_one(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f'Unexpected McStas 3.5.1 source at {old!r}')
    return src.replace(old,new)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    instrument_text = instrument('512',16)
    if hashlib.sha256(instrument_text.encode()).hexdigest() != BASE_SHA:
        raise ValueError('Geometry differs from the MnO reference')
    mcrun,resources,env = discover()
    if '3.5.1' not in subprocess.check_output([mcrun,'--version'],env=env,text=True,stderr=subprocess.STDOUT):
        raise ValueError('Use the reference McStas 3.5.1 code generator')
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)
        instr=tmp/'Diffraction_imshow.instr'
        instr.write_text(instrument_text)
        subprocess.run([mcrun,'-c','-n','0',instr.name],cwd=tmp,env=env,check=True,stdout=subprocess.DEVNULL)
        code = instr.with_suffix('.c').read_text()
    # Original EXTEND wrote the pulse index to a shared global. Keep both RNG calls in order.
    code = replace_one(code,'T = floor(rand01()*source_pulse_number);\nt = rand01()*pulse_length*1e-6 + T*1/source_freq;',
                       'double ray_pulse = floor(rand01()*2.0);\nt = rand01()*_instrument_var._parameters.pulse_us*1e-6 + ray_pulse*1/60.0;')
    # Preserve the CPU cache, while giving each GPU ray its own coherent cross section.
    sig = 'Nq = calc_xsect(v, line_info.q_v, line_info.my_s_v2, line_info.count, &line_info.my_s_v2_sum, &line_info);'
    code = replace_one(code,sig,'#ifdef OPENACC\n      double ray_sum;\n      '+sig.replace('&line_info.my_s_v2_sum','&ray_sum')+'\n      #else\n      '+sig+'\n      #endif')
    expr = 'my_s = line_info.my_s_v2_sum/(v*v)+line_info.my_inc;'
    code = replace_one(code,expr,'#ifdef OPENACC\n      '+expr.replace('line_info.my_s_v2_sum','ray_sum')+'\n      #else\n      '+expr+'\n      #endif')
    # Magnetic-only tally: preserve full attenuation and weight accepted coherent rays
    # by the magnetic fraction of their selected reflection. Match PowderN's Q sorting.
    code = replace_one(code,'double F2;                  /* Value of structure factor */',
                       'double mag_fraction;\ndouble F2;                  /* Value of structure factor */')
    code = replace_one(code,'double *w_v,*q_v, *my_s_v2;',
                       'double *mag_v; int mag_only;\n  double *w_v,*q_v, *my_s_v2;')
    code = replace_one(code,'i = read_line_data(reflections, &line_info);',
                       'line_info.mag_only = getenv("MCSTAS_MAGNETIC_TALLY") != NULL;\n    i = read_line_data(reflections, &line_info);')
    code = replace_one(code,'list[list_count].F2= F2;', '''list[list_count].F2= F2;
      list[list_count].mag_fraction = 0;
      if (info->mag_only) {
        if (sTable.columns != 8 || !sTable.header || !strstr(sTable.header, "magnetic_jF2"))
          exit(fprintf(stderr,"Missing nuclear and magnetic columns in LAZ"));
        double nuclear = Table_Index(sTable,i,6), magnetic = Table_Index(sTable,i,7);
        if (F2<=0 || nuclear<0 || magnetic<0 || fabs(nuclear+magnetic-F2)>1e-8*F2)
          exit(fprintf(stderr,"Inconsistent partial scattering powers"));
        list[list_count].mag_fraction = fmin(1.0,magnetic/F2);
      }''')
    code = replace_one(code,'line_info.q_v = malloc(line_info.count*sizeof(double));',
                       'line_info.mag_v = malloc(line_info.count*sizeof(double));\n    if (!line_info.mag_v) exit(1);\n    line_info.q_v = malloc(line_info.count*sizeof(double));')
    code = replace_one(code,'line_info.q_v[i] = L[i].q*K2V;',
                       'line_info.mag_v[i] = L[i].mag_fraction;\n      line_info.q_v[i] = L[i].q*K2V;')
    code = replace_one(code,'double d_phi_thread = d_phi;', 'double ray_mag_fraction=0;\n  double d_phi_thread = d_phi;')
    code = replace_one(code,'if (line_info.w_v[line])','if (line_info.mag_only) ray_mag_fraction=line_info.mag_v[line];\n          if (line_info.w_v[line])')
    code = replace_one(code,'p *= pmul;', 'p *= pmul;\n      if (line_info.mag_only) p *= ray_mag_fraction;')
    code = replace_one(code,'free(line_info.q_v);','free(line_info.mag_v);\n  free(line_info.q_v);')
    # Only affects default search and diagnostic paths; sample.laz is always given explicitly.
    code = code.replace(str(resources).rstrip('/'),'./mcstas-resources')
    (args.out/'Diffraction_imshow.c').write_text(code)
    (args.out/'Diffraction_imshow.instr').write_text(instrument_text)


if __name__ == '__main__':
    main()
