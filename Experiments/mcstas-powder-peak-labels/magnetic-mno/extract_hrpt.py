"""Read observed vector markers, using line ticks (not the calculated traces) for calibration."""
import sys
from pathlib import Path
import csv, hashlib
import numpy as np
import pdfplumber
out=Path(__file__).resolve().parent
for letter,temp in zip('abc',[2,100,125]):
    src=Path(sys.argv[1])/f'gar5002fig4{letter}.pdf'
    with pdfplumber.open(src) as doc:
        page=doc.pages[0]
        xs=sorted({round(l['x0'],4) for l in page.lines if 4<l['height']<7 and l['width']<.01})
        ys=sorted({round(l['top'],4) for l in page.lines if 4<l['width']<7 and l['height']<.01 and l['x0']<70},reverse=True)
        assert len(xs)==8
        fx=np.polyfit(xs,np.arange(20,161,20),1)
        fy=np.polyfit(ys,np.arange(-2,2*len(ys)-2,2)*10000.,1)
        marks=[c for c in page.curves if c['non_stroking_color']==(1,0,0) and len(c['pts'])==6]
        data=np.array([(np.polyval(fx,(c['x0']+c['x1'])/2),np.polyval(fy,(c['top']+c['bottom'])/2)) for c in marks])
        # The legend has one extra red dot far from the monotonic observed series.
        obs=data[np.r_[True,np.diff(data[:,0])>0]]
        order=np.argsort(obs[:,0]);obs=obs[order]
        # Only the regular scan grid belongs to observed points.
        step=.05;near=abs((obs[:,0]-obs[0,0])/step-np.round((obs[:,0]-obs[0,0])/step))<.08
        obs=obs[near]
        assert len(obs)>2900 and np.allclose(np.diff(obs[:,0])/.05,np.round(np.diff(obs[:,0])/.05),atol=.004) and np.all(np.diff(obs[:,0])>.049), (letter,len(obs),step)
        np.savetxt(out/f'HRPT-{temp}K.csv',obs,delimiter=',',header='two_theta_deg,observed_counts',comments='',fmt=['%.5f','%.2f'])
        print(temp,len(obs),obs[0],obs[-1],hashlib.sha256(src.read_bytes()).hexdigest())
