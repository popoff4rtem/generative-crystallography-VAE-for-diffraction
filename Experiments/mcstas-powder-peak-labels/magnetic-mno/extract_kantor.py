"""Selected isolated solid-circle centres in Kantor, PDF pages 137,138,139.
Coordinates refer to 672 x 950 page rendering; open diamonds are excluded.
Fig 3.1.10 coordinates use the 2x crop (125,105,566,449) of that rendering.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
out=Path(__file__).resolve().parent
# Selected same-temperature positions in the two subpanels of Fig. 3.1.8.
lattice=[(167,266,301),(198,270,300),(213,270,299),(226,269,301),
         (253,265,316),(267,255,327),(278,251,330),(291,254,342),
         (304,248,370),(310,241,388),(316,231,411),
         (327,217,441),(340,221,441),(351,218,441),(372,208,441),
         (387,202,441),(394,200,441),(418,193,441),(443,184,441),
         (449,177,441),(468,175,441),(493,157,441),(504,162,441),(528,150,441)]
a=pd.DataFrame(lattice,columns=['x_px','a_y_px','alpha_y_px'])
a['T_K']=(a.x_px-165.7)*300/(546.7-165.7)
a['a_A']=4.448-(a.a_y_px-121.7)*.016/(267.4-121.7)
a['alpha_deg']=90+(441-a.alpha_y_px)*.6/(441-299)
a['case_id']=[f'cell-{j:02d}' for j in np.random.default_rng(108).permutation(len(a))]
a.to_csv(out/'Kantor-cell.csv',index=False)
requests=pd.DataFrame({'case_id':a.case_id,'formula':'MnO','a_A':a.a_A,'b_A':a.a_A,'c_A':a.a_A,
                       'alpha_deg':a.alpha_deg,'beta_deg':a.alpha_deg,'gamma_deg':a.alpha_deg})
requests.sort_values('case_id').to_csv(out/'inference-cells.csv',index=False)
# Fig. 3.1.9, manually sampled isolated filled circles, MnO only.
mag=[(198,137),(207,137),(217,138),(228,139),(238,139),(249,142),(260,147),
     (271,152),(282,160),(292,166),(298,172),(304,179),(309,188),
     (313,198),(318,211),(320,220),(324,275),(335,345),(355,345),(386,345)]
b=pd.DataFrame(mag,columns=['x_px','y_px']);b['T_K']=(b.x_px-195.8)*300/(522.7-195.8)
b['M_over_M0']=(344.9-b.y_px)/(344.9-137.1);b['relative_magnetic_area']=b.M_over_M0**2
b.to_csv(out/'Kantor-order.csv',index=False)
pairs=[(166,588),(336,571),(471,469),(494,450),(515,421),(528,422),
       (550,399),(571,355),(589,351),(589,341),(603,327),(620,324),
       (623,309),(638,298),(648,281),(660,261),(677,261)]
c=pd.DataFrame(pairs,columns=['x_crop','y_crop'])
c['M_over_M0']=(c.x_crop-166)/(674.5-166)
c['delta_alpha_deg']=(588.5-c.y_crop)*.7/(588.5-196.5)
c['relative_magnetic_area']=c.M_over_M0**2
c.to_csv(out/'Kantor-cell-vs-order.csv',index=False)
fig,ax=plt.subplots(1,3,figsize=(13,4),layout='constrained')
ax[0].plot(a.T_K,a.a_A,'o-',ms=3);ax[0].set(xlabel='T, K',ylabel='a, Å',title='Псевдокубическая ячейка')
ax[1].plot(b.T_K,b.relative_magnetic_area,'o-',ms=3);ax[1].set(xlabel='T, K',ylabel='(M/M₀)²',title='Относительная магнитная площадь')
ax[2].scatter(c.delta_alpha_deg,c.relative_magnetic_area,s=20);ax[2].set(xlabel='α − 90°, градусы',ylabel='(M/M₀)²',title='Контроль для генератора')
fig.savefig(out/'lattice-control.png',dpi=150)
