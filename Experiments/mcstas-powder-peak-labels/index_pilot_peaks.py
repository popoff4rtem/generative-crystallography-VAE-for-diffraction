"""Index the existing ten pilot powder profiles against independent published standards."""
import json
from pathlib import Path

import gemmi
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from d_intervals import CENTERS, STEP, geometry

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'peak-indexing'
REF = json.loads((OUT/'literature.json').read_text())
LABEL = {'single':'доминирует одно семейство', 'degenerate':'совпадающие hkl',
         'blend':'наложение', 'tentative':'неуверенно', 'background':'преобладает фон'}


def representative(hkl, ops):
    orbit = {tuple(sign*v for v in op.apply_to_hkl(hkl)) for sign in (-1, 1) for op in ops}
    # Prefer conventional nonnegative indices, then h >= k in hexagonal cells.
    return max(orbit, key=lambda a: (sum(v>=0 for v in a), a[0]>=0, a[1]>=0, a))


def family_text(hkl):
    return '('+' '.join(map(str,hkl))+')'


def index_lines(case, ref):
    arr = np.loadtxt(ROOT/'examples'/f'{case}.laz')
    f = pd.DataFrame(arr,columns=['h','k','l','j','d','F2'])
    groups = {}
    ops = gemmi.find_spacegroup_by_number(ref['spacegroup']).operations()
    cell = gemmi.UnitCell(*ref['cell_sim_axes'])
    for row in ref['lines']:
        a,b,c = row['hkl_print']
        key = {'same':(a,b,c),'aragonite':(c,a,b),'zirconia':(c,b,a)}[ref['setting']]
        row['ref_family'] = representative(key,ops)
        row['metric'] = cell.calculate_d(key)
        assert abs(row['metric']-row['d_observed_A'])/row['metric'] < .007, (case,row)
    for r in f.itertuples():
        key=round(r.d,9)
        groups.setdefault(key,[]).append((int(r.h),int(r.k),int(r.l)))
    def describe(spacing):
        hkl_list=sorted({representative(hkl,ops) for hkl in groups[spacing]},reverse=True)
        ideal=cell.calculate_d(hkl_list[0])
        printed=[row for row in ref['lines'] if row['ref_family'] in hkl_list]
        if not printed:
            # Powder data do not distinguish metrically identical hkl at one d.
            printed=[row for row in ref['lines'] if abs(row['metric']-ideal)<1e-8]
        line=printed[0] if printed else None
        return dict(hkl=' / '.join(map(family_text,hkl_list)),families=len(hkl_list),
                    d_cell_A=ideal,d_lit_A=line['d_observed_A'] if line else ideal,
                    ref_mode='table' if line else 'cell',printed_hkl=family_text(line['hkl_print']) if line else '',
                    series=line.get('series',ref['source']) if line else ref['source'])
    return np.array(sorted(groups)),describe


class Events:
    def __init__(self, path, bins, allowed, raw=None):
        with np.load(path) as e:
            x,y,w,tag=(e[k] for k in ('x','y','w','d'))
            self.seed=int(e['seed'])
            if raw is not None:
                pixels=y.astype(int)*raw.shape[1]+x
                rec=np.bincount(pixels,weights=w,minlength=raw.size).reshape(raw.shape)
                np.testing.assert_allclose(rec,raw,rtol=6e-6,atol=1e-12)
            self.bin=bins[y,x]
            self.weight=w
            self.spacing, self.label=np.unique(tag,return_inverse=True)
            nonzero=self.spacing>0
            idx=np.searchsorted(allowed,self.spacing[nonzero]).clip(1,len(allowed)-1)
            closer=abs(allowed[idx-1]-self.spacing[nonzero])<abs(allowed[idx]-self.spacing[nonzero])
            closest=allowed[idx-closer.astype(int)]
            np.testing.assert_allclose(closest,self.spacing[nonzero],rtol=0,atol=6e-10)
            self.spacing[nonzero]=closest
            self.valid=geometry(raw.shape if raw is not None else tuple(e['shape']))[0][y,x]<=7.5

    def shares(self,center,raw_bin=False):
        delta=self.bin-center
        sigma=np.hypot(.007,.006*CENTERS[center])/STEP
        width=int(np.ceil(4*np.hypot(.007,.006*CENTERS).max()/STEP))
        mask=self.valid & ((delta==0) if raw_bin else (abs(delta)<=width))
        weight=self.weight[mask]
        if not raw_bin:
            weight=weight*np.exp(-.5*(delta[mask]/sigma)**2)
        sums=np.bincount(self.label[mask],weights=weight,minlength=len(self.spacing))
        total=sums.sum()
        neff=total**2/np.dot(weight,weight) if total else 0
        return dict(zip(self.spacing,sums/total if total else sums)), neff


def analyze(case, ref):
    raw=pd.read_pickle(ROOT/'pilot512-raw'/case/'000.pkl').Matrix.iloc[0]
    _,bins=geometry(raw.shape)
    allowed,describe=index_lines(case,ref)
    original=Events(ROOT/'pilot512-input-events'/f'{case}.npz',bins,allowed,raw)
    repeat=Events(ROOT/'pilot512-events'/f'{case}.npz',bins,allowed)
    assert original.seed!=repeat.seed
    folder=ROOT/'labeling-generative/pilot'/case
    peaks=pd.read_csv(folder/'peaks.csv')
    detail, summary=[],[]
    for p in peaks.itertuples():
        shares,neff=original.shares(p.apex_bin)
        independent,nrep=repeat.shares(p.apex_bin)
        dot=int(np.argmin(abs(CENTERS-p.d_I_sum_peak_A)))
        at_dot,ndot=original.shares(dot,True)
        dot_tag=max(at_dot,key=at_dot.get)
        dot_info=describe(dot_tag) if dot_tag else None
        bragg=sorted([d for d in shares if d>0 and shares[d]>0],key=shares.get,reverse=True)
        top=bragg[0]
        rep_lead=max(independent,key=independent.get)
        alt=shares[bragg[1]] if len(bragg)>1 else 0
        chosen=[d for d in bragg if shares[d]>=.10 or d==top]
        bs=shares.get(0.,0.)
        top_row=describe(top)
        if bs>=.5: status='background'
        elif alt>=.15: status='blend'
        elif shares[top]>=.70 and top==rep_lead and independent.get(top,0)>=.50 and min(neff,nrep)>=10:
            status='degenerate' if top_row['families']>1 else 'single'
        else: status='tentative'
        for d in sorted(set(shares)|set(independent)|set(at_dot)):
            if max(shares.get(d,0),independent.get(d,0),at_dot.get(d,0)) < 1e-6: continue
            info=describe(d) if d else dict(hkl='фон',families=0)
            detail.append(dict(crystal=case,peak_id=p.peak_id,d_tag_A=d,**info,
                share_center=shares.get(d,0),share_at_red_dot=at_dot.get(d,0),share_repeat=independent.get(d,0)))
        main=top_row['d_lit_A']
        summary.append(dict(crystal=case,peak_id=p.peak_id,d_center_A=p.d_peak_A,d_red_dot_A=p.d_I_sum_peak_A,
            d_tag_A=top,**top_row,delta_center_A=p.d_peak_A-main,delta_red_A=p.d_I_sum_peak_A-main,
            delta_pct=100*(p.d_peak_A/main-1),state=status,main_fraction=shares[top],
            main_at_dot=at_dot.get(top,0),main_repeat=independent.get(top,0),same_repeat=top==rep_lead,
            background=bs,n_eff=neff,repeat_n_eff=nrep,
            dot_hkl=dot_info['hkl'] if dot_info else 'фон',dot_tag_A=dot_tag,dot_fraction=at_dot[dot_tag],
            dot_n_eff=ndot,dot_lit_A=dot_info['d_lit_A'] if dot_info else np.nan,
            dot_ref_mode=dot_info['ref_mode'] if dot_info else '',dot_background=at_dot.get(0,0),
            dot_agrees=dot_tag==top,other_components='; '.join(
                f"{describe(d)['hkl']} {shares[d]:.0%} (d лит. {describe(d)['d_lit_A']:.4f} Å)" for d in chosen[1:]),ref_url=ref['url']))
    return pd.DataFrame(summary),pd.DataFrame(detail)


def plot(case, peaks):
    prof=pd.read_csv(ROOT/'labeling-generative/pilot'/case/'profile-000.csv')
    fig=plt.figure(figsize=(13,7.3),layout='constrained')
    gs=fig.add_gridspec(2,2,width_ratios=[1.6,1],height_ratios=[2,1])
    for ax,zoom in [(fig.add_subplot(gs[0,0]),False),(fig.add_subplot(gs[1,0]),True)]:
        end=1 if zoom else max(3.1,peaks.d_lit_A.max()*1.1)
        use=prof.d_A<=end
        ax.plot(prof.d_A[use],prof.I_sum[use],color='#234965',lw=1)
        peakset=peaks[peaks.d_red_dot_A<=end]
        x=peakset.d_red_dot_A.to_numpy()
        indices=[abs(prof.d_A-v).argmin() for v in x]
        y=prof.I_sum.to_numpy()[indices]; ax.scatter(x,y,c='#b8332f',s=20,zorder=3)
        lim=max(1.,prof.I_sum[use].max())
        for j,r in enumerate(peakset.itertuples()):
            ax.annotate(str(r.peak_id),(x[j],y[j]),xytext=(0,7+(j%2)*8),textcoords='offset points',ha='center',fontsize=8)
        ax.vlines(peakset.d_lit_A, -.11*lim,-.045*lim,color='#07846d',lw=1.6)
        ax.set(xlim=(0,end),ylim=(-.14*lim,1.24*lim),xlabel='d, Å',ylabel='I(d), сумма',title='Область d < 1 Å' if zoom else 'Исходная свёртка и найденные пики')
        ax.spines[['top','right']].set_visible(False)
    ax=fig.add_subplot(gs[:,1]); ax.axis('off')
    rows=[[r.peak_id,r.hkl.replace(' / ','/'),f'{r.d_lit_A:.4f}',f'{r.main_fraction:.0%}'] for r in peaks.itertuples()]
    tab=ax.table(cellText=rows,colLabels=['№','hkl ведущей группы','d лит., Å','Доля'],loc='center',cellLoc='center',colWidths=[.09,.5,.23,.16])
    tab.auto_set_font_size(False);tab.set_fontsize(9);tab.scale(1,1.65)
    for (i,j),c in tab.get_celld().items():
        c.set_edgecolor('white');c.set_facecolor('#e4ecee' if i==0 else ('#f2f5f6' if i%2 else 'white'))
    fig.suptitle(REF[case]['phase'],fontsize=18,weight='bold')
    fig.supxlabel('Красная точка — максимум в отмеченной полосе. Зелёный штрих и таблица — ведущая группа в сглаженной вершине. Состав красных точек приведён в отчёте.',fontsize=9)
    fig.savefig(OUT/(case+'.png'),dpi=150)
    plt.close(fig)


def run():
    frames,components=[],[]
    for case,ref in REF.items():
        p,c=analyze(case,ref)
        frames.append(p)
        components.append(c)
        plot(case,p)
    peaks=pd.concat(frames,ignore_index=True)
    parts=pd.concat(components,ignore_index=True)
    assert len(peaks)==78 and not peaks.duplicated(['crystal','peak_id']).any()
    for col in ['share_center','share_at_red_dot','share_repeat']:
        totals=parts.groupby(['crystal','peak_id'])[col].sum()
        assert np.allclose(totals,1,atol=.0002)
    peaks.to_csv(OUT/'peaks.csv',index=False)
    parts.to_csv(OUT/'components.csv',index=False)
    report(peaks)


def report(peaks):
    text=['# Индексация 78 пиков на десяти порошковых картах','',
          'Номера соответствуют пикам предыдущей галереи в порядке возрастания d. Для каждого номера приведены координата красной точки на исходной I(d), вершина сглаженной кривой, индексы hkl и справочное межплоскостное расстояние. Для наложений даны вклады нескольких линий.','',
          '[Все пики в CSV](peaks.csv) · [Состав сигнала для каждого пика](components.csv) · [Табличные данные, параметры ячеек и страницы первоисточников](literature.json)','',
          '## Что показало сравнение','']
    for state,name in LABEL.items():
        text.append(f'- {name.capitalize()} — {int((peaks.state==state).sum())} из {len(peaks)}.')
    stable=peaks[peaks.state.isin(['single','degenerate'])]
    text+=['',f'Для {len(stable)} пиков с устойчивой ведущей группой медианное отклонение сглаженной вершины от справочного d составляет {stable.delta_pct.median():+.2f}%. Ниже справочного значения лежат {sum(stable.delta_pct<0)} из {len(stable)}. Для красных точек медиана составляет {np.median(100*stable.delta_red_A/stable.d_lit_A):+.2f}%. Свёртку и положения точек оставили в исходной шкале. Установление причины систематического сдвига потребует отдельной калибровки.','',
          f'Для ведущих групп {sum(peaks.ref_mode=="table")} пиков использовано опубликованное численное d порошковой линии. Для {sum(peaks.ref_mode=="cell")} приведено d, вычисленное по независимой опубликованной ячейке. Один и тот же порошковый максимум может соответствовать нескольким семействам с одинаковым d.','',
          '## Как читать атрибуцию','',
          'Для каждой исходной карты сумма весов записанных событий в каждом из 512 × 512 пикселей сверена с исходной матрицей. Истинное d каждого события McStas сопоставлено с таблицей hkl структуры, с которой считался образец. Доля каждой линии вычислена в сглаженной вершине с тем же гауссовым ядром и той же сеткой d, которые использованы для поиска. Нулевой тег обозначает фон. В отдельной колонке CSV приведена доля этой же линии в канале красной точки, где сглаживание отсутствует. Для независимой реализации с другим seed доли рассчитаны в тех же координатах. Теги доступны только в симуляциях.','',
          'Ведущая группа считается устойчивой при доле ≥70%, доле второй линии <15%, эффективном числе событий (Σw)²/Σw² ≥10 в обоих расчётах и совпадении лидера в повторе с долей ≥50%. Наложение отмечено, если вторая d-группа даёт ≥15% в исходном расчёте. При фоне ≥50% приоритет получает пометка фона. Остальные случаи отмечены как неуверенные. Это рабочие критерии атрибуции, а не доверительные вероятности.','',
          'Индексы приведены в осях симуляции. Через косую черту даны семейства, которые имеют одно d и не различаются по тегу нейтрона. В отчёте перечислены дополнительные d-группы с вкладом ≥10%. В подробном CSV сохранены все группы с долей ≥0,0001% хотя бы в одном из трёх профилей, включая фон. Δd = d сглаженной вершины − d ведущей группы из литературы. Зелёный штрих показывает положение этой группы. X-лучевые порошковые измерения используются для сравнения межплоскостных расстояний. Доли вычислены из нейтронной симуляции.','',
          'Табличное d относится к порошковой линии, включая метрически совпадающие отражения. Если соответствующая индексированная строка отсутствует в выписке стандарта, использована его экспериментальная ячейка и обратная метрическая матрица. Это различие обозначено для каждого пика. Источник и исходный hkl табличной строки сохранены в CSV.','']
    different=peaks[~peaks.dot_agrees]
    text+=['## Когда красная точка даёт другую атрибуцию','',
           f'В {len(different)} из 78 случаев ведущий источник в самом высоком канале исходной полосы отличается от ведущей группы в сглаженной вершине. Узкий канал может содержать мало событий с большим весом. Для этих точек приведена собственная атрибуция.','',
           '| Образец, № | d красной точки, Å | Ведущий источник в красной точке | Доля | Эфф. число событий в канале | Ведущие hkl сглаженной вершины |',
           '|---|---:|---|---:|---:|---|']
    for r in different.itertuples():
        text.append(f'| {REF[r.crystal]["phase"]}, № {r.peak_id} | {r.d_red_dot_A:.4f} | {r.dot_hkl} | {r.dot_fraction:.1%} | {r.dot_n_eff:.1f} | {r.hkl} |')
    text.append('')
    for case,r in REF.items():
        sub=peaks[peaks.crystal==case]
        text += [f"## {r['phase']}",'',f"Источник — [{r['source']}]({r['url']}). "+r['note'],'',f'![Индексированная дифракция {r["phase"]}]({case}.png)','',
        '| № | d красной точки, Å | Источник в красной точке | d вершины, Å | Ведущие hkl вершины | d лит., Å | Δd, Å | Доля / повтор | Атрибуция и другие вклады |','|---:|---:|---|---:|---|---:|---:|---:|---|']
        for p in sub.itertuples():
            src='табл.' if p.ref_mode=='table' else 'ячейка'
            extra=(' · '+p.other_components) if p.other_components else ''
            text.append(f'| {p.peak_id} | {p.d_red_dot_A:.4f} | {p.dot_hkl} ({p.dot_fraction:.0%}) | {p.d_center_A:.4f} | {p.hkl} | {p.d_lit_A:.4f} ({src}) | {p.delta_center_A:+.4f} | {p.main_fraction:.0%} / {p.main_repeat:.0%} | {LABEL[p.state]}{extra} |')
        text.append('')
    text+=['## Воспроизведение','','Из каталога эксперимента запустите `python index_pilot_peaks.py`. Требуются NumPy, pandas, matplotlib, SciPy и Gemmi. Таблицы исходных отражений лежат в `examples/`, журналы событий исходных реализаций — в `pilot512-input-events/`, независимых — в `pilot512-events/`. Загрузка внешних данных для повтора не требуется.','']
    (OUT/'README.md').write_text('\n'.join(text))


if __name__=='__main__':
    run()
