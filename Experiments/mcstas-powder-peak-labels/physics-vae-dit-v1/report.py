"""Generate publication figures and a Russian report from the saved blind predictions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from matplotlib.colors import PowerNorm

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'run/results'
REFERENCE=ROOT.parent/'magnetic-mno'
plt.rcParams.update({'figure.dpi':120,'savefig.dpi':150,'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
def finish(fig,name):
    fig.savefig(DATA/name,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def pictures():
    with np.load(DATA/'examples.npz') as e:
        d=e['d'];bins=e['bin']
        canvas=lambda s:np.r_[0,s][bins]
        fig,ax=plt.subplots(3,4,figsize=(13,9),layout='constrained')
        for row in range(3):
            values=[e['true'][row],e['vae'][row,0],e['reflections'][row,0],e['reflections'][row,3]]
            for col,s in enumerate(values):
                img=canvas(s)
                ax[row,col].imshow(img,origin='lower',cmap='magma',norm=PowerNorm(1 if col<3 else .5,vmin=0,vmax=1 if col<3 else max(img.max(),1e-10)))
                ax[row,col].set(xticks=[],yticks=[])
                if row==0:ax[row,col].set_title(['McStas · разметка','Реконструкция VAE','Генерация DiT','DiT · с высотами пиков'][col])
                if col==0:ax[row,col].set_ylabel(str(e['keys'][row]).split('/')[-1])
        finish(fig,'detector.png')
        fig,ax=plt.subplots(3,1,figsize=(10,6.6),layout='constrained',sharex=True)
        for i,a in enumerate(ax):
            a.plot(d,e['raw'][i],color='black',lw=1,label='McStas, I(d)')
            a.plot(d,e['vae'][i,2],lw=.95,label='VAE, восстановленные высоты',color='#087e80')
            a.plot(d,e['reflections'][i,2],lw=.9,label='DiT, восстановленные высоты',color='#bf4e29',alpha=.8)
            a.set(ylabel='I / Imax',title=str(e['keys'][i]).split('/')[-1],xlim=(.5,6))
        ax[0].legend(ncol=3,fontsize=8)
        ax[-1].set_xlabel('d, Å')
        finish(fig,'profiles.png')
        fig,ax=plt.subplots(1,2,figsize=(9,4),layout='constrained')
        for a,val,title in zip(ax,[np.log10(e['tsne_physical'][:,-1]),e['tsne_count']],['log₁₀ объёма ячейки, Å³','Число пиков']):
            sc=a.scatter(*e['tsne'].T,s=6,c=val,cmap='viridis',alpha=.8)
            fig.colorbar(sc,ax=a,label=title);a.set(xticks=[],yticks=[],xlabel='t-SNE 1',ylabel='t-SNE 2')
        finish(fig,'latent.png')
        fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
        im=ax[0].imshow(e['interp_shape'],origin='lower',aspect='auto',extent=[d[0],d[-1],0,1],cmap='magma',vmin=0,vmax=1)
        fig.colorbar(im,ax=ax[0],label='Форма');ax[0].set(xlabel='d, Å',ylabel='Доля пути')
        t=np.linspace(0,1,len(e['interp_phys']))
        ax[1].plot(t,e['interp_phys'][:,-1],marker='o',label='Из латента')
        ax[1].scatter([0,1],e['interp_true_phys'][:,-1],marker='x',s=55,label='Исходные структуры')
        ax[1].set(xlabel='Доля пути',ylabel='Объём ячейки, Å³');ax[1].legend()
        finish(fig,'interpolation.png')

def dataframe():
    df=pd.read_csv(DATA/'mno-seeds.csv')
    exp=pd.read_csv(REFERENCE/'HRPT-integrals.csv')
    ex=exp[exp.group.isin(['M1','M3']) & exp['T'].isin([2,100])]
    ag=df.groupby(['model','case','group']).agg(n=('found','count'),detected=('generated_d_A','count'),median_A=('generated_d_A','median'),ideal_A=('ideal_d_A','first'),q16=('generated_d_A',lambda x:x.quantile(.16)),q84=('generated_d_A',lambda x:x.quantile(.84))).reset_index()
    ag.to_csv(DATA/'mno-summary.csv',index=False)
    shifts=[]
    for mode in ('structure','reflections'):
        for g in ('M1','M3'):
            r=df[(df.model==mode)&(df.group==g)]
            a=r[r.case=='temperature-2K'].set_index('seed')
            b=r[r.case=='temperature-100K'].set_index('seed')
            delta=(b.generated_d_A-a.generated_d_A).dropna()
            rows=ex[ex.group==g].set_index('T')
            boot=np.random.default_rng(216).choice(delta,size=(2000,len(delta)),replace=True).mean(1) if len(delta) else []
            shifts.append(dict(model=mode,group=g,paired=len(delta),total=len(a),observed_delta_A=rows.loc[100,'d_A']-rows.loc[2,'d_A'],ideal_delta_A=b.ideal_d_A.iloc[0]-a.ideal_d_A.iloc[0],generated_delta_A=delta.mean(),bootstrap_low=np.quantile(boot,.025) if len(boot) else None,bootstrap_high=np.quantile(boot,.975) if len(boot) else None))
    diff=pd.DataFrame(shifts);diff.to_csv(DATA/'mno-shifts.csv',index=False)
    fig,ax=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for col,g in enumerate(('M1','M3')):
        for mode,color in [('structure','#777777'),('reflections','#167e86')]:
            z=ag[(ag.group==g)&(ag.model==mode)&ag.case.str.startswith('scale-')].copy()
            z['scale']=z.case.str[6:].astype(float)
            z=z.sort_values('scale')
            ax[0,col].plot(z.scale,z.median_A,'o-',label=mode,color=color)
            ax[0,col].fill_between(z.scale,z.q16,z.q84,color=color,alpha=.12)
        ax[0,col].plot(z.scale,z.ideal_A,'--',color='black',label='Идеальный d(hkl)')
        ax[0,col].set(title=g,xlabel='Масштаб длин ячейки',ylabel='d, Å')
        for off,(mode,color) in enumerate([('structure','#777777'),('reflections','#167e86')]):
            z=ag[(ag.group==g)&(ag.model==mode)&ag.case.isin(['temperature-2K','temperature-100K'])].set_index('case').reindex(['temperature-2K','temperature-100K'])
            ax[1,col].plot(np.array([2,100])+off,z.median_A,'o-',label=mode,color=color)
        z=ex[ex.group==g].sort_values('T')
        ax[1,col].plot(z['T'],z.d_A,'s--',color='black',label='HRPT')
        ax[1,col].set(xlabel='T, K',ylabel='d, Å')
    ax[0,0].legend(fontsize=8);ax[1,0].legend(fontsize=8)
    finish(fig,'mno.png')
    return diff,ag

def num(x,prec=3):
    return '—' if x is None or pd.isna(x) else f'{x:.{prec}f}'

def make_report(diff,ag):
    m=json.loads((DATA/'metrics.json').read_text())
    lines=['# Безусловный VAE и условный DiT для порошковых дифракций','',
      'Обучение на NVIDIA GeForce RTX 4070, PyTorch/CUDA. Использован опубликованный набор **McStas**, 20 005 полных карт, 15 955 в train, 2 014 в validation, 2 035 в test и один отдельный контроль MnO. Пять изолированных магнитных дополнительных каналов исключены из обучения и подсчёта тестовых метрик. В train всего пять структур с подтверждённым магнитным порядком. Весь обычный test состоит из ядерных структур. Три экспериментальных профиля HRPT используются только для интерпретации контроля.','',
      '## Архитектура','',
      'Безусловный VAE получает форму и наблюдаемый свёрнутый профиль I(d), нормированный на максимум каждого образца. В 12% учебных примеров второй канал обнуляется. Готовая разметка предполагается доступной препроцессору. Ячейка, формула и разметка пиков по спискам на вход энкодера и декодера не поступают. Радиальный вектор содержит 1 241 бин. Опубликованная разметка 512 × 512 точно разворачивается через таблицу пикселей. Локальные латенты из 78 участков и один глобальный токен содержат по восемь координат. Декодер смешивает соседние участки свёртками. Обучение использует KL с разогревом и регрессию трёх длин, трёх углов и объёма ячейки. Параметры стандартизованы только по train.','',
      'Из латента отдельные выходы предсказывают log(1 + число пиков), оценку вершины в каждом бине и относительную апексную высоту. Число округляется, соответствующее число локальных максимумов отбирается по оценке и сортируется по d. Вектор высот нормируется на собственный максимум. Между вершинами граница проходит через минимум формы. Восстановленный профиль с относительными апексами делится на число пикселей в каждом бине при обратном отображении. Азимутальная текстура, абсолютные отсчёты и оригинальный шум детектора после свёртки неоднозначны.','',
      'DiT обучался v-предсказанию в стандартизованных координатах замороженного VAE, 32 шага детерминированного DDIM при генерации. Базовый вариант использует ячейку, пространственную группу, атомные номера, координаты, заселённости, известные моменты и температуру с индикаторами наличия. Следующий вариант дообучен с 16 токенами hkl, d, относительной jF² и радиальной сеткой расчётных отражений. Все эти признаки вычисляются **до моделирования прибора** по структуре. Сравнение двух вариантов включает дополнительные эпохи и оценивает полные рецепты. Строка с перестановкой условий применяет те же полные веса и начальный шум.','',
      '## Качество на отложенных структурах','',
      'PSNR вычислен из общей средней квадратичной ошибки при диапазоне [0,1]. SSIM усреднён по картам, окно 7 × 7, выборочные ковариации, валидная область. Генератор получает один независимо зафиксированный шум на каждую структуру. При реконструкции VAE получает саму дифракцию. На разных выходах эти показатели отвечают на разные вопросы. Бенчмарк прежней многоклассовой статьи использовал другую мишень и разбиение.','',
      '| Выход | PSNR все, дБ | SSIM все | PSNR с пиками, дБ | SSIM с пиками | Ошибка числа пиков | Precision / recall | Ошибка относительной высоты |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,title in [('zeros','Нулевая карта'),('train_mean','Средняя карта train'),('vae','VAE, оба канала'),('shape_only','VAE, только форма'),('structure','DiT, ячейка и атомы'),('reflections','DiT с отражениями'),('shuffled','DiT с переставленными условиями')]:
        v=m[k]['all'];n=m[k]['nonempty']
        lines.append('| '+' | '.join([title,num(v['psnr_db'],2),num(v['ssim']),num(n['psnr_db'],2),num(n['ssim']),num(v.get('count_mae')),num(v.get('precision'))+' / '+num(v.get('recall')),num(v.get('matched_ratio_mae'))])+' |')
    lines+=['','Пики сопоставлены один к одному с допуском ±0,025 Å. Ошибка высоты относится только к сопоставленным вершинам. В файле metrics.json также приведены размер каждой подгруппы, MAE положения, RMSE восстановленного I(d), ошибка прямого выхода I(d) и результат на пустых картах.','',
            '![Отложенные карты](run/results/detector.png)','','![Радиальные профили](run/results/profiles.png)','','## Обратная задача и геометрия латента','',
            '| Параметр | MAE VAE | R² VAE | MAE среднего по train |','|---|---:|---:|---:|']
    inv=m['vae']['inverse_or_generated'];base=m['inverse_train_mean']
    for i,name in enumerate(['a, Å','b, Å','c, Å','α, °','β, °','γ, °','V, Å³']):
        lines.append(f"| {name} | {num(inv['mae'][i])} | {num(inv['r2'][i])} | {num(base['mae'][i])} |")
    q=m['latent']
    lines+=['',f"Ранговая корреляция попарных расстояний в латенте с расстояниями в семи стандартизованных параметрах ячейки равна **{num(q['full_distance_spearman'])}**. Для глобального токена — {num(q['global_distance_spearman'])}, после перестановки структур — {num(q['shuffled_distance_spearman'])}. Выборка содержит 12 000 случайно выбранных пар до исключения самопар. Объём зависит от ячейки, поэтому семь целей статистически зависимы.",
            '',f"Симметризованный граф десяти ближайших соседей имеет {q['knn10_components']} компонент, крупнейшая содержит {100*q['knn10_largest_fraction']:.1f}% объектов. Расстояние Вассерштейна в 64 случайных одномерных проекциях агрегированного апостериорного распределения до стандартной нормали — {num(q['sliced_wasserstein_posterior'])}, при сравнении двух конечных нормальных выборок — {num(q['gaussian_sampling_floor'])}. Граф и t-SNE дают диагностику конечной выборки. Интерполяция проходит между двумя различными составами и не задаёт термодинамическую траекторию.",'',
            '![t-SNE](run/results/latent.png)','','![Интерполяция](run/results/interpolation.png)','','## Магнитный контроль MnO','',
            'На контрольных сериях с фиксированными весами использованы 32 одних и тех же реализации шума в каждой ячейке. Магнитная ячейка при 2 K взята у Помякушина. Изменение метрики к 100 K интерполировано по независимой серии Кантор в псевдокубической установке и переведено в магнитный базис. В тесте при 100 K сохранён момент 2 K, при 125 K момент в контрфактической проверке обнулён. При изменении ячейки сдвинуты d отражений, факторы отражений приняты по 2 K. При 125 K истинный диффузный вклад данным генератором упорядоченных фаз не моделируется.','',
            'Поиск на восстановленном I(d) с минимальной выраженностью вершины 0,035. Окна M1 4,55–5,30 Å, M3 1,86–2,11 Å заранее охватывают положения на нашей установке и в HRPT. Приведены только пары реализаций с обнаружением при обеих температурах. Интервал bootstrap характеризует случайность генерации. Он не включает погрешности HRPT, оцифровки, параметров ячейки и переноса между приборами. При шаге 0,05° у экспериментального угла половина шага составляет 0,025°. Шаг модельной сетки составляет около 0,006 Å.','',
            '| Модель | Пик | Найден в обеих, из 32 | Δd HRPT, Å | Δd идеал, Å | Δd генерации, Å | 95% по seed, Å |','|---|---|---:|---:|---:|---:|---|']
    for _,r in diff.iterrows():
        lines.append(f"| {r.model} | {r.group} | {r.paired} | {num(r.observed_delta_A,5)} | {num(r.ideal_delta_A,5)} | {num(r.generated_delta_A,5)} | {num(r.bootstrap_low,5)} … {num(r.bootstrap_high,5)} |")
    lines+=['','На графике отдельно показан контролируемый тест изотропного изменения всех длин на ±3% при фиксированных моментах. У модели с отражениями часть зависимости d от ячейки задана на входе законом Брэгга. Проверяется перенос этой зависимости в сгенерированный профиль и наличие вершины. Магнитную структуру и знак момента по одной ячейке однозначно восстановить нельзя. Абсолютные d в HRPT и в McStas различаются в том числе из-за геометрии и параллакса. Обнаружение пика в окне полного профиля само по себе не доказывает его магнитное происхождение.','',
            '![Контроль MnO](run/results/mno.png)','','[Эксперимент HRPT и магнитная структура](https://doi.org/10.1107/S205252062400756X) · [Температурная серия Кантор](https://epub.uni-bayreuth.de/id/eprint/620/1/KantorAnastasia_Thesis.pdf) · [Набор карт и физические параметры](https://github.com/popoff4rtem/generative-crystallography-VAE-for-diffraction/releases/tag/mcstas-powder-512-labeled-v2)','']
    co=json.loads((DATA/'coordinates.json').read_text())
    lines.extend(['## Нормализация и обработка неизвестного образца','',
        f"На train оценены полная ковариация апостериорного распределения и обратимая линейная замена координат. Первые семь осей повёрнуты в сторону линейного предсказания параметров. На отложенных данных расстояние до нормали по случайным проекциям стало {num(co['sliced_wasserstein'])} при контрольном уровне {num(co['gaussian_sampling_floor'])}. Максимальная ошибка обращения в численном тесте {co['roundtrip_max_abs']:.2g}. Это проверка случайных проекций, у распределения могут оставаться ненормальные направления.",
        '',f"После замены координат корреляция расстояний с параметрами составляет {num(co['full_spearman'])} для полного вектора и {num(co['physics_subspace_spearman'])} в выделенных семи измерениях. Таким образом, нормы полного латента недостаточно для физической шкалы сходства. Дополнительная голова по всему латенту выбрана на эпохе {co['best_epoch']} по validation. По объёму она дала R² {num(co['full_readout']['r2'][-1])} и MAE {num(co['full_readout']['mae'][-1],1)} Å³. Часть различий в выборе кристаллографических осей не идентифицируема из радиального профиля.",'',
        '## Итог магнитного контроля',''])
    for _,v in diff[diff.model=='reflections'].iterrows():
        lines.append(f"- {v.group} обнаружен при обеих температурах в {v.paired} из {v.total} реализаций. Сгенерированный средний сдвиг {num(v.generated_delta_A,5)} Å, экспериментальный {num(v.observed_delta_A,5)} Å.")
    absent=ag[(ag.model=='reflections')&(ag.case=='temperature-125K')].set_index('group')
    lines+=['',f"При нулевом упорядоченном моменте у 125 K в окне M1 вершина осталась в {int(absent.loc['M1','detected'])}/32 реализаций, в окне M3 — в {int(absent.loc['M3','detected'])}/32. Проверка M3 при 2–100 K воспроизводит знак и масштаб сдвига, слабую M1 генератор часто теряет. Для M3 наблюдаемый сдвиг меньше одного бина d. Усреднение по реализациям позволяет оценить сдвиг распределения, индивидуальный профиль такой точности не даёт. Один парный seed даёт вырожденный bootstrap у базового варианта M1 и не характеризует истинную неопределённость.",'',
        'Отдельный валидируемый результат — улучшение при передаче теоретических отражений. Проверка чистого переноса на новые магнитные структуры ограничена пятью упорядоченными фазами в train и одним контрольным соединением. Для проверки температурной зависимости на независимом материале нужны дополнительные серии с известным магнитным порядком и разрешением прибора.','',
        '## Происхождение физических признаков','',
        'У 10 005 входных таблиц проверены исходные LAZ по SHA-256. Для 10 000 дополнительных структур подтверждены SHA-256 исходных CIF и заново рассчитаны отражения. У 691 пересчитанной текстовой таблицы SHA-256 отличался от манифеста первоначального рендера. По этим записям побайтовая идентичность таблиц не подтверждена. В релизе сохранены точные признаки, поданные в DiT, и перечень затронутых структур. Экспериментальные пики и метки детектора в этот вход не входят.','']
    (ROOT/'REPORT.md').write_text('\n'.join(lines),encoding='utf8')
if __name__=='__main__':
    pictures()
    make_report(*dataframe())
