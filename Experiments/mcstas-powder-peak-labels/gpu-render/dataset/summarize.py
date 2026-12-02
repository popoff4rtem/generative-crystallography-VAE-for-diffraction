"""Write a reproducible Russian QC report from the finalized per-map release index."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import statistics


def report(results, output):
    m=json.loads((results/'manifest.json').read_text())
    with gzip.open(results/'index.jsonl.gz','rt',encoding='utf-8') as f:
        rows=[json.loads(line) for line in f]
    assert len(rows)==len({r['record_key'] for r in rows})==m['records']==10005
    groups={
        'Ядерные структуры MP-20': [r for r in rows if r['phase']=='nuclear_static'],
        'Упорядоченные фазы, полный сигнал':[r for r in rows if r['phase']=='ordered_total' and r['split']!='control'],
        'Контроль MnO 2 K':[r for r in rows if r['split']=='control']}
    for r in rows:
        ratio=r['peak_height_ratio']
        assert len(ratio)==r['peak_count']==len(r['peak_d_A']) and (not ratio or max(ratio)==1.)
    nbytes=sum(s['bytes'] for s in m['shards'])
    lines=['# Порошковая нейтронная дифракция. Рендер и разметка',
        '',f"RTX 4070 рассчитала 9 999 ядерных карт, пять карт подтверждённых упорядоченных фаз и отдельный контроль MnO 2 K. Все {len(rows):,} записей имеют размер 512 × 512. Полный датасет занимает {nbytes/1e9:.2f} ГБ в {len(m['shards'])} архивах. Для каждой карты проверены соответствие физическому входу и длина вектора пиковых высот. В каждом непустом векторе максимальная высота равна 1.".replace('10,005','10 005'),
        '', '[Схема файлов и пример чтения](README.md) · [Реестр физических условий](conditions.jsonl.gz) · [Релиз датасета](https://github.com/popoff4rtem/generative-crystallography-VAE-for-diffraction/releases/tag/mcstas-powder-512-labeled-v1)',
        '', '## Что нашёл детектор','','| Группа | Карт | Всего пиков | Пиков на карту, медиана | Диапазон | Карт без найденных пиков |',
        '|---|---:|---:|---:|---:|---:|']
    for name,group in groups.items():
        p=[r['peak_count'] for r in group]
        lines.append(f'| {name} | {len(p)} | {sum(p)} | {statistics.median(p):g} | {min(p)}–{max(p)} | {p.count(0)} |')
    lines+=['','| Упорядоченная фаза | Пиков в полной карте | Пиков в отдельном магнитном вкладе |',
            '|---|---:|---:|']
    for r in sorted(groups['Упорядоченные фазы, полный сигнал'],key=lambda x:x['formula']):
        lines.append(f"| {r['formula']} | {r['peak_count']} | {r['magnetic_peak_count']} |")
    nuclear=groups['Ядерные структуры MP-20']
    effective=[r['qc']['effective_off_axis_rays'] for r in nuclear]
    few=sum(x<100 for x in effective)
    no_detection=[r for r in nuclear if r['peak_count']==0]
    low_empty=sum(r['qc']['effective_off_axis_rays']<100 for r in no_detection)
    below=sum(r['peaks_below_reflection_cutoff'] for r in nuclear)
    lines+=['','## Как интерпретировать метки','',
        f'У {few} из {len(nuclear)} ядерных карт эффективное число взвешенных событий вне прямого пучка ниже 100. Среди {len(no_detection)} карт без обнаруженных пиков {low_empty} имеют менее 100 эффективных событий вне прямого пучка. Медиана по ядерным картам составляет {statistics.median(effective):.0f}. Число 100 служит описательной границей для просмотра шумных примеров. Оно не калибровалось как критерий приемки. Для каждой записи сохранено само значение. В ядерных картах {below} обнаруженных максимумов лежат при d < 0,55 Å — ниже нижней границы входного списка отражений. Параллакс, конечное разрешение и шум влияют на наблюдаемые максимумы.',
        '', 'Пиковые высоты считываются по исходной сумме I(d) внутри каждого интервала. На непрерывной целевой карте вершины разрешённых пиков нормированы по отдельности. У неразрешённых перекрытий число пиков зависит от доступной статистики и разрешения прибора. Результаты моделируют заданную геометрию. Сравнение на MnO проверило воспроизведение четырёх реализаций McStas и положения двух выраженных максимумов. Абсолютная шкала интенсивностей прибора HRPT не калибровалась. [Проверка CUDA](gpu-control.json) · [Сопоставление MnO с экспериментом](../../magnetic-mno/README.md)',
        '', '## Физические входы и разбиение','',
        'Для обучающих ядерных фаз хранятся состав, шесть параметров ячейки, объём, группа структуры MP-20, координаты и заселённости атомов. Для магнитных записей взяты экспериментальные ячейки, координаты и векторы моментов. Температура NiO, MnS и CoF₂ указана в источниках. У MnF₂ и NiF₂ использованные записи не указывают точную температуру. У 75 ядерных составов явно указаны изотопы нептуния или плутония. Ещё 59 составов взяты из резервного пула вместо исходных с Ac, для которых отсутствовали необходимые константы.',
        '', '| Разбиение | Карт |','|---|---:|']
    for s in ['train','validation','test','control']:
        lines.append(f"| {s} | {m['splits'][s]} |")
    lines+=['','Ядерная и упорядоченная фазы одного состава имеют одинаковое разбиение. Контроль MnO выделен целиком. В основном наборе используются четыре банка входных нейтронов. Карты с общим банком имеют общую статистическую составляющую. Эту зависимость следует учитывать при оценке будущей генеративной модели.']
    output.write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('report',type=Path)
    args=p.parse_args()
    report(args.results,args.report)
