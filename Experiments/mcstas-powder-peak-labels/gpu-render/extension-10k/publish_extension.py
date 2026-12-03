"""Upload immutable finished shards from Windows and verify both releases before publishing."""
import ctypes
import os
from pathlib import Path
import time
import json
from concurrent.futures import ThreadPoolExecutor
from run_extension import HERE,BASE,GPU,digest,write_json
from merge_dataset import merge,V1,V2,PROJECT
os.chdir(BASE)
import publish_windows as gh
gh.TAG=V2

def publish():
    data=HERE/'dataset'
    done=set()
    while len(done)<79:
        ready=[]
        for p in sorted(data.glob('ext-*.tar.json')):
            info=json.loads(p.read_bytes())
            if info['file'] not in done:ready.append(info)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda s:gh.confirm(data/s['file'],s['sha256']),ready))
        done.update(s['file'] for s in ready)
        write_json(HERE/'publish-progress.json',dict(archives_uploaded=len(done),total=79))
        if not ready:time.sleep(10)
    while not (data/'manifest.json').exists():time.sleep(3)
    stats=merge()
    out=HERE/'combined'
    report=(f"# Расширенный набор порошковых дифракций\n\nДобавлены {stats['added']} новых ядерных карт. "
            f"Во второй серии найдено {stats['added_peaks']} максимумов. Медиана составляет {stats['added_median']:g} на карту. "
            f"На {stats['added_zero']} новых картах алгоритм не обнаружил уверенных пиков.\n\n"
            f"Общий набор содержит {stats['records']} карт, в том числе 19 999 ядерных, пять экспериментально подтверждённых упорядоченных фаз и один контроль MnO. "
            f"Общее число записей с пустой разметкой составляет {stats['zero_peak_records']}. "
            f"Разбиение по составу сохранено: {stats['splits']}. "
            "Пять дополнительных строк компактных массивов содержат магнитный вклад тех же упорядоченных фаз.\n\n"
            "Все новые составы взяты из train.csv MP-20 той же ревизии, что в первом выпуске. "
            "Исключены прежние приведённые составы, все бинарные Mn–O и материалы с отсутствующими элементными константами. "
            "Симуляции используют четыре опубликованных пучка McStas 3.5.1 и валидированное CUDA-ядро образца и детектора. "
            "Условия, исходный I(d), обнаруженные положения и относительные пиковые высоты доступны для каждой записи. "
            "Пустая разметка отражает результат алгоритма при данной статистике.\n\n"
            "manifest.json содержит ссылки и SHA-256 всех исходных архивов двух выпусков. "
            "shape-bank.npz и raw-profiles.npz уже объединены, conditions.jsonl.gz и index.jsonl.gz связываются по record_key. "
            "[Пример загрузки](https://github.com/"+PROJECT+"/blob/codex/mcstas-powder-peak-labels/Experiments/mcstas-powder-peak-labels/gpu-render/dataset/README.md).\n")
    (out/'REPORT.md').write_text(report,encoding='utf-8')
    for p in [out/n for n in ('shape-bank.npz','raw-profiles.npz','conditions.jsonl.gz','index.jsonl.gz','manifest.json','examples-10.zip','REPORT.md')]+[HERE/'plan.json',HERE/'gpu-control.json']:
        gh.confirm(p,digest(p))
    for tag in [V1,V2]:
        gh.TAG=tag; assets,_=gh.inventory()
        for shard in stats['shards']:
            if f'/{tag}/' in shard['url']:
                assert assets[shard['file']]['digest']=='sha256:'+shard['sha256']
    gh.require(gh.cmd('release','edit',V2,'-R',PROJECT,'--draft=false','--prerelease=false','--notes-file',str(out/'REPORT.md')))
    (HERE/'complete.flag').write_text(V2)
    print('PUBLISHED',stats['records'],stats['added_peaks'],stats['added_zero'],flush=True)
if __name__=='__main__':
    power=ctypes.windll.kernel32.SetThreadExecutionState
    if not power(ctypes.c_uint32(0x80000001)):raise OSError('Temporary power hold failed')
    try:publish()
    finally:power(ctypes.c_uint32(0x80000000))
