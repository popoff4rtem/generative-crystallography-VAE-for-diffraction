"""Write a compact offline Russian report beside the verified experiment artefacts."""
import csv
import html
import json
import statistics
from pathlib import Path
import sys

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/rtx4070-512")
read = lambda name: json.loads((root / name).read_text(encoding="utf8"))
summary = read("summary.json")
models = {"paper":"Модель из статьи, 250×480","joint":"Квадратный cVAE, до MSE","decoder":"Квадратный cVAE, после MSE","dit":"Квадратный cVAE + DiT"}
def num(value, digits=2):
    return f"{value:.{digits}f}".replace(".",",")
def metric_rows():
    out=[]
    for name, title in models.items():
        data = summary[name]
        cols = [f"<th>{title}</th>"]
        for key,digits in [("psnr",2),("ssim",3),("resnet_score",2),("mean_fid",2)]:
            item=data[key]; low, high=item["seed_range"]
            cols.append(f"<td><strong>{num(item['mean'],digits)}</strong><br><small>{num(low,digits)}–{num(high,digits)}</small></td>")
        out.append("<tr>"+"".join(cols)+"</tr>")
    return "".join(out)
def timing_rows():
    history = [json.loads(s) for s in (root/"history.jsonl").read_text().splitlines()]
    rows = []
    for label in dict.fromkeys(r["label"] for r in history):
        rec = [r for r in history if r["label"] == label]
        file = {"joint":"joint-training", "decoder":"decoder-original"}.get(label,label)
        outcome = read(file+".json")
        pull,push = outcome["pair"]
        rows.append(f"<tr><th>{html.escape(label)}</th><td>{pull:g}</td><td>{push:g}</td><td>{len(rec)}</td><td>{sum(r['step_count'] for r in rec)}</td><td>{num(sum(r['seconds'] for r in rec)/60,1)}</td><td>{num(outcome['best_fid'])}</td></tr>")
    return "".join(rows)
def note_delta(key):
    d=summary["diffusion_minus_cvae"][key]
    return f"{num(d[0])} [{num(d[1])}; {num(d[2])}]"
joint, decoder, dit = [read(n+".json") for n in ("joint-training","decoder-training","diffusion-selection")]
pull,push=joint["pair"]
recon = read("reconstruction.json")
recon_rows = "".join(f"<tr><th>{models[name]}</th><td>{num(vals['psnr'])}</td><td>{num(vals['ssim'],3)}</td></tr>" for name,vals in recon.items())
links=" · ".join(f'<a href="maps-{i}.png">Материалы {(i-1)*6+1}–{i*6}</a>' for i in range(1,6))
text=f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Дифракционные карты — RTX 4070</title><style>
body{{font:17px/1.5 system-ui,sans-serif;color:#17222b;background:#f8f9f7;max-width:1120px;margin:0 auto;padding:4vw}}h1{{font:600 clamp(29px,4vw,54px)/1.1 Georgia,serif;max-width:850px;margin:.4em 0}}h2{{font:600 26px/1.2 Georgia,serif;margin-top:1.8em}}p{{max-width:850px}}a{{color:#185d74}}table{{width:100%;border-collapse:collapse;text-align:right;background:white;font-variant-numeric:tabular-nums}}td,th{{padding:.5em;border-bottom:1px solid #d4dbde}}th:first-child{{text-align:left}}td small,figcaption{{color:#485961}}img{{max-width:100%;height:auto}}figure{{margin:1em 0}}.scroll{{overflow-x:auto}}</style>
<h1>Генерация дифракционных карт на RTX 4070</h1>
<p>Выбраны pull = {pull:g} и push = {push:g}. Совместный этап сохранён на эпохе {joint["best_epoch"]}, декодер — на эпохе {decoder["best_epoch"]} второго этапа. Для диффузии выбрана эпоха {dit["best_epoch"]}.</p>
<h2>Генерация при известном веществе</h2>
<p>Среднее по пяти случайным инициализациям генератора. Мелким шрифтом дан диапазон между ними. Для каждого seed оценены одни и те же 180 исходных карт, по шесть на каждое из 30 веществ. Модели не получают исходное изображение. PSNR и SSIM считаются относительно независимой карты того же класса, поэтому они включают внутриклассовую вариацию.</p>
<div class="scroll"><table><tr><th>Генератор</th><th>PSNR, дБ ↑</th><th>SSIM ↑</th><th>ResNet Score ↑</th><th>FID по классам ↓</th></tr>{metric_rows()}</table></div>
<p>Опубликованные ориентиры — 20,31 дБ, 0,790, 23,50 и 82,70. Здесь применены общая исходная сетка датасета 250×480, один классификатор и точечная оценка FID с последующим усреднением по классам и seed. Карты новой модели приведены к этой сетке с антиалиасингом. Обучение архивного чекпойнта ранее могло включать часть этих карт.</p>
<p>При переходе от нового cVAE к DiT средняя разность FID составила {note_delta("mean_fid")}. В скобках — описательный 95%-й интервал парного бутстрэпа по веществам. FID снизился у {summary["diffusion_minus_cvae"]["n_classes_fid_lower"]} из 30. При шести реальных картах на вещество абсолютные значения поклассового FID чувствительны к выборке.</p>
<h2>Дифракционные карты</h2><figure><a href="maps.png"><img src="maps.png" alt="Исходные карты и условная генерация для Al, Ba, Cs и Mo"></a><figcaption>Первая тестовая карта каждого вещества, seed 941. Для просмотра сохранены родные разрешения моделей. По горизонтали угол, по вертикали длина волны в каналах исходной сетки. Общая шкала вероятности 0–1.</figcaption></figure><p>{links}</p>
<h2>Реконструкция той же карты</h2><p>Энкодер получает тестовую карту и заданное вещество. Реконструкция декодирована из апостериорного среднего. Все три чекпойнта оценены на исходной сетке 250×480.</p><table><tr><th>Модель</th><th>PSNR, дБ</th><th>SSIM</th></tr>{recon_rows}</table><figure><a href="reconstruction.png"><img src="reconstruction.png" alt="Реконструкции до и после дообучения MSE"></a></figure><h2>Подбор и обучение</h2><p>Исходные веса — 30-эпоховый квадратный cVAE из исследовательской ветки. Все шесть комбинаций начинали из одного чекпойнта. Две пары продолжили обучение после первого отбора. На каждом этапе чекпойнт выбирался по минимальному среднему FID на 180 валидационных картах. Его значение приведено на сетке отбора 512×512 с приведением входа классификатора к 250×480. Таблица теста выше использует исходные референсы без промежуточного ресайза. В таблице ниже указано чистое время тренировочных эпох, без валидации и записи весов.</p>
<div class="scroll"><table><tr><th>Запуск</th><th>Pull¹</th><th>Push¹</th><th>Новые эпохи</th><th>Шаги</th><th>Минуты</th><th>Валидац. FID</th></tr>{timing_rows()}</table></div>
<p>¹ Для декодера указана пара коэффициентов родительского cVAE. При дообучении минимизировали только MSE, с побитовой проверкой неизменности весов энкодера и голов posterior. DiT обучен на стандартизованном апостериорном среднем выбранной модели, с условием по веществу. Размерность блока 256, глубина 6, восемь голов, размер патча латента 2×2. Семплирование DDIM, 50 шагов. Веса DiT выбирались по валидационному FID декодированных карт.</p>
<p><a href="metrics.csv">Метрики по seed</a> · <a href="class-fid.csv">FID по веществам</a> · <a href="validation.jsonl">Валидационные метрики cVAE</a> · <a href="diffusion-history.jsonl">История DiT</a> · <a href="history.jsonl">Журнал обучения cVAE</a></p></html>"""
(root/"report.html").write_text(text,encoding="utf8")
