# Вторая ветка ViT VAE для трёх токенов решётки

[Результаты опыта](REPORT.md) · [Прогноз против эталона](regression.png) · [Карты при деформации](maps.png) · [Сдвиг вершин](profiles.png)

Вход модели — одна карта формы пиков, 512 × 512. Выходы — реконструкция и оценка трёх векторов ячейки в фиксированной ориентации. Среднее и логарифм дисперсии имеют форму B × 4 × 32 × 32. В этом эксперименте отсутствуют условный DiT и подача ячейки на вход VAE.

## Быстрый запуск

Выполняйте из `map-vae-v2/vit/tokens` с сохранённой структурой вложенных папок. Для готовых весов достаточно Python 3.12, NumPy и PyTorch с поддержкой `weights_only=True`. Для иллюстраций нужны Matplotlib и SciPy. В автономном архиве есть зависимости из родительских папок.

```sh
python verify_tokens.py
python infer.py ../center.npz estimate.npz
python infer.py ../center.npz direct.npz --arm parallel --operator direct --scale 0.96 1.0 1.04
python infer.py ../center.npz moved.npz --arm parallel --operator paired --scale 0.96 1.0 1.04
python infer.py ../center.npz constrained.npz --operator paired_readout --scale 0.96 1.0 1.04
python compare_tokens.py
python plot_tokens.py
python report.py
```

Входной NPZ содержит непустое поле shape_map, одна размеченная карта 512 × 512 из [0,1] в геометрии этого детектора. Пример — CeMgAg. Поля описаны ниже.

- `initial_cell` — прогноз a, b, c (Å), α, β, γ (градусы) приведённой ячейки.
- `lattice_A` — три вектора по строкам в Å. `lattice_tokens_mp20` — те же три строки, поделённые на 46,7425 Å по соглашению CrystalDiT для MP-20. При обучении используется стандартизация, оценённая на train.
- `edit_factor` — общий масштаб длин ячейки. `goal_cell` — запрос относительно оценки исходной карты. `edited_readout` — ответ той же ветки на изменённый латент. `reencoded_readout` — её ответ после декодирования изменённого латента и повторного кодирования карты.
- `maps` и `latent` — полученные карты и пространственные коды. Положения пиков нужно проверять отдельно.

Варианты `control` и `probe_serial` читают один и тот же энкодер с остановленным градиентом от двух голов. У `parallel` и `serial` обучение совместное, вес 0,002. Вариант `strong` использует параллельную ветку с весом 0,02. Режим `direct` меняет латент итеративно через локальную производную головы. `paired` и `paired_readout` используют отдельные модули, обученные только для `parallel`. В этом опыте поддерживается только равномерное изменение длин на ±4% или меньше.

## Повторное обучение

В рабочей копии с отдельной папкой `tokens/run` выполните команды ниже. Сохраните опубликованные веса в другой копии, скрипты перезаписывают одноимённые результаты. Нужен прежний снимок `../run/reference.pt`, файлы `../../geometry.npz`, `../../run/codec/shape-bank.npz`, серии в `../../run` и `../novel.npz`. Вместо DATA укажите папку с полным `shape-bank.npz` из [релиза карт](https://github.com/popoff4rtem/generative-crystallography-VAE-for-diffraction/releases/tag/mcstas-powder-512-labeled-v2). Полный банк не нужен для проверки и вывода. Конфигурация эксперимента — GeForce RTX 4070, PyTorch 2.4.0, CUDA 11.8. Для расчёта метрик нужны также SciPy и scikit-learn.

```sh
python train_tokens.py --data DATA control
python train_tokens.py --data DATA parallel
python train_tokens.py --data DATA serial
python train_tokens.py --data DATA strong
python measure.py DATA control probe_serial parallel serial strong
python paired.py
python compare_tokens.py
python plot_tokens.py
python report.py
python verify_tokens.py
```

Все четыре запуска с ViT начинают с одинаковых весов. Сравнение на четвёртой эпохе каждого запуска. В логах train записаны MSE, KL, штраф проекций, ошибки голов и общий loss. В контроле обе головы продолжают обучаться на отсоединённом от графа μ. Значение суммарной ошибки напрямую сравнивать между вариантами нельзя. В ходе повторения на другом GPU возможны небольшие численные отклонения.

В `run/*.json` находятся итоговые показатели, в `*.jsonl` — ход дообучения. Снимки `paired*.pt` отобраны по минимальной ошибке латентного кода на валидации. Массивы `*-scores.npz` содержат эталоны и оценки, ошибки по примерам, позиции MnO, карты первого полного примера. Для полей reconstruction, isotropic, a-only, static, edit и scores столбцы — MSE, SSIM, число эталонных и найденных вершин, число пар, сумма модулей ошибок по парам в Å. goal_ratio — отношение длины, прочитанной из изменённого кода, к запрошенной длине. real — отклик головы на независимые рендеры относительно их центра. cycle — отношение длин после декодирования и повторного кодирования изменённой и исходной карт. В `intervals.csv` разности first − second, доли записаны от 0 до 1.
