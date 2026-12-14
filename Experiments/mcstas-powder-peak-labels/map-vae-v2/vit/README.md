# Безусловный ViT VAE для карт 512 × 512

**[Новый опыт с тремя токенами решётки и проверкой сдвига пиков](tokens/REPORT.md)**

[Отчёт](REPORT.md) · [Реконструкции](figures/reconstruction.png) · [Карты при деформации](figures/motion.gif) · [t-SNE](figures/tsne.png) · [Изменение только a](figures/profile-a-only.png) · [Контроль MnO](figures/mno.png)

В папке `run` лежат пять снимков ViT VAE и четыре отдельных модуля движения. Для вывода достаточно Python 3.12, NumPy и PyTorch с поддержкой `weights_only=True`. Для проверки можно использовать CPU. В архиве релиза сохранена нужная часть родительского каталога. Выполняйте команды из `map-vae-v2/vit`.

## Проверка и вывод

```sh
python verify.py
python infer.py center.npz reconstruction.npz
python infer.py left.npz linear.npz --end right.npz --frames 5
python infer.py left.npz learned.npz --end right.npz --frames 5 --method learned
python infer.py left.npz transported.npz --end right.npz --method transport
python infer.py center.npz moved.npz --method learned --strain -0.04 -0.02 0 0.02 0.04
python infer.py center.npz single.npz --method transport --strain -0.04 -0.02 0 0.02 0.04
```

Входной NPZ содержит поле `shape_map`, одна карта 512 × 512 из [0,1] в геометрии этого детектора. Примеры left, center, right относятся к CeMgAg при −4, 0 и +4%. Выходные поля — `maps` размера N × 512 × 512, `latent` размера N × 4 × 32 × 32 и метаданные режима. По умолчанию загружается `refined`, вариант без физических штрафов доступен через `--name reference`. Для GPU добавьте `--device cuda`. Для изменения только a доступно `--axis a-only` в режиме одной карты с `--method learned`.

`--end` задаёт второй наблюдаемый конец. При `--strain` используется только одна наблюдаемая карта и заданная относительная деформация. Значения 0,04 и −0,04 означают увеличение и уменьшение на 4%. Обученный путь между концами проверен при долях 0,25, 0,50 и 0,75. Другие доли служат для визуализации. Одноосное изменение нельзя точно описать общим масштабированием. Никакой режим не восстанавливает из нормированной карты исходные абсолютные интенсивности.

## Повторное обучение

На RTX 4070 использовались PyTorch 2.4.0 и CUDA 11.8. Нужны NumPy, SciPy, scikit-learn, для фигур также Matplotlib и Pillow. В отдельной рабочей копии каталога сохраните опубликованный `vit/run` под другим именем перед повторением. Скрипты сохраняют файлы с теми же именами. Каталоги выше `vit` оставьте на месте.

Вместо DATA укажите каталог с полным `shape-bank.npz` из [релиза 512 labeled v2](https://github.com/popoff4rtem/generative-crystallography-VAE-for-diffraction/releases/tag/mcstas-powder-512-labeled-v2). SHA-256 и хеши контрольных файлов записаны в [inputs.json](inputs.json). В `../run/codec` находятся только координаты детектора. Данные разделены заранее по составам. Для пересчёта дескрипторов есть `../geometry.py` с зависимостью Gemmi.

```sh
python fit.py --data DATA --name joint --width 128 --depth 3 --heads 2 --batch 32 --epochs 16
python fit.py --data DATA --name physical --start run/joint.pt --epochs 6 --lr 0.00018 --metric-weight 0.006 --path-weight 0.04
python fit.py --data DATA --name matched --start run/joint.pt --epochs 6 --lr 0.00018
python fit.py --data DATA --name refined --start run/physical.pt --epochs 4 --lr 0.00009 --decoder
python fit.py --data DATA --name reference --start run/matched.pt --epochs 4 --lr 0.00009 --decoder
python bridge.py refined
python bridge.py reference
python strain.py refined
python strain.py reference
python audit.py --data DATA joint physical matched reference refined reference-bridge refined-bridge reference-transport refined-transport blend registration
python summarize.py
python figures.py
python verify.py
```

`verify.py` проверяет опубликованные снимки, контрольные суммы, воспроизведение примеров на CPU и согласованность метрик. Повторный запуск обучения может дать слегка другие числа из-за вычислений на GPU. Параметр `--resume` использует локальный файл последней эпохи с состоянием оптимизатора. В опубликованных весах сохранены только выбранные по валидации состояния. `bench.py` измеряет время на случайных входах.

Для теста уже достаточно приложенного `novel.npz`. Для повторного рендера в полном рабочем каталоге симулятора с нативным ядром из McStas, библиотеками, пучками и структурами нужен вызов `python vit/novel.py --root КОРЕНЬ_СИМУЛЯТОРА --out vit` из `map-vae-v2`. Он использует тот же генератор, что и `capacity/fresh.py`, проверяет перенос на контрольной фазе и исключает ключи двух предыдущих наборов. Повторный рендер не входит в автономную проверку.

## Устройство результатов

- [reconstruction.csv](reconstruction.csv) содержит реконструкцию по среднему коду, границы патчей и свойства латента. Показатели латента и швов в обеих строках каждого запуска вычислены только по непустым картам.
- [paths.csv](paths.csv) разделяет прогноз между двумя краями и действие из одной точки. Все ранее применявшиеся серии и новая проверка разделены по полю group. Результаты представлены для всех серий и для серий, в которых размечены все пять кадров.
- [intervals.csv](intervals.csv) даёт парные разности first − second с 95% интервалами. [mno.csv](mno.csv) хранит положения вершин в Å, пустое поле означает пропуск.
- В `*-scores.npz` столбцы quality, old, fresh, novel и прогнозов из одной карты содержат MSE, SSIM, число эталонных пиков, число найденных пиков, число совпадений, сумму абсолютных ошибок d в Å. У sampled только MSE и SSIM. Порядок карт задан полем split в geometry.npz, порядок серий задан полем metadata их NPZ. Поля с картинками сохраняют 2D пиксели в float16 после расчёта метрик.
- В `*.jsonl` поле train содержит общую ошибку, MSE, KL, ошибку нормальных проекций, ошибку расстояний и порядка, ошибку пути. Члены приведены до умножения на веса. В журналах исключены локальные пути из предупреждений PyTorch.
- Исходный класс из `Experiments/Sapatial_UnConditional_ViT_VAE_model.py`, Git blob `33c3769287a4111268afc488521538bc05a68d47`. В `spatial.py` отключён возврат неиспользуемых весов внимания и сборка патчей переписана на операции PyTorch. Ширина, глубина и размер патча выбраны для эксперимента. Старые веса из статьи не загружались.
