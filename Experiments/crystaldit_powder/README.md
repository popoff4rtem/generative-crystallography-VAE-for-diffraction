# Физически обусловленная генерация порошковых карт

[Отчёт с дифракционными картами и t-SNE](REPORT.md) · [Релиз с данными, генератором и весами](https://github.com/popoff4rtem/generative-crystallography-VAE-for-diffraction/releases/tag/crystaldit-powder-physics-v1)

## Запуск обученного генератора

Архив `generator.zip` содержит код, веса итогового cVAE и DiT, обратимое преобразование латента, калибровку декодера, обученный базис и 30 описаний порошковых структур. Распакуйте его в отдельный каталог и запустите команды из этого каталога. Проверено с Python 3.12 на macOS ARM64. Для генерации достаточно CPU.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python generator.py data/example-Al.json Al.npy --seed 941
python generator.py data/example-Al.json Al-expanded.npy --seed 941 --scale 1.05
```

Результат — вероятность сегментации в массиве float32 размером 512×512. Вертикальная координата — длина волны от 0,1 до 10 Å, горизонтальная — угол 2θ от −170° до +170°. Сравнивайте собственные деформации при одном seed. `--scale` согласованно растягивает ячейку и все d. Для произвольно изменённой структуры передайте свои согласованные ячейку, атомные позиции и нейтронные отражения по образцу JSON. Число и состав атомов могут меняться. Эксперимент с пятью исключёнными веществами в отчёте показывает точность такого переноса.

## Архивы

| Файл в релизе | Содержимое |
|---|---|
| `powder-dataset.zip` | Готовый DataFrame `diffraction_with_structures.pkl` с 3600 матрицами и колонкой `powder_structure`. Также индекс строк, структуры, 30 исходных LAZ и проверочные таблицы |
| `generator.zip` | Готовый генератор, пример Al, веса, детекторный базис и структурная библиотека |
| `experiments.zip` | Код, классификатор, веса, метрики, тренировочные журналы, латенты и карты первого seed для основного эксперимента, пилота и экспериментов с исключёнными веществами |
| `all-detector-maps.zip` | Все 1800 генераций двух итоговых моделей, точные native float32 до интерполяции, порядок матриц и пять seed. Полный вывод 512×512 восстанавливается без новой генерации |
| `gpu-repeat.zip` | Повторное обучение DiT на домашней RTX 4070, веса, журнал, метрики, карты и компактная запись всех 900 генераций |
| `report.html` | Отчёт с встроенными сравнительными рисунками для просмотра без сети. Репозиторные ссылки ведут к полной версии файлов на GitHub |
| `SHA256SUMS.txt` | Контрольные суммы архивов и отчёта |

## Полное воспроизведение

Распакуйте `experiments.zip` и `powder-dataset.zip` в один каталог. Для проверки физической разметки не нужно заново скачивать справочные данные. Поддерживается и исходный `seg_maps_dataset.pkl`, SHA-256 `0ad22ae3df7b52982db4fc5752d9f49777c4530c652c062c3170c1f2eac94234`. Используйте доверенный опубликованный pickle. [Исходные матрицы](https://huggingface.co/datasets/popoff4rtem/Diffraction-Dataset-For-Generative-Models/tree/c0650b853d86ea47227fcd7c0e9596d2f557c500)

```sh
python prepare.py diffraction_with_structures.pkl cache
python fit.py
python normal_latent.py
python evaluate.py
python validate_latent.py
python response.py
python controls.py
python export_maps.py all-detector-maps.zip
```

На Mac при проблемах с системными шрифтами можно задать `MPL_IGNORE_SYSTEM_FONTS=1` и собственный `MPLCONFIGDIR`. `evaluate.py` применяет MPS, если он доступен, иначе CPU. Обучение компактных сетей выполняется на CPU. Отбор контрольной точки проводился на валидации. Итоговые настройки `temperature=0.35`, `residual_noise=0.35`, `sharpen=1`. Код, журналы и веса относятся к фактическому запуску на Mac. Прежние отчёт и архивы RTX 4070 остаются отдельной точкой сравнения.

В исходном эксперименте 1440/180/180 карт. Для строгого теста на пяти веществах:

```sh
python holdout_basis.py
export POWDER_CACHE=holdout POWDER_RESULTS=hold-strong
python fit.py
python normal_latent.py
python validate_latent.py
python response.py
python plot_maps.py --novel
unset POWDER_CACHE POWDER_RESULTS
```

Для парного сравнения скачайте `all-generations-dit.zip` предыдущего релиза, затем вызовите `python compare_release.py /path/to/all-generations-dit.zip`. Для проверки переноса на прежний ViT используйте `python adapt_previous.py --repo /path/to/previous-checkout --weights /path/to/run4070`. В каталоге весов должны быть `decoder.pt` и `dit.pt` из предыдущего релиза. Для рисунков сравнения передайте `plot_maps.py --previous /path/to/previous/dit.npz`. [Предыдущий релиз](https://github.com/popoff4rtem/generative-crystallography-VAE-for-diffraction/releases/tag/rtx4070-square-cvae-dit-v2)

## Источники

Порошковые параметры взяты из нейтронных таблиц McStas 3.3, со ссылкой на конкретный файл и хеш для каждой записи. Результаты предыдущей проверки этих таблиц по линиям сохранены в `data/properties.csv` и `data/reference_cells.csv`. Отображение элементов в координаты таблицы Менделеева воспроизводит исходную реализацию CrystalDiT. [McStas](https://downloads.mcstas.org/mcstas-3.3/unix/mcstas-comps-3.3-src.tar.gz) · [CrystalDiT](https://github.com/hanyi2021/CrystalDiT)
