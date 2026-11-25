# Повтор экспериментов на одной CUDA-карте

Базовая ревизия Git — `82535581e39dc0fc34785e4848ed81101f2ecf29`. Все модули вызываются из корня исследовательского репозитория. Код, разбиение, графики и метрики входят в эту ревизию. Чтобы использовать готовые веса и выборки, распакуйте ZIP-вложения релиза в корень репозитория. [Состав и скачивание](downloads.md) Для новых запусков используйте пустые каталоги результатов.

## Окружение и входы

Использована Windows, Python 3.11.8, RTX 4070 12 ГБ, CUDA 12.6 в PyTorch 2.8.0. Все нейросетевые проходы используют autocast FP16, обучение — масштабирование градиента. Потери, статистики апостериорного распределения, коэффициенты шума и накопление метрик используют FP32. Ранжирование, доверительные интервалы и малые матрицы при вычислении FID используют также CPU FP64. Физическая калибровка таблиц выполняется на CPU. Одновременно запускается только одна GPU-команда.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r Experiments/requirements-research.txt
python -m pip install diffusers==0.35.2 accelerate==1.10.1
python -m Experiments.dit_audit.fetch inputs
```

Загрузчик получает таблицу Hugging Face и два официальных файла Git LFS. Перед использованием сверяет SHA256. В репозитории уже есть разбиение и таблица свойств, так что для обучения не требуется устанавливать McStas. Полное восстановление физических таблиц из исходников McStas 3.3, с проверками строк отражений и калибровки, описано в [отчёте о порошках](powders/README.md).

## Квадратный cVAE

Короткий проверочный запуск использовал 2 совместные эпохи и 1 эпоху декодера. Основной компактный контроль и расширенный полноразмерный эксперимент имеют разные каталоги и отдельные итоги отбора. Параметры seed, фильтра, разбиения и интерполяции совпадают.

```powershell
python -m Experiments.square.run --data inputs/seg_maps_dataset.pkl --manifest results/square/manifest.csv --out results/square/pilot --joint 2 --decoder 1 --classifier inputs/ResNet_18_classifier_diffractions.pth
python -m Experiments.square.run --data inputs/seg_maps_dataset.pkl --manifest results/square/manifest.csv --out results/square/compact --joint 24 --decoder 6 --classifier inputs/ResNet_18_classifier_diffractions.pth
python -m Experiments.square.sweep --data inputs/seg_maps_dataset.pkl --manifest results/square/manifest.csv --classifier inputs/ResNet_18_classifier_diffractions.pth --out results/square/full_sweep --embed 512 --depth 6 --heads 8 --joint 30 --decoder 6 --interval 5 --batch 8 --pull .8 --push .00042 .01 .05 .2
```

Экспорты `latents_train.pt`, `latents_val.pt`, `latents_test.pt` содержат сырые μ и logvar формы [N,4,32,32], класс и уникальный ключ карты. Для повторного извлечения выбранного чекпойнта служит отдельный режим.

```powershell
python -m Experiments.square.run --data inputs/seg_maps_dataset.pkl --manifest results/square/manifest.csv --extract results/square/compact/stage2.pt --out results/reextract
```

## Геометрия и условная генерация

Команды ниже восстанавливают основное сравнение компактных моделей, контроль нулевого веса и испытание на пяти соединениях. Для физической сети значение свойства нормируется на соединениях обучающей части. Подробности выбора и интерфейс генерации описаны в [руководстве физического cVAE](../Experiments/physical/README.md).

```powershell
$common = @('--data','inputs/seg_maps_dataset.pkl','--manifest','results/square/manifest.csv','--properties','results/powders/properties.csv','--control','results/square/compact/stage2.pt','--classifier','inputs/ResNet_18_classifier_diffractions.pth','--epochs','24','--decoder-epochs','6','--batch-size','8','--seed','42')
python -m Experiments.physical.train @common --output results/physical/known
python -m Experiments.physical.train @common --output results/physical/transfer --holdout C_diamond Pt BeO UO2 C_graphite
python -m Experiments.physical.evaluation --rerun-comparison results/physical/known
python -m Experiments.physical.train @common --output results/physical/bragg-known --bragg --weights .2
python -m Experiments.physical.train @common --output results/physical/bragg-transfer --bragg --weights .2 --holdout C_diamond Pt BeO UO2 C_graphite
python -m Experiments.physical.conditional_prior results/physical/known
python -m Experiments.physical.conditional_prior results/physical/transfer
python -m Experiments.physical.conditional_prior results/physical/bragg-known
```

У полноразмерной физической модели размеры сети читаются из выбранного полноразмерного контроля. Коэффициент геометрии 0,2 перенесён из поиска на компактных моделях. Для финального декодера отбирается эпоха по валидационному SSIM. Пример генерации использует только физический чекпойнт, три запрошенных значения в ангстремах и seed.

```powershell
python -m Experiments.physical.train --data inputs/seg_maps_dataset.pkl --manifest results/square/manifest.csv --properties results/powders/properties.csv --control results/square/full_sweep/stage2.pt --classifier inputs/ResNet_18_classifier_diffractions.pth --output results/physical/bragg-full --bragg --weights .2 --pull .8 --push .01 --epochs 30 --decoder-epochs 6 --select-decoder --batch-size 8 --seed 42
python -m Experiments.physical.evaluation --checkpoint results/physical/bragg-full/stage2.pt --values 2.0 3.0 4.0 --seed 42 --output results/physical/bragg-full/example.npz
python -m Experiments.physical.hybrid --encoder results/physical/bragg-known/stage1.pt --decoder results/physical/bragg-full/stage2.pt --output results/physical/bragg-hybrid --epochs 6 --seed 42
python -m Experiments.physical.conditional_prior results/physical/bragg-full
python -m Experiments.physical.conditional_prior results/physical/bragg-hybrid
python -m Experiments.physical.evaluation --checkpoint results/physical/bragg-hybrid/stage1.pt --values 2.0 3.0 4.0 --seed 42 --output results/physical/bragg-hybrid/example.npz
python -m Experiments.physical.distances results/physical/known results/physical/bragg-known results/physical/transfer results/physical/bragg-transfer results/physical/bragg-full results/physical/bragg-hybrid --heatmap results/physical/cluster-distances.png
```

## Проверки на исходных матрицах и при меньшем числе нейтронов

Архивный cVAE оценивается на тех же 180 картах в двух разрешениях. Дополнительная проверка использует все ранее исключённые карты 23 подходящих веществ при 5·10⁷ нейтронов. Команда `--prepare-only` фиксирует состав выборки по хешам до оценки. Для гибрида проверяются оба сохранённых состояния.

```powershell
python -m Experiments.split_audit --data inputs/seg_maps_dataset.pkl --manifest results/square/manifest.csv
python -m Experiments.square_legacy_eval --data inputs/seg_maps_dataset.pkl --manifest results/square/manifest.csv --checkpoint inputs/Conditional_ViT_VAE_bound_state_fine_tuned.pth
$audit = @('--data','inputs/seg_maps_dataset.pkl','--manifest','results/square/manifest.csv','--properties','results/powders/properties.csv','--out','results/independent_maps')
python -m Experiments.independent_maps @audit --prepare-only
python -m Experiments.independent_maps @audit --control results/square/full_sweep/stage2.pt --physical Bragg-full=results/physical/bragg-full/stage2.pt Bragg-compact=results/physical/bragg-known/stage2.pt Hybrid-initial=results/physical/bragg-hybrid/stage1.pt Hybrid-adapted=results/physical/bragg-hybrid/stage2.pt
```

## Исторический и квадратный DiT

На компактном контроле сценарий `suite` последовательно выполняет тест запоминания, возврат случайного шума и времени, четыре полных запуска на всех 1 440 тренировочных матрицах. При batch=16 полный запуск имеет 90 обновлений на эпоху, 1 800 шагов соответствуют 20 эпохам. Каталог отдельного варианта должен быть пустым до его запуска. Новый тест использует общий seed 941, валидационный банк создаётся из seed 42+2. При повторной генерации все четыре варианта получают одинаковые начальные случайные числа и классы.

```powershell
python -m Experiments.dit_audit.history --pkl inputs/seg_maps_dataset.pkl --checkpoint inputs/Conditional_ViT_VAE_bound_state_fine_tuned.pth
python -m Experiments.dit_audit.suite --latents results/square/compact --out results/dit
python -m Experiments.dit_audit.test --latents results/square/compact --out results/dit
python -m Experiments.dit_audit.generation --data inputs/seg_maps_dataset.pkl --vae results/square/compact/stage2.pt --classifier inputs/ResNet_18_classifier_diffractions.pth --manifest results/square/manifest.csv --out results/dit --checkpoints results/dit/sample/dit.pt results/dit/mean/dit.pt results/dit/sample-scaled/dit.pt results/dit/mean-scaled/dit.pt
```

Подтверждающие запуски на полноразмерном энкодере и генерация одной матрицы для Al выполняются следующими командами. Основной код использует один GPU, библиотечная проверка запускается в режиме Accelerate FP16.

```powershell
python -m Experiments.dit_audit.suite --latents results/square/full_sweep --out results/dit/full --arms sample mean sample-scaled mean-scaled
python -m Experiments.dit_audit.test --latents results/square/full_sweep --out results/dit/full
python -m Experiments.dit_audit.generation --data inputs/seg_maps_dataset.pkl --vae results/square/full_sweep/stage2.pt --classifier inputs/ResNet_18_classifier_diffractions.pth --manifest results/square/manifest.csv --out results/dit/full --checkpoints results/dit/full/sample/dit.pt results/dit/full/mean/dit.pt results/dit/full/sample-scaled/dit.pt results/dit/full/mean-scaled/dit.pt
python -m Experiments.dit_audit.framework --latents results/square/full_sweep --out results/dit/full
python -m Experiments.dit_audit.framework_plot results/dit/full
python -m Experiments.dit_audit.compare_fid results/dit/full/generation.json
python -m Experiments.dit_audit.sample --dit results/dit/full/mean-scaled/dit.pt --vae results/square/full_sweep/stage2.pt --material Al --seed 941 --out results/dit/full/sample_Al.npz
```

Для каждого сохранённого запуска конфигурация лежит рядом с весами. Параметр `train_sha256` в DiT относится к файлу экспорта, а `vae_sha256` в отчёте генерации — к декодировавшему чекпойнту. Разные версии CUDA и PyTorch могут дать отличающиеся округления FP16.
