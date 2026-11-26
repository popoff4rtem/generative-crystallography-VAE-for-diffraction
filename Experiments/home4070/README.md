# Повтор запуска на RTX 4070

Эксперимент продолжает квадратный cVAE из коммита `91190b14592b0efb2faefbd14924e136e16b5156`. [Численные результаты и карты](../../results/rtx4070-512/README.md).

На машине обучения использовались Windows, Python 3.12.4, RTX 4070 (12 ГБ), драйвер 610.88, PyTorch 2.4.0 с CUDA 11.8, torchvision 0.19.0, torchmetrics 1.7.4, NumPy 1.26.4, pandas 2.2.2, SciPy 1.15.2, scikit-learn 1.4.2, einops 0.8.2. Для вывода рисунков нужен Matplotlib. Веса классификатора и исторического cVAE проверяются загрузчиком по SHA-256.

## Входы

Выполняйте команды из корня репозитория в окружении с CUDA. Получите датасет и веса исходных моделей, затем извлеките `results/square/full_sweep/stage1.pt` из [архива предыдущего исследования](https://github.com/popoff4rtem/generative-crystallography-VAE-for-diffraction/releases/download/square-cvae-research-v1/square-models.zip). Используйте пустую папку `run4070` для независимого повтора. Обучение может переиспользовать уже завершённые этапы в этой папке.

```sh
python -m Experiments.dit_audit.fetch inputs
```

## Обучение и оценка

```sh
python -m Experiments.home4070.train_square
python -m Experiments.home4070.select_decoder
python -m Experiments.home4070.train_diffusion
python -m Experiments.home4070.measure paper joint decoder dit
python -m Experiments.home4070.measure figures
```

Для оценки готовых весов достаточно распаковать `trained-models.zip` из нового релиза в корень репозитория и выполнить последние две команды. Порядок меток задаёт сохранённый манифест. Файл `measure.py` фиксирует пять seed для генерации и четыре вещества для основной иллюстрации. Дополнительные рисунки охватывают все 30 материалов.

`train_square.py` проверяет SHA-256 начального чекпойнта, ранжирует пары по валидационному FID, замораживает энкодер при дообучении декодера и проверяет побитовое равенство его весов после второго этапа. Журнал времени включает тренировочные эпохи. `train_diffusion.py` обучает DiT на стандартизованных μ с валидационным выбором по FID сгенерированных карт. Скрипт `finish_run.py` — вспомогательный запуск для Windows для обучения DiT и оценки после экспорта и выбора декодера.

## Дополнительные файлы

Релиз содержит выбранные совместный cVAE, декодер после этапа MSE и DiT, сохранённые чекпойнты остальных кандидатов, латенты train/validation/test и массивы карт. Архивы весов, латентов и избранных примеров включают хеши файлов, а `SHA256SUMS.txt` содержит хеши самих архивов. Для каждой модели в `diffraction-arrays.zip` лежат исходные значения карт на собственной сетке для одного примера каждого класса (seed 941) и попарные PSNR/SSIM для всех тестовых строк и пяти seed.

Архивы `all-generations-paper.zip`, `all-generations-joint.zip`, `all-generations-decoder.zip` и `all-generations-dit.zip` содержат по 900 карт, по 180 на каждый из пяти seed. `all-reconstructions.zip` содержит все 180 исходных тестовых карт и по 180 реконструкций каждой из трёх версий cVAE. Внутри каждого архива `order.json` задаёт построчный порядок и вещество, а файлы NPY содержат батчи вероятностей в float32 при родном разрешении. Контрольные суммы этих пяти архивов входят в общий `SHA256SUMS.txt`.

Для воспроизведения реконструкций выполните `python -m Experiments.home4070.reconstruction`.
