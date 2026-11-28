# Повтор обучения DiT на домашней RTX 4070

Обучен новый DiT на фиксированном cVAE и тех же физических условиях. PyTorch 2.4.0, CUDA 11.8, GeForce RTX 4070, seed обучения 1791, 2401 шаг. В отчёте приведено среднее пяти генеративных seed. Файлы `training.tsv`, `device.json`, `physical-dit-4070.pt` получены на Windows-ПК. Качество измерено общим оценщиком на Mac.

Распакуйте `gpu-repeat.zip` рядом с содержимым `generator.zip`. Файл `gpu-repeat/test-coefficients.npz` содержит 900 наборов коэффициентов нативного декодера, ключи тестовых строк, пять seed и SHA-256 всех пяти батчей. При выпуске массивы восстановлены и сверены побайтно. Команда записывает все 900 карт как пять массивов 180×250×480 в указанном каталоге. Для квадратного выхода применяется bilinear interpolate до 512×512 с align_corners=False и antialias=True. Проверка точного хеша требует совпадения численного ядра матричного умножения и генератора случайных чисел. Готовые иллюстративные карты находятся в `representative-maps.npz`.

```sh
python gpu-repeat/replay.py --out generated-4070
```

Для повторения обучения скопируйте `fit.py` в каталог рядом с `repeat.py` и `training-bank.npz`, затем запустите `python repeat.py train` на CUDA-машине. Для повторения оценки распакуйте `experiments.zip` и `powder-dataset.zip`, создайте нативные референсы командой из главного README, запустите `python gpu-repeat/repeat.py evaluate`. Для повторного создания банка на обучающем наборе предусмотрена `python gpu-repeat/repeat.py pack`.
