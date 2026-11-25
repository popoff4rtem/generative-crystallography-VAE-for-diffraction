# Файлы релиза

Скачайте нужные ZIP с [страницы релиза](https://github.com/popoff4rtem/generative-crystallography-VAE-for-diffraction/releases/tag/square-cvae-research-v1) и распакуйте их **в корень этой ревизии**. В каждом архиве уже есть папка `results/` и исходные подпапки экспериментов. Для генерации с DiT понадобятся архивы DiT и квадратного cVAE.

| Архив | Основные файлы после распаковки |
|---|---|
| [square-models.zip](https://github.com/popoff4rtem/generative-crystallography-VAE-for-diffraction/releases/download/square-cvae-research-v1/square-models.zip) | `results/square/full_sweep/stage1.pt`, `stage2.pt` в той же папке и экспорты латентов |
| [physical-models.zip](https://github.com/popoff4rtem/generative-crystallography-VAE-for-diffraction/releases/download/square-cvae-research-v1/physical-models.zip) | `results/physical/bragg-hybrid/stage1.pt` для задания d_max, остальные физические модели и карты |
| [dit-models.zip](https://github.com/popoff4rtem/generative-crystallography-VAE-for-diffraction/releases/download/square-cvae-research-v1/dit-models.zip) | `results/dit/full/mean-scaled/dit.pt`, прочие варианты DiT и примеры генерации |

Вложение [SHA256SUMS.txt](https://github.com/popoff4rtem/generative-crystallography-VAE-for-diffraction/releases/download/square-cvae-research-v1/SHA256SUMS.txt) содержит SHA-256 архивов. Например, в PowerShell `Get-FileHash square-models.zip -Algorithm SHA256` выдаст хеш для сравнения. Для проверки отдельных файлов используйте [контрольные суммы результатов](artifacts.sha256). Пути в этом списке отсчитываются от папки `results/`.

30 классов представлены в [публичном датасете](https://huggingface.co/datasets/popoff4rtem/Diffraction-Dataset-For-Generative-Models). Команда `python -m Experiments.dit_audit.fetch inputs` загружает исходный датасет и два архивных чекпойнта с проверкой SHA-256.
