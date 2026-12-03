# Форма и интенсивность дифракционных пиков

**Расширенный набор содержит 20 005 карт.** Добавлены 10 000 новых составов. [Общий датасет](https://github.com/popoff4rtem/generative-crystallography-VAE-for-diffraction/releases/tag/mcstas-powder-512-labeled-v2) · [Результаты второй серии](gpu-render/extension-10k/REPORT.md) · [Загрузчик для обучения](gpu-render/extension-10k/README.md)

На RTX 4070 рассчитаны и размечены 10 005 карт размером 512 × 512. Каждая запись связана с исходной структурой, числом обнаруженных пиков, их положениями и относительными высотами. [Итоговый отчёт и метрики разметки](gpu-render/dataset/REPORT.md) · [Скачать карты, физические параметры и профили пиков](https://github.com/popoff4rtem/generative-crystallography-VAE-for-diffraction/releases/tag/mcstas-powder-512-labeled-v1)

Разметка для генеративных моделей на 11 расчётных картах McStas и шести именованных картах SwinWnet. Для каждого наблюдаемого максимума сохранены его положение, форма с единичной вершиной и пиковая интенсивность относительно сильнейшего пика той же карты. Для каждой карты также сохранено число наблюдаемых вершин.

[Отчёт, определение полей и результаты проверки](labeling-generative/README.md) · [Скачать весь эксперимент одним ZIP-файлом](https://github.com/popoff4rtem/generative-crystallography-VAE-for-diffraction/releases/download/mcstas-powder-peak-labels-v1/generative-peak-labels.zip)

![Слабые пики LaBr₃ и их высоты в независимой симуляции](labeling-generative/LaBr3-low-d.png)

[Идентификация всех 78 пиков по литературе и событиям McStas](peak-indexing/README.md)

[Магнитный контроль MnO, сравнение с HRPT и обучающая выборка из 9 999 составов](magnetic-mno/README.md)

[Входы и программа рендера на RTX 4070, проверка CPU и статус GPU](gpu-render/README.md)

## Повторить расчёт

Из этого каталога выполните команду для одной исходной карты. Потребуются NumPy, pandas и SciPy.

```bash
python d_intervals.py new-elements/LaBr3/raw-500M-split16/LaBr3/000.pkl my-output --target generative
```

Для полной проверки понадобятся также matplotlib и PyTorch.

```bash
python check_peak_shapes.py reproduced --published-test reference/test_data.pkl
```

[Исходные карты десяти порошков](pilot512-raw/) · [Контрольные события](pilot512-events/) · [Данные LaBr₃](new-elements/LaBr3/) · [Шесть карт SwinWnet и результаты обоих режимов](labeling-generative/SwinWNet/) · [Опубликованный тест SwinWnet, исходная ревизия](https://github.com/popoff4rtem/SwinWNet-A-Deep-Learning-framework-for-multimodal-processing-of-2D-neutron-diffraction-data/blob/54ecb4b00eb5518bbe16b4f809c4ad2029383304/datasets/test_data.pkl)
