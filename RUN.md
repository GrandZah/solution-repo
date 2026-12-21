# Как получить answer.csv

Два сценария: запустить готовые веса на данных или обучить всё заново. Данные в репозиторий не входят. Команды запускаются из корня репозитория в Linux, нужна видеокарта с CUDA и 16 ГБ памяти (мы считали на T4, Python 3.13, transformers 5.27.1) и доступ к Hugging Face: базовые модели deepvk/RuModernBERT-base и t-tech/T-Decision-1-4B (около 8 ГБ) скачиваются при первом запуске.

## Данные

Положите в папку `data/` в корне репозитория три файла соревнования: `train.csv`, `val.csv`, `test.csv`. Нужны все три и в первом сценарии: train и val используются для сверки весов перед прогнозом. Столбцы `test.csv`: `chat_id,vertical,payload`. Чтобы получить ответ на свои диалоги, положите их вместо `test.csv` с теми же столбцами.

Отдельной предобработки нет: скрипты сами убирают из train повторы val и копии диалогов с разными метками и делят train на четыре части.

## Подготовка (оба сценария)

```bash
set -e
python -m pip install -r requirements.txt
python -c "import torch; assert torch.cuda.is_available(), 'Нужна CUDA'"
export PROJECT="$PWD"
export PRICE_DATA="$PROJECT/data"
export PRICE_WEIGHTS="$PROJECT/weights"
mkdir -p weights predictions
```

`weights/` должна быть пустой: веса и контрольные прогнозы разных запусков не смешивать. Если шаги идут в разных сессиях, переносите папку `src/` и заново задайте переменные. На Kaggle скрипты сами находят CSV и веса в /kaggle/input, если переменные не заданы; каждый нужный файл должен лежать там в одном экземпляре.

## Сценарий 1. Готовые веса

1. Скачайте [архив весов всех 20 моделей](https://disk.yandex.ru/d/d7CWyI6Ad8hPCg) (2,02 ГиБ) и распакуйте его в `weights/`:

   ```bash
   unzip avito_price_weights_lite.zip -d "$PRICE_WEIGHTS"
   ```

2. Посчитайте прогнозы и соберите ответ:

   ```bash
   cd "$PROJECT/predictions"
   python "$PROJECT/src/predict.py"
   cd "$PROJECT"
   python src/answer.py --data data/test.csv --pred predictions --out answer.csv
   python tests/check_answer.py --data data/test.csv --pred predictions
   ```

Результат: `answer.csv` в корне, столбцы `chat_id,target_price` в порядке диалогов `test.csv`. Прогноз всех моделей на test (3 349 диалогов) занимает около 30 минут на одной T4: замер 20.12, 549 с на 1000 диалогов, без загрузки моделей. Сборка ответа и проверка идут на процессоре. Проверка заново собирает ответ, проверяет дословное вхождение в реплику покупателя и реакцию на повреждённые прогнозы; `--expected путь` сравнит с другим файлом ответа.

Перед прогнозом `predict.py` сверяет веса с контрольными прогнозами из архива и останавливается при расхождении от 0,1. Повторить один этап: `python "$PROJECT/src/predict.py" --part bert` или рубрика вместо bert. В `predictions/` должно получиться 4 файла вида `0_test.json` и 16 вида `test_Goods_f0.json`.

## Сценарий 2. Обучить заново

Обучаются четыре RuModernBERT (по одной на часть train) и по четыре адаптера LoRA к T-Decision-1-4B для «Товаров», «Транспорта» и «Недвижимости». Адаптеры «Услуг» начинаются с адаптера «Транспорта» той же части, поэтому «Услуги» обучаются последними.

```bash
cd "$PRICE_WEIGHTS"
python "$PROJECT/src/rubert_train.py"
python "$PROJECT/src/lora_train.py" Goods 0 1 2 3
python "$PROJECT/src/lora_train.py" Transport 0 1 2 3
python "$PROJECT/src/lora_train.py" Realty 0 1 2 3
python "$PROJECT/src/train_services.py" 0 1 2 3
```

Дальше шаг 2 первого сценария.

**Сколько ждать (наши замеры на T4):**

| Этап | Время |
|---|---|
| 4 RuModernBERT | около 12 минут на двух T4 |
| 12 адаптеров трёх рубрик | от 53 до 100 минут каждый; на двух T4 два параллельно, всего около 5–10 часов |
| 4 адаптера «Услуг» | около 100 минут каждый, последовательно, около 7 часов |
| Прогноз и сборка | около 30 минут |

Всего около 18–28 часов работы одной T4; на двух T4 около 13–17 часов по часам.

**Где и сколько стоит.** Мы обучали на Kaggle (две T4, бесплатно, лимит 30 часов видеокарты в неделю) и в Colab, разбивая обучение на несколько запусков: скрипты принимают номера частей, например `python "$PROJECT/src/lora_train.py" Goods 2 3` или `python "$PROJECT/src/rubert_train.py" 0 2`. В Colab T4 стоила 1,32 вычислительной единицы в час (замер 20.12), то есть всё обучение около 24–36 единиц.

| Модель | Веса | Контрольные прогнозы |
|---|---|---|
| RuModernBERT | 0.pt … 3.pt | 0_val.json … 3_val.json |
| Goods, Transport, Realty | lora_Goods_f0.pt и т. д. | lora_Goods_f0_ep2.json и т. д. |
| Services | move_f0.pt … move_f3.pt | move_f0_ep2.json … move_f3_ep2.json |

Для прогноза нужны все 20 файлов весов и 20 контрольных файлов одного запуска.

**Метрики и пороги.** Скрипты обучения пишут отложенные прогнозы train: `0_dev.json` … `3_dev.json` у BERT и `*_ep2.json` у адаптеров. По ним `evaluate.py` считает F1 рубрик, подбирает пороги и сравнивает ансамбль с выбором только из вариантов 4B:

```bash
python src/evaluate.py --split dev --pred "$PRICE_WEIGHTS"
```

Для наших моделей это 0,90777 и пороги 0,50, 0,46, 0,50, 0,42. Из архива готовых весов эта команда не повторяется: в нём нет `*_dev.json`, а `*_ep2.json` урезаны до 60 диалогов.

## Проверка на val (оба сценария)

```bash
mkdir -p "$PROJECT/val_predictions" && cd "$PROJECT/val_predictions"
python "$PROJECT/src/predict.py" --split val
cd "$PROJECT"
python src/evaluate.py --split val --pred val_predictions
```

Для наших моделей это 0,91676.

## Быстрая проверка на CPU

Без данных и видеокарты можно проверить поиск сумм, объединение оценок и выбор между ценой и NONE:

```bash
python -m unittest discover -s tests
python behavior/check.py
python behavior/score.py
```

Последние две команды проверяют 480 искусственных примеров; прогнозы моделей для них лежат в behavior/predictions/.
