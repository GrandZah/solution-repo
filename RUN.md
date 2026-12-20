# Как получить answer.csv

Команды ниже запускаются из корня репозитория в Linux. Для полной сборки нужны исходные CSV, CUDA и доступ к Hugging Face для загрузки базовых моделей. Мы обучали на двух T4 на Kaggle (Python 3.13, transformers 5.27.1) и одной T4 в Colab. Данные, обученные веса и прогнозы в репозиторий не входят.

## Быстрая проверка на CPU

Без данных и установки зависимостей можно проверить поиск сумм, объединение оценок и выбор между ценой и NONE.

```bash
python -m unittest discover -s tests
python behavior/check.py
python behavior/score.py
```

Последние две команды проверяют достижимость эталонов в 480 искусственных примерах и точность двух простых правил. Прогнозы моделей для этих примеров лежат в behavior/predictions/, поэтому score.py печатает и столбцы BERT, 4B и решения.

## 1. Подготовка

Положите train.csv, val.csv и test.csv в data/. Используйте отдельный пустой каталог для весов и контрольных прогнозов. В примере пути абсолютные, поскольку скрипты пишут результаты в текущую рабочую папку.

```bash
set -e
python -m pip install -r requirements.txt
python -c "import torch; assert torch.cuda.is_available(), 'Нужна CUDA'"
export PROJECT="$PWD"
export PRICE_DATA="$PROJECT/data"
export PRICE_WEIGHTS="$PROJECT/weights"
mkdir -p weights predictions
```

Если этапы выполняются в разных сессиях, переносите всю папку src/ и заново задавайте переменные окружения. На Kaggle скрипты могут найти исходные файлы и веса в /kaggle/input, если переменные не заданы. Каждый нужный файл должен лежать там в одном экземпляре.

## 2. Обучение

Сначала обучаем четыре модели RuModernBERT и по четыре адаптера для трёх рубрик. Затем каждый адаптер «Транспорта» служит начальной точкой для «Услуг» с тем же номером фолда.

```bash
cd "$PRICE_WEIGHTS"
python "$PROJECT/src/rubert_train.py"
python "$PROJECT/src/lora_train.py" Goods 0 1 2 3
python "$PROJECT/src/lora_train.py" Transport 0 1 2 3
python "$PROJECT/src/lora_train.py" Realty 0 1 2 3
python "$PROJECT/src/train_services.py" 0 1 2 3
```

Файлы move_ это адаптеры «Услуг», начатые с адаптера «Транспорта». Один адаптер остальных рубрик на T4 учится от 53 до 100 минут. На двух T4 скрипт обучает два фолда параллельно. Можно запускать по частям, например python "$PROJECT/src/lora_train.py" Goods 2 3. Скрипт для «Услуг» выполняет фолды последовательно. RuModernBERT тоже можно обучать по фолдам: python "$PROJECT/src/rubert_train.py" 0 2.

| Модель | Веса | Контрольные прогнозы |
|---|---|---|
| RuModernBERT | 0.pt … 3.pt | 0_val.json … 3_val.json |
| Goods, Transport, Realty | lora_Goods_f0.pt и т. д. | lora_Goods_f0_ep2.json и т. д. |
| Services | move_f0.pt … move_f3.pt | move_f0_ep2.json … move_f3_ep2.json |

Для следующего шага нужны все 20 файлов весов и 20 соответствующих контрольных файлов. Не смешивайте веса и прогнозы разных запусков.

## 3. Предсказание и сборка

```bash
cd "$PROJECT/predictions"
python "$PROJECT/src/predict.py"
cd "$PROJECT"
python src/answer.py --data data/test.csv --pred predictions --out answer.csv
python tests/check_answer.py --data data/test.csv --pred predictions
```

Перед предсказанием скрипт сверяет у BERT вероятность NONE на первых 200 диалогах val, а у каждого адаптера оценки вариантов на 60 примерах отложенной части train. При расхождении на 0,1 или больше расчёт останавливается. Чтобы повторить только один этап, запустите в каталоге прогнозов python "$PROJECT/src/predict.py" --part bert или укажите рубрику вместо bert.

В predictions/ должно получиться 4 файла вида 0_test.json и 16 файлов вида test_Goods_f0.json. Последние две команды требуют только стандартной библиотеки Python. В answer.csv будут столбцы chat_id,target_price в порядке исходных диалогов.

Проверка заново собирает ответ, проверяет дословное вхождение в реплику покупателя, устойчивость к перестановке строк и реакцию на повреждённые прогнозы. Чтобы сравнить с другим файлом ответа, добавьте --expected и путь к нему.

## 4. Метрики и пороги

Скрипты обучения пишут отложенные прогнозы: 0_dev.json … 3_dev.json у BERT и файлы *_ep2.json у адаптеров. По ним evaluate.py считает F1 рубрик, виды ошибок, подбирает пороги и сравнивает ансамбль с выбором только из вариантов 4B.

```bash
python src/evaluate.py --split dev --pred "$PRICE_WEIGHTS"
```

Для наших моделей команда даёт 0,90777 и пороги 0,50, 0,46, 0,50, 0,42.

Для val сначала постройте прогнозы тем же скриптом, что и для test, затем посчитайте метрики при порогах answer.py. Для наших моделей это 0,91676.

```bash
mkdir -p "$PROJECT/val_predictions" && cd "$PROJECT/val_predictions"
python "$PROJECT/src/predict.py" --split val
cd "$PROJECT"
python src/evaluate.py --split val --pred val_predictions
```
