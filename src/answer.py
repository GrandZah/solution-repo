"""Сборка answer.csv: средняя оценка RuModernBERT и LoRA 4B для каждой суммы, порог своей рубрики.

Запуск: python src/answer.py --data data/test.csv --pred predictions/ --out answer.csv
В predictions/: {0..3}_test.json (RuModernBERT, четыре фолда) и test_{рубрика}_f{0..3}.json (LoRA 4B).
С --split val читаются {0..3}_val.json и val_{рубрика}_f{0..3}.json.
Пропавший файл, диалог или вариант останавливает сборку с ошибкой, а не тихо меняет ответ.
"""

import argparse
import csv
import json
import math
from pathlib import Path

from candidates import NONE, buyer_sums
from dataset import FOLD_COUNT, read_csv

# Подобраны на отложенных частях train.
THRESHOLD = {
    "Goods": 0.50,
    "Transport": 0.46,
    "Realty": 0.50,
    "Services": 0.42,
}
VERTICALS = tuple(THRESHOLD)
FOLDS = range(FOLD_COUNT)
TOLERANCE = 1e-6


def load(path):
    """Файл прогнозов; если его нет — ошибка с именем файла."""
    if not Path(path).exists():
        raise FileNotFoundError(f"нет файла прогнозов {path}")
    return json.loads(Path(path).read_text(encoding="utf8"))


def check_probs(file_name, chat_id, probs):
    """Каждая вероятность конечна и лежит в [0, 1]."""
    for probability in probs:
        if not (math.isfinite(probability) and -TOLERANCE <= probability <= 1 + TOLERANCE):
            raise ValueError(f"{file_name}: у {chat_id} вероятность {probability}")


def mean(parts):
    """Среднее по фолдам; фрагмент, которого нет в одном из фолдов, получает там ноль."""
    result = {}
    for chat_id in parts[0]:
        total = {}
        for part in parts:
            for span, probability in part[chat_id].items():
                total[span] = total.get(span, 0) + probability / len(parts)
        result[chat_id] = total
    return result


def read_bert(rows, folder, split):
    """RuModernBERT: среднее четырёх фолдов; каждый файл обязан покрыть все диалоги входа."""
    chat_ids = {row["chat_id"] for row in rows}
    parts = []
    for fold in FOLDS:
        file_name = f"{fold}_{split}.json"
        part = load(folder / file_name)
        missing = chat_ids - set(part)
        if missing:
            raise ValueError(f"{file_name}: нет {len(missing)} диалогов, например {sorted(missing)[:3]}")
        for chat_id in chat_ids:
            check_probs(file_name, chat_id, part[chat_id].values())
        parts.append({chat_id: part[chat_id] for chat_id in chat_ids})
    return mean(parts)


def read_lora(rows, folder, split):
    """LoRA 4B: в каждом файле ровно диалоги рубрики с суммами покупателя и те же варианты."""
    lora = {}
    chat_ids = {row["chat_id"] for row in rows}
    for vertical in VERTICALS:
        sums = {row["chat_id"]: buyer_sums(row["payload"]) for row in rows if row["vertical"] == vertical}
        expected = {chat_id for chat_id, chat_sums in sums.items() if chat_sums}
        parts = []
        for fold in FOLDS:
            file_name = f"{split}_{vertical}_f{fold}.json"
            part = load(folder / file_name)
            lost = expected - set(part)
            extra = (set(part) & chat_ids) - expected
            if lost or extra:
                raise ValueError(
                    f"{file_name}: пропало {len(lost)} диалогов с суммами, лишних {len(extra)},"
                    f" например {sorted(lost or extra)[:3]}"
                )
            # Диалоги не из входа не нужны: вход может быть частью набора.
            part = {chat_id: part[chat_id] for chat_id in expected}
            for chat_id, prediction in part.items():
                if (
                    prediction["options"] != sums[chat_id]
                    or len(prediction["p"]) != len(prediction["options"]) + 1
                ):
                    raise ValueError(f"{file_name}: у {chat_id} варианты не совпадают с суммами покупателя")
                check_probs(file_name, chat_id, prediction["p"])
            # p[0] — вероятность «цены нет», дальше по варианту.
            parts.append(
                {
                    chat_id: dict(zip(prediction["options"], prediction["p"][1:]))
                    for chat_id, prediction in part.items()
                }
            )
        lora.update(mean(parts))
    return lora


def combine_scores(bert, decision):
    """Среднее двух моделей; фрагмент, который 4B не предлагали, сохраняет оценку BERT."""
    scores = dict(bert)
    for span, probability in decision.items():
        scores[span] = (bert.get(span, 0.0) + probability) / 2
    return scores


def top(scores):
    """Фрагмент с наибольшей оценкой; при равенстве — лексикографически последний."""
    prices = ((text, score) for text, score in scores.items() if text != NONE)
    return max(prices, key=lambda pair: (pair[1], pair[0]), default=(NONE, 0.0))


def answer(row, bert, lora):
    """Лучший фрагмент, если его оценка не ниже порога рубрики, иначе NONE."""
    chat_id = row["chat_id"]
    scores = combine_scores(bert[chat_id], lora.get(chat_id, {}))
    span, probability = top(scores)
    return span if probability >= THRESHOLD[row["vertical"]] else NONE


def main():
    """Собирает answer.csv из файлов прогнозов."""
    cli = argparse.ArgumentParser()
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--pred", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=Path("answer.csv"))
    cli.add_argument("--split", choices=["test", "val"], default="test")
    args = cli.parse_args()
    rows = read_csv(args.data)
    if len({row["chat_id"] for row in rows}) != len(rows):
        raise ValueError("chat_id во входе повторяются")
    bert = read_bert(rows, args.pred, args.split)
    lora = read_lora(rows, args.pred, args.split)
    answers = [(row["chat_id"], answer(row, bert, lora)) for row in rows]
    with open(args.out, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(answers)
    print("строк", len(answers), "с ценой", sum(price != NONE for _, price in answers))


if __name__ == "__main__":
    main()
