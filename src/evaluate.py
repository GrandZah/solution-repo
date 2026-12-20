"""Качество по сохранённым прогнозам: F1 рубрик, виды ошибок, F1 при других порогах и вклад вариантов BERT.

Отложенные части train (прогнозы, которые пишут скрипты обучения):
    python src/evaluate.py --split dev --pred weights
val (файлы как у answer.py с --split val):
    python src/evaluate.py --split val --pred val_predictions
"""

import argparse
import json
from pathlib import Path

import answer
from candidates import NONE, buyer_sums
from dataset import FOLD_COUNT, data_dir, partition, read_csv

THRESHOLD_GRID = [round(0.04 + 0.02 * step, 2) for step in range(47)]  # 0,04 … 0,96


def lora_scores(prediction):
    """Оценки вариантов 4B без «цены нет»."""
    return dict(zip(prediction["options"], prediction["p"][1:]))


def dev_scores(folder):
    """Диалоги train с номером фолда и оценки обеих моделей того фолда, где диалог был отложен."""
    rows, folds = partition(data_dir())
    bert, lora = {}, {}
    for fold, (_, holdout_index) in enumerate(folds):
        bert_part = answer.load(folder / f"{fold}_dev.json")
        for index in holdout_index:
            chat_id = rows[index]["chat_id"]
            rows[index] = dict(rows[index], fold=fold)
            bert[chat_id] = bert_part[chat_id]
        for vertical in answer.VERTICALS:
            name = f"move_f{fold}_ep2.json" if vertical == "Services" else f"lora_{vertical}_f{fold}_ep2.json"
            for chat_id, prediction in answer.load(folder / name).items():
                lora[chat_id] = lora_scores(prediction)
    return rows, bert, lora


def val_scores(folder):
    """Диалоги val и средние оценки четырёх фолдов, как при сборке ответа."""
    rows = read_csv(data_dir() / "val.csv")
    return rows, answer.read_bert(rows, folder, "val"), answer.read_lora(rows, folder, "val")


def best_spans(rows, bert, lora, allowed=None):
    """Лучший фрагмент и его оценка для каждого диалога; allowed ограничивает выбор вариантами 4B."""
    best = {}
    for row in rows:
        chat_id = row["chat_id"]
        scores = answer.combine_scores(bert[chat_id], lora.get(chat_id, {}))
        if allowed is not None:
            options = allowed(row)
            scores = {span: score for span, score in scores.items() if span in options}
        best[chat_id] = answer.top(scores)
    return best


def f1(pairs):
    """F1 точного совпадения: удвоенные верные цены на сумму предсказанных и эталонных цен."""
    hits = sum(target == guess != NONE for target, guess in pairs)
    sizes = sum((target != NONE) + (guess != NONE) for target, guess in pairs)
    return 2 * hits / max(1, sizes)


def guess(best, chat_id, threshold):
    """Лучший фрагмент, если оценка не ниже порога, иначе NONE."""
    span, score = best[chat_id]
    return span if score >= threshold else NONE


def tune_threshold(rows, best):
    """Порог из сетки с наибольшим F1 на этих диалогах одной рубрики; при равенстве — меньший."""

    def score(value):
        return f1([(row["target"], guess(best, row["chat_id"], value)) for row in rows])

    return max(THRESHOLD_GRID, key=score)


def best_thresholds(rows, best):
    """Порог каждой рубрики, подобранный по всем переданным диалогам."""
    return {
        vertical: tune_threshold([row for row in rows if row["vertical"] == vertical], best)
        for vertical in answer.VERTICALS
    }


def fixed_answers(rows, best, threshold):
    """Ответы при пороге threshold[рубрика]."""
    return {row["chat_id"]: guess(best, row["chat_id"], threshold[row["vertical"]]) for row in rows}


def crossfit_answers(rows, best):
    """Ответы на train, когда порог для каждого фолда подобран по трём другим: честная оценка."""
    answers = {}
    for vertical in answer.VERTICALS:
        in_vertical = [row for row in rows if row["vertical"] == vertical]
        for fold in range(FOLD_COUNT):
            threshold = tune_threshold([row for row in in_vertical if row["fold"] != fold], best)
            for row in in_vertical:
                if row["fold"] == fold:
                    answers[row["chat_id"]] = guess(best, row["chat_id"], threshold)
    return answers


def print_f1(title, rows, answers):
    """Строка: макро-F1 и F1 рубрик."""
    scores = {
        vertical: f1(
            [(row["target"], answers[row["chat_id"]]) for row in rows if row["vertical"] == vertical]
        )
        for vertical in answer.VERTICALS
    }
    details = ", ".join(f"{vertical} {score:.4f}" for vertical, score in scores.items())
    print(f"{title}: макро-F1 {sum(scores.values()) / len(scores):.5f} ({details})")


def error_kinds(rows, answers):
    """Сколько ошибок каждого вида."""
    kinds = {"всего": 0, "лишняя цена": 0, "пропуск": 0, "другая строка": 0, "из них те же цифры": 0}
    kinds["эталона нет у покупателя"] = 0
    for row in rows:
        target, predicted = row["target"], answers[row["chat_id"]]
        if predicted == target:
            continue
        kinds["всего"] += 1
        if target == NONE:
            kinds["лишняя цена"] += 1
        elif predicted == NONE:
            kinds["пропуск"] += 1
        else:
            kinds["другая строка"] += 1
            target_digits = [char for char in target if char.isdigit()]
            kinds["из них те же цифры"] += bool(target_digits) and target_digits == [
                char for char in predicted if char.isdigit()
            ]
        buyer = [message["text"] for message in json.loads(row["payload"]) if not message["side"]]
        if target != NONE and not any(target in text for text in buyer):
            kinds["эталона нет у покупателя"] += 1
    return kinds


def main():
    """Печатает качество, ошибки, пороги и вклад фрагментов, которых не было у 4B."""
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--split", choices=["dev", "val"], required=True)
    cli.add_argument("--pred", type=Path, required=True)
    args = cli.parse_args()
    rows, bert, lora = dev_scores(args.pred) if args.split == "dev" else val_scores(args.pred)
    best = best_spans(rows, bert, lora)
    if args.split == "dev":
        decision = crossfit_answers(rows, best)
        print_f1("Порог каждого фолда подобран по трём другим", rows, decision)
        tuned = best_thresholds(rows, best)
        print(
            "Пороги по всему train (они в answer.py):",
            ", ".join(f"{v} {value:.2f}" for v, value in tuned.items()),
        )
    else:
        decision = fixed_answers(rows, best, answer.THRESHOLD)
        print_f1("Пороги answer.py", rows, decision)
    print("Ошибки:", ", ".join(f"{kind} {count}" for kind, count in error_kinds(rows, decision).items()))
    sums = {row["chat_id"]: set(buyer_sums(row["payload"])) for row in rows}
    only_lora = best_spans(rows, bert, lora, allowed=lambda row: sums[row["chat_id"]])
    print_f1("Только варианты 4B, пороги answer.py", rows, fixed_answers(rows, only_lora, answer.THRESHOLD))
    both = fixed_answers(rows, best, answer.THRESHOLD)
    print_f1("Оба способа поиска, пороги answer.py", rows, both)
    outside = [row for row in rows if both[row["chat_id"]] not in sums[row["chat_id"]] | {NONE}]
    correct = sum(both[row["chat_id"]] == row["target"] for row in outside)
    print(f"Ответов не из вариантов 4B: {len(outside)}, из них верных {correct}")


if __name__ == "__main__":
    main()
