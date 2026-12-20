"""Доля верных ответов простых правил и, если есть прогнозы, моделей на искусственных диалогах."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import answer  # noqa: E402
from candidates import NONE, buyer_sums  # noqa: E402
from dataset import read_csv  # noqa: E402

PREDICTIONS = HERE / "predictions"


def rule_answers(rows):
    """Два правила без модели: первая и последняя сумма в репликах покупателя."""
    first, last = {}, {}
    for row in rows:
        sums = buyer_sums(row["payload"])
        first[row["chat_id"]] = sums[0] if sums else NONE
        last[row["chat_id"]] = sums[-1] if sums else NONE
    return {"первая сумма покупателя": first, "последняя сумма покупателя": last}


def model_answers(rows, folder):
    """RuModernBERT, 4B и их среднее с порогами рубрик, как в src/answer.py."""
    bert = answer.read_bert(rows, folder, "test")
    lora = answer.read_lora(rows, folder, "test")
    result = {"RuModernBERT": {}, "4B": {}, "сумма (решение)": {}}
    for row in rows:
        chat_id = row["chat_id"]
        threshold = answer.THRESHOLD[row["vertical"]]
        scores_by_model = {
            "RuModernBERT": bert[chat_id],
            "4B": lora.get(chat_id, {}),
            "сумма (решение)": answer.combine_scores(bert[chat_id], lora.get(chat_id, {})),
        }
        for name, scores in scores_by_model.items():
            span, probability = answer.top(scores) if scores else (NONE, 0)
            result[name][chat_id] = span if probability >= threshold else NONE
    return result


def print_table(rows, answers_by_method):
    """Таблица Markdown: доля верных ответов каждого метода по сценариям и всего."""
    categories = list(dict.fromkeys(row["category"] for row in rows))
    methods = list(answers_by_method)
    print("| Способность | Тестов | " + " | ".join(methods) + " |")
    print("|---|---:|" + "---:|" * len(methods))
    for category in categories + ["всего"]:
        selected = [row for row in rows if category in ("всего", row["category"])]
        shares = [
            sum(answers_by_method[method][row["chat_id"]] == row["target"] for row in selected)
            / len(selected)
            for method in methods
        ]
        print(f"| {category} | {len(selected)} | " + " | ".join(f"{share:.0%}" for share in shares) + " |")


def main():
    """Печатает таблицу точности по сценариям."""
    rows = read_csv(HERE / "tests.csv")
    answers_by_method = rule_answers(rows)
    if (PREDICTIONS / "0_test.json").exists():
        answers_by_method.update(model_answers(rows, PREDICTIONS))
    print_table(rows, answers_by_method)


if __name__ == "__main__":
    main()
