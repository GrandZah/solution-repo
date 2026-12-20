"""Проверка искусственных диалогов: эталон есть в репликах покупателя и среди найденных сумм."""

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from candidates import NONE, buyer_sums  # noqa: E402
from dataset import read_csv  # noqa: E402


def problems(row):
    """Почему эталон диалога недостижим; пустой список — всё в порядке."""
    if row["target"] == NONE:
        return []
    found = []
    buyer_texts = [message["text"] for message in json.loads(row["payload"]) if not message["side"]]
    if not any(row["target"] in text for text in buyer_texts):
        found.append((row["chat_id"], "нет в репликах", row["target"]))
    sums = buyer_sums(row["payload"])
    if row["target"] not in sums:
        found.append((row["chat_id"], "нет среди вариантов", row["target"], sums))
    return found


def main():
    """Печатает достижимость эталонов по сценариям; при проблемах код выхода 1."""
    rows = read_csv(HERE / "tests.csv")
    found = []
    total = Counter()
    reachable = Counter()
    for row in rows:
        row_problems = problems(row)
        found += row_problems
        total[row["category"]] += 1
        reachable[row["category"]] += not any(problem[1] == "нет среди вариантов" for problem in row_problems)
    for category in total:
        print(f"{category:32s} тестов {total[category]:3d} эталон достижим {reachable[category]}")
    print("всего", len(rows), "проблем", len(found))
    for problem in found[:15]:
        print(*problem)
    if found:
        sys.exit(1)


if __name__ == "__main__":
    main()
