"""Где лежат данные и веса, чтение CSV и общее разбиение train на четыре фолда."""

import csv
import os
from collections import Counter
from pathlib import Path

from candidates import NONE

KAGGLE_INPUT = Path("/kaggle/input")
# Первое разбиение ничего не откладывает: оно задаёт порядок строк, от которого зависят фолды.
ORDER_SPLIT_SHARE = 0.16
ORDER_SPLIT_SEED = 726
FOLDS_SEED = 126
FOLD_COUNT = 4


def data_dir():
    """Каталог с train.csv и val.csv: из PRICE_DATA, из data/ или единственный подходящий во входах Kaggle."""
    if "PRICE_DATA" in os.environ:
        return Path(os.environ["PRICE_DATA"])
    if Path("data/train.csv").is_file():
        return Path("data")
    roots = [path.parent for path in KAGGLE_INPUT.rglob("train.csv") if path.with_name("val.csv").is_file()]
    if len(roots) != 1:
        raise ValueError("Укажите каталог с исходными CSV в PRICE_DATA")
    return roots[0]


def weight_path(name):
    """Единственный файл с этим именем среди весов: PRICE_WEIGHTS, входы Kaggle или weights/."""
    default = KAGGLE_INPUT if KAGGLE_INPUT.is_dir() else "weights"
    root = Path(os.environ.get("PRICE_WEIGHTS", default))
    files = list(root.rglob(name))
    if len(files) != 1:
        raise FileNotFoundError(f"В {root} нужен один файл {name}, найдено {len(files)}")
    return files[0]


def read_csv(path):
    """Строки CSV как словари."""
    with open(path, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def unique_train_rows(root):
    """Диалоги train без повторов val и без копий с разными метками."""
    excluded = {row["payload"] for row in read_csv(root / "val.csv")}
    unique = {}
    for row in read_csv(root / "train.csv"):
        payload = row["payload"]
        if payload in excluded:
            continue
        if payload in unique and unique[payload]["target"] != row["target"]:
            excluded.add(payload)
            del unique[payload]
        else:
            unique[payload] = row
    return list(unique.values())


def partition(root):
    """Очищенный train и четыре фолда (индексы обучения и проверки), общие для BERT и 4B.

    Первое разбиение задаёт порядок строк, от него зависят фолды.
    """
    from sklearn.model_selection import StratifiedKFold, train_test_split

    rows = unique_train_rows(root)
    first, second = train_test_split(
        rows,
        test_size=ORDER_SPLIT_SHARE,
        random_state=ORDER_SPLIT_SEED,
        stratify=[(row["vertical"], row["target"] == NONE) for row in rows],
    )
    chat_counts = Counter(row["chat_id"] for row in first + second)
    rows = [row for row in first + second if chat_counts[row["chat_id"]] == 1]
    strata = [row["vertical"] + str(row["target"] == NONE) for row in rows]
    folds = StratifiedKFold(FOLD_COUNT, shuffle=True, random_state=FOLDS_SEED).split(rows, strata)
    return rows, list(folds)
