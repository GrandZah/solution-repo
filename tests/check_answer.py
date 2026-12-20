"""Проверки сборки ответа: воспроизведение, вид ответа, порядок строк, метки, испорченные прогнозы.

Пример: python tests/check_answer.py --data data/val.csv --pred predictions --split val
Без --expected проверяется всё, кроме совпадения с сохранённым ответом.
"""

import argparse
import json
import random
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import answer  # noqa: E402
from candidates import buyer_sums  # noqa: E402
from dataset import read_csv  # noqa: E402

failed = []


def check(name, ok, detail=""):
    """Печатает итог проверки и запоминает провал."""
    print("ок    " if ok else "ОШИБКА", name, detail)
    if not ok:
        failed.append(name)


def fails_with(kind, rows, folder, split):
    """Сборка по испорченным прогнозам падает с ошибкой нужного вида."""
    try:
        build(rows, folder, split)
    except kind:
        return True
    return False


def build(rows, folder, split):
    """Ответы сборки по диалогам."""
    bert = answer.read_bert(rows, folder, split)
    lora = answer.read_lora(rows, folder, split)
    return {row["chat_id"]: answer.answer(row, bert, lora) for row in rows}


def buyer_texts(row):
    """Реплики покупателя."""
    return [message["text"] for message in json.loads(row["payload"]) if not message["side"]]


def check_answers(rows, got, expected_path):
    """Ответ на каждый диалог, дословно из реплики покупателя, и при --expected — совпадение с сохранённым."""
    check(
        "ответ на каждый диалог",
        list(got) == [row["chat_id"] for row in rows] and len(got) == len(rows),
        f"{len(got)} из {len(rows)}",
    )
    outside = [
        row["chat_id"]
        for row in rows
        if got[row["chat_id"]] != answer.NONE
        and not any(got[row["chat_id"]] in text for text in buyer_texts(row))
    ]
    check("ответ дословно в реплике покупателя или NONE", not outside, f"нарушений {len(outside)}")
    check("нет пустых ответов", all(got.values()))
    if expected_path:
        saved = {row["chat_id"]: list(row.values())[1] for row in read_csv(expected_path)}
        differ = [chat_id for chat_id in got if saved.get(chat_id) != got[chat_id]]
        check(
            "воспроизводит сохранённый ответ",
            not differ and len(saved) == len(got),
            f"расхождений {len(differ)} из {len(saved)}",
        )


def check_independence(rows, got, folder, split):
    """Ответ не зависит от порядка строк и от колонки target."""
    shuffled = rows[:]
    random.Random(0).shuffle(shuffled)
    check("не зависит от порядка строк", build(shuffled, folder, split) == got)
    without_target = [{key: value for key, value in row.items() if key != "target"} for row in rows]
    fake_target = [dict(row, target="999") for row in rows]
    check(
        "метки не влияют на ответ",
        build(without_target, folder, split) == got == build(fake_target, folder, split),
    )


def prediction_files(folder, split):
    """Все файлы прогнозов, которые читает сборка."""
    bert = [folder / f"{fold}_{split}.json" for fold in answer.FOLDS]
    lora = [
        folder / f"{split}_{vertical}_f{fold}.json" for vertical in answer.VERTICALS for fold in answer.FOLDS
    ]
    return bert + lora


def edit_json(path, change):
    """Меняет JSON-файл на месте функцией change."""
    data = json.loads(path.read_text(encoding="utf8"))
    change(data)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")


def drop_first(predictions):
    """Убирает первый по имени диалог."""
    predictions.pop(sorted(predictions)[0])


def spoil_options(predictions):
    """Ломает список вариантов первого диалога: переставляет или добавляет лишний."""
    options = predictions[sorted(predictions)[0]]["options"]
    if len(options) > 1:
        options.reverse()
    else:
        options.append("1")


def put_nan(predictions):
    """Ставит NaN вместо вероятности первого диалога."""
    predictions[sorted(predictions)[0]]["p"][0] = float("nan")


def check_broken_predictions(rows, folder, split):
    """Пропавший файл, диалог, вариант или NaN в прогнозах останавливают сборку."""
    vertical = next(
        vertical
        for vertical in answer.VERTICALS
        if any(buyer_sums(row["payload"]) for row in rows if row["vertical"] == vertical)
    )
    lora_file = f"{split}_{vertical}_f2.json"
    bert_file = f"0_{split}.json"
    cases = [
        ("нет файла RuModernBERT", FileNotFoundError, lambda copy: (copy / f"1_{split}.json").unlink()),
        ("нет файла 4B", FileNotFoundError, lambda copy: (copy / lora_file).unlink()),
        ("пропал диалог у 4B", ValueError, lambda copy: edit_json(copy / lora_file, drop_first)),
        ("пропал диалог у RuModernBERT", ValueError, lambda copy: edit_json(copy / bert_file, drop_first)),
        ("варианты 4B не те", ValueError, lambda copy: edit_json(copy / lora_file, spoil_options)),
        ("вероятность NaN", ValueError, lambda copy: edit_json(copy / lora_file, put_nan)),
    ]
    for name, kind, spoil in cases:
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp)
            for path in prediction_files(folder, split):
                shutil.copyfile(path, copy / path.name)
            spoil(copy)
            check(f"{name}: ошибка", fails_with(kind, rows, copy, split))


def main():
    """Запускает все проверки; при провале код выхода 1."""
    cli = argparse.ArgumentParser()
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--pred", type=Path, required=True)
    cli.add_argument("--split", default="test")
    cli.add_argument("--expected", type=Path)
    args = cli.parse_args()
    rows = read_csv(args.data)
    got = build(rows, args.pred, args.split)
    check_answers(rows, got, args.expected)
    check_independence(rows, got, args.pred, args.split)
    check_broken_predictions(rows, args.pred, args.split)
    print("ИТОГ:", "все проверки пройдены" if not failed else f"провалено {len(failed)}: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
