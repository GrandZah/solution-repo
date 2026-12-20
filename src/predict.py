"""Прогнозы обученных моделей на test или val: сверка с контрольными прогнозами, затем файлы для answer.py."""

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from dataset import FOLD_COUNT, data_dir, partition, read_csv, weight_path
from gpu import MODEL_ENV, run_on_gpus
from lora import add_lora, detach_head, load_adapter, pad_token_id, probabilities
from prompt import MODEL_NAME, NONE, encode_dialogues, label_token_ids

MAX_GAP = 0.1  # допустимое расхождение с контрольными прогнозами: больше — значит, не те веса или файлы
BERT_CHECK_ROWS = 200
LORA_CHECK_ROWS = 60


def check_gap(gap, name):
    """Останавливает расчёт, если вероятности разошлись с контрольными."""
    if not gap < MAX_GAP:
        raise ValueError(
            f"{name}: расхождение вероятностей {gap:.4f}, проверьте веса и файлы контрольных прогнозов"
        )


def predict_bert(split):
    """Четыре RuModernBERT: сверка на первых 200 диалогах val, затем {fold}_{split}.json."""
    import rubert_train as bert

    root = data_dir()
    tokenizer = AutoTokenizer.from_pretrained(bert.MODEL_NAME)
    model = bert.SpanScorer(bert.MODEL_NAME).cuda()

    def encode_file(file_name, limit=None):
        rows = [dict(row, target=NONE) for row in read_csv(root / file_name)[:limit]]
        items = [(row, windows) for row in rows if (windows := bert.encode(row, tokenizer))]
        return rows, items

    def scores_by_chat(rows, items):
        scores = bert.evaluate(model, tokenizer, items, rows, "cuda")
        return {row["chat_id"]: row_scores for row, row_scores in zip(rows, scores)}

    check = encode_file("val.csv", BERT_CHECK_ROWS)
    target = encode_file(f"{split}.csv")
    for fold in range(FOLD_COUNT):
        weights = torch.load(weight_path(f"{fold}.pt"), map_location="cuda", weights_only=True)
        model.load_state_dict({name: value.float() for name, value in weights.items()})
        saved = json.loads(weight_path(f"{fold}_val.json").read_text(encoding="utf8"))
        fresh = scores_by_chat(*check)
        gap = max(abs(saved[chat_id][NONE] - fresh[chat_id][NONE]) for chat_id in fresh)
        check_gap(gap, f"RuModernBERT {fold}")
        Path(f"{fold}_{split}.json").write_text(
            json.dumps(scores_by_chat(*target), ensure_ascii=False), encoding="utf8"
        )


def adapter_prefix(vertical, fold):
    """Имя адаптера: в «Услугах» перенесённый из «Транспорта», в остальных рубриках свой."""
    return f"move_f{fold}" if vertical == "Services" else f"lora_{vertical}_f{fold}"


def predict_lora(vertical, split):
    """Адаптеры рубрики: сверка на 60 диалогах train, затем файлы {split}_{рубрика}_f{fold}.json."""
    from transformers import AutoModelForImageTextToText

    root = data_dir()
    folds = range(FOLD_COUNT)
    adapters = {fold: weight_path(adapter_prefix(vertical, fold) + ".pt") for fold in folds}
    references = {fold: weight_path(adapter_prefix(vertical, fold) + "_ep2.json") for fold in folds}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    pad_id = pad_token_id(tokenizer)
    model = AutoModelForImageTextToText.from_pretrained(MODEL_NAME, dtype=torch.float16).to("cuda")
    # В конфиге T-Decision внимание без причинной маски; проверяем, что загрузилась именно такая модель.
    assert model.config.text_config.is_causal is False
    head = detach_head(model, label_token_ids(tokenizer))
    add_lora(model)
    model.eval()
    rows, _ = partition(root)
    train_by_chat = {row["chat_id"]: row for row in rows}
    rows_to_predict = [
        dict(row, target=NONE) for row in read_csv(root / f"{split}.csv") if row["vertical"] == vertical
    ]
    items_to_predict = encode_dialogues(rows_to_predict, tokenizer)

    def predict(items):
        return probabilities(model, head, items, pad_id, "cuda")

    for fold in folds:
        started = time.time()
        load_adapter(model, adapters[fold], "cuda")
        saved = json.loads(references[fold].read_text(encoding="utf8"))
        check_ids = sorted(saved)[:LORA_CHECK_ROWS]
        fresh = predict(
            encode_dialogues([dict(train_by_chat[chat_id], target=NONE) for chat_id in check_ids], tokenizer)
        )
        if not check_ids or any(
            chat_id not in fresh or fresh[chat_id]["options"] != saved[chat_id]["options"]
            for chat_id in check_ids
        ):
            raise ValueError(f"{vertical} {fold}: не совпали контрольные варианты")
        gap = max(
            abs(saved_p - fresh_p)
            for chat_id in check_ids
            for saved_p, fresh_p in zip(saved[chat_id]["p"], fresh[chat_id]["p"], strict=True)
        )
        print("CHECK", vertical, fold, "max gap", round(gap, 4), flush=True)
        check_gap(gap, f"{vertical} {fold}")
        result = predict(items_to_predict)
        Path(f"{split}_{vertical}_f{fold}.json").write_text(
            json.dumps(result, ensure_ascii=False), encoding="utf8"
        )
        print(
            "DONE",
            vertical,
            fold,
            split,
            len(rows_to_predict),
            "with sums",
            len(result),
            round(time.time() - started),
            "s",
            flush=True,
        )


def main():
    """Считает прогнозы: указанные части здесь или все части в отдельных процессах на видеокартах."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--part", choices=["bert", "Goods", "Transport", "Realty", "Services"], nargs="+")
    cli.add_argument("--split", choices=["test", "val"], default="test")
    args = cli.parse_args()
    if args.part:
        for part in args.part:
            if part == "bert":
                predict_bert(args.split)
            else:
                predict_lora(part, args.split)
            torch.cuda.empty_cache()
        return
    split = ["--split", args.split]
    run_on_gpus(__file__, [["--part", "bert", *split]], "прогноз RuModernBERT")
    jobs = [["--part", "Goods", "Transport", *split], ["--part", "Realty", "Services", *split]]
    run_on_gpus(__file__, jobs, "прогноз LoRA", MODEL_ENV)


if __name__ == "__main__":
    main()
