"""Обучение LoRA T-Decision по рубрике; фолды идут параллельно, по одному на видеокарту."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from torch import nn

from dataset import data_dir, partition
from gpu import MODEL_ENV, run_on_gpus
from lora import (
    ADAPTER_SUFFIXES,
    add_lora,
    detach_head,
    label_logits,
    length_batches,
    load_adapter,
    pad_token_id,
    probabilities,
)
from prompt import MODEL_NAME, NONE, encode_dialogues, label_token_ids

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01
EPOCHS = 2
ACCUMULATE = 8  # диалогов на шаг оптимизатора
MAX_BATCH = 8
SHUFFLE_BLOCK = ACCUMULATE * 16  # перемешанные диалоги режутся на пачки блоками такого размера
WARMUP_SHARE = 0.06
MIN_LR = 1e-7
CLIP_NORM = 1.0
INIT_SCALE = 1024.0
TOKEN_BUDGETS = (6000, 4000, 2500, 1500)  # пробуются по очереди, берётся первый, что помещается в память
TRANSFER_TOKEN_BUDGET = 6000
MEMORY_LIMIT_GB = 13.2
TRANSFER_SEED_SHIFT = 50


def peak_memory_gb(device):
    """Пик занятой памяти GPU с последнего сброса, в гигабайтах."""
    return torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0


class Trainer:
    """Модель с LoRA, выходные строки меток и шаг обучения с накоплением градиента."""

    def __init__(self, model, tokenizer, label_ids, tag, device):
        self.model = model
        self.tokenizer = tokenizer
        self.tag = tag
        self.device = device
        self.pad_id = pad_token_id(tokenizer)
        self.head = detach_head(model, label_ids)

    def backward(self, batch, scale):
        """Прямой и обратный проход по пачке; возвращает сумму потерь пачки, умноженную на scale."""
        targets = torch.tensor([item["label"] for item in batch], device=self.device)
        scores = label_logits(self.model, self.head, batch, self.pad_id, self.device)
        loss = nn.functional.cross_entropy(scores, targets, reduction="sum") * scale
        self.scaler.scale(loss).backward()
        return float(loss.detach())

    def save_probabilities(self, items, name):
        """Вероятности на отложенной части фолда в файл {tag}_{name}.json."""
        self.model.eval()
        result = probabilities(self.model, self.head, items, self.pad_id, self.device)
        Path(f"{self.tag}_{name}.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
        print("EVAL", self.tag, name, flush=True)

    def find_token_budget(self, train_items):
        """Наибольший бюджет токенов на пачку, при котором длинные и широкие пачки помещаются в память."""
        budget = None
        peak = 0.0
        longest = max(train_items, key=lambda item: len(item["token_ids"]))
        for candidate in TOKEN_BUDGETS:
            try:
                self.model.train()
                if self.device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                size = max(1, min(MAX_BATCH, candidate // len(longest["token_ids"])))
                self.backward([longest] * size, 1 / ACCUMULATE)
                typical_length = candidate // MAX_BATCH
                typical = min(train_items, key=lambda item: abs(len(item["token_ids"]) - typical_length))
                self.backward([typical] * MAX_BATCH, 1 / ACCUMULATE)
                self.optimizer.zero_grad(set_to_none=True)
                peak = peak_memory_gb(self.device)
                if peak < MEMORY_LIMIT_GB:
                    budget = candidate
                    break
            except torch.cuda.OutOfMemoryError:
                print(self.tag, "мало памяти для", candidate, "токенов", flush=True)
            self.optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        print(
            self.tag,
            "budget",
            budget,
            "peak GB",
            round(peak, 1),
            "longest",
            len(longest["token_ids"]),
            flush=True,
        )
        if budget is None:
            raise RuntimeError(f"{self.tag}: не удалось подобрать размер пакета для GPU")
        return budget

    def epoch_batches(self, train_items, budget):
        """Пачки на эпоху: случайные блоки диалогов режутся по длине, затем пачки перемешиваются."""
        shuffled = train_items[:]
        random.shuffle(shuffled)
        batches = []
        for start in range(0, len(shuffled), SHUFFLE_BLOCK):
            batches += length_batches(shuffled[start : start + SHUFFLE_BLOCK], budget, MAX_BATCH)
        random.shuffle(batches)
        return batches

    def set_learning_rate(self, progress):
        """Линейный разогрев на первых 6% токенов, затем косинусное затухание."""
        warmup = min(1, progress / WARMUP_SHARE)
        decay = 0.5 + 0.5 * math.cos(math.pi * progress)
        for group in self.optimizer.param_groups:
            group["lr"] = LEARNING_RATE * warmup * decay + MIN_LR

    def fit(self, train_rows, holdout_rows, start_from=None):
        """Обучает LoRA, после каждой эпохи пишет прогнозы на отложенной части, в конце сохраняет адаптер."""
        started = time.time()
        train_items = [
            item for item in encode_dialogues(train_rows, self.tokenizer) if item["label"] is not None
        ]
        holdout_items = encode_dialogues([dict(row, target=NONE) for row in holdout_rows], self.tokenizer)
        parameters = add_lora(self.model)
        if start_from is not None:
            load_adapter(self.model, start_from, self.device)
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.config.use_cache = False
        print(
            self.tag,
            "train",
            len(train_items),
            "prices",
            sum(item["label"] > 0 for item in train_items),
            "dev",
            len(holdout_items),
            "trainable",
            sum(parameter.numel() for parameter in parameters),
            flush=True,
        )
        self.optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        self.scaler = torch.amp.GradScaler(self.device, enabled=self.device == "cuda", init_scale=INIT_SCALE)

        # При переносе в «Услуги» бюджет токенов фиксирован, без подбора.
        budget = TRANSFER_TOKEN_BUDGET if start_from is not None else self.find_token_budget(train_items)
        self.save_probabilities(holdout_items, "ep0" if start_from else "zero")

        total_tokens = sum(len(item["token_ids"]) for item in train_items) * EPOCHS
        seen_tokens = 0
        steps = 0
        skipped = 0
        loss_sum = 0.0
        loss_count = 0
        loop_started = time.time()
        for epoch in range(EPOCHS):
            self.model.train()
            pending = []
            batches = self.epoch_batches(train_items, budget)
            for index, batch in enumerate(batches):
                pending.append(batch)
                # Неполная последняя группа эпохи идёт в шаг только при переносе в «Услуги».
                flush_tail = start_from is not None and index == len(batches) - 1
                pending_count = sum(map(len, pending))
                if pending_count < ACCUMULATE and not flush_tail:
                    continue
                for part in pending:
                    loss_sum += self.backward(part, 1 / pending_count) * pending_count
                    loss_count += len(part)
                    seen_tokens += sum(len(item["token_ids"]) for item in part)
                pending = []
                self.set_learning_rate(min(1, seen_tokens / total_tokens))
                self.scaler.unscale_(self.optimizer)
                norm = float(nn.utils.clip_grad_norm_(parameters, CLIP_NORM))
                scale_before = self.scaler.get_scale()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                skipped += self.scaler.get_scale() < scale_before
                self.optimizer.zero_grad(set_to_none=True)
                steps += 1
                if steps in (5, 15) or steps % 25 == 0:
                    seconds_left = (total_tokens - seen_tokens) / seen_tokens * (time.time() - loop_started)
                    print(
                        self.tag,
                        "epoch",
                        epoch,
                        "step",
                        steps,
                        "loss",
                        round(loss_sum / loss_count, 4),
                        "norm",
                        round(norm, 2),
                        "skipped",
                        skipped,
                        "min left",
                        round(seconds_left / 60),
                        flush=True,
                    )
                    loss_sum = 0.0
                    loss_count = 0
            self.save_probabilities(holdout_items, f"ep{epoch + 1}")
        adapter = {
            name: value.half().cpu()
            for name, value in self.model.state_dict().items()
            if name.endswith(ADAPTER_SUFFIXES)
        }
        torch.save(adapter, f"{self.tag}.pt")
        print(
            "DONE",
            self.tag,
            "epochs",
            EPOCHS,
            "steps",
            steps,
            "skipped",
            skipped,
            "peak GB",
            round(peak_memory_gb(self.device), 1),
            "min",
            round((time.time() - started) / 60),
            flush=True,
        )


def train(model, tokenizer, label_ids, train_rows, holdout_rows, tag, device, start_from=None):
    """Обучает LoRA на train_rows и пишет файлы {tag}_*.json и {tag}.pt."""
    trainer = Trainer(model, tokenizer, label_ids, tag, device)
    trainer.fit(train_rows, holdout_rows, start_from)


def train_fold(vertical, fold, root, start_from=None):
    """Обучает адаптер рубрики на фолде; start_from — адаптер, с которого начать (перенос из «Транспорта»)."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    seed = fold + TRANSFER_SEED_SHIFT if start_from else fold
    random.seed(seed)
    torch.manual_seed(seed)
    rows, folds = partition(root)
    in_vertical = [index for index, row in enumerate(rows) if row["vertical"] == vertical]
    train_index, holdout_index = map(set, folds[fold])
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    label_ids = label_token_ids(tokenizer)
    # Профиль от авторов модели перечисляет токены меток A, B, C…; наши метки должны с ним совпасть.
    with open(hf_hub_download(MODEL_NAME, "new256-profile.json")) as file:
        assert label_ids == json.load(file)["token_ids"][: len(label_ids)], (
            "метки не совпали с профилем модели"
        )
    model = AutoModelForImageTextToText.from_pretrained(MODEL_NAME, dtype=torch.float16).to("cuda")
    # В конфиге T-Decision внимание без причинной маски; проверяем, что загрузилась именно такая модель.
    assert model.config.text_config.is_causal is False
    train(
        model,
        tokenizer,
        label_ids,
        [rows[index] for index in in_vertical if index in train_index],
        [rows[index] for index in in_vertical if index in holdout_index],
        f"move_f{fold}" if start_from else f"lora_{vertical}_f{fold}",
        "cuda",
        start_from,
    )


def main():
    """Обучает один фолд здесь или несколько фолдов в отдельных процессах на видеокартах."""
    cli = argparse.ArgumentParser(description=__doc__)
    # Services здесь обучается без переноса; итоговый вариант с переносом — train_services.py.
    cli.add_argument("vertical", choices=["Goods", "Transport", "Realty", "Services"])
    cli.add_argument("folds", type=int, nargs="+", choices=range(4))
    args = cli.parse_args()
    if len(set(args.folds)) != len(args.folds):
        cli.error("Фолды не должны повторяться")
    if len(args.folds) == 1:
        train_fold(args.vertical, args.folds[0], data_dir())
        return
    jobs = [[args.vertical, str(fold)] for fold in args.folds]
    run_on_gpus(__file__, jobs, f"обучение {args.vertical}", MODEL_ENV)


if __name__ == "__main__":
    main()
