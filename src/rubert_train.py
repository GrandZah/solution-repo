"""RuModernBERT оценивает каждый фрагмент реплики покупателя: обучение на фолдах и вероятности фрагментов."""

import argparse
import bisect
import json
import math
import os
import random
import re
import time

os.environ.update(TOKENIZERS_PARALLELISM="false", USE_TF="0", USE_FLAX="0")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup  # noqa: E402

from candidates import NONE, NUMBER_WORDS, hide_markup  # noqa: E402
from dataset import FOLD_COUNT, data_dir, partition, read_csv  # noqa: E402
from gpu import run_on_gpus  # noqa: E402

MODEL_NAME = "deepvk/RuModernBERT-base"
VERTICAL_NAMES = {"Goods": "Товары", "Transport": "Транспорт", "Realty": "Недвижимость", "Services": "Услуги"}
# Вес рубрики в потере: «Услуги» труднее и важнее для макро-F1.
VERTICAL_WEIGHTS = {"Goods": 1, "Transport": 0.85, "Realty": 1.2, "Services": 1.65}

WINDOW = 254  # токенов текста в окне, плюс CLS и SEP
CONTEXT_BEFORE = 105  # токенов до первого фрагмента окна
MAX_SPAN_TOKENS = 14
MAX_SPAN_CHARS = 42
TOP_SPANS = 6  # сколько фрагментов с наибольшей вероятностью сохранять в прогноз
BATCH = 16
EPOCHS = 2
SEED = 726
FOLD_SEED = 103
DROPOUT = 0.12
ENCODER_LR = 3e-5
HEAD_LR = 4e-4
WEIGHT_DECAY = 0.01
WARMUP_SHARE = 0.08
CLIP_NORM = 1.0
MASKED = -1e4
LOG_EVERY = 150

# Фрагмент начинается с цифры или слова, которое может быть частью суммы.
SUM_START = re.compile(
    r"\d|"
    + NUMBER_WORDS
    + r"|(?:один|одну|семьсот|восемьсот|девятьсот|десят|двадцат|тридцат|тыс|сотн|полтос|лям|полтин|рубл"
    r"|четыреста|девяносто|пару|пятак|двушк|трешк)",
    re.I,
)


def model_text(row):
    """Вопрос, рубрика и диалог одной строкой; для реплик покупателя — их границы и исходный текст."""
    vertical = row["vertical"]
    if vertical == "Services":
        question = "Какой бюджет назвал клиент за услугу или какую сумму хочет получить при продаже в скупку?"
        roles = ("Клиент: ", "Исполнитель: ")
    else:
        question = "Какую максимальную цену предлагает покупатель?"
        roles = ("Покупатель: ", "Продавец: ")
    text = question + " " + VERTICAL_NAMES[vertical] + "\n"
    buyer_ranges = []
    for message in json.loads(row["payload"]):
        text += roles[int(message["side"])]
        visible = hide_markup(message["text"])
        if not message["side"]:
            buyer_ranges.append((len(text), len(text) + len(visible), message["text"]))
        text += visible + "\n"
    return text, buyer_ranges


def spans_in_message(text, offsets, ends, start, end, original):
    """Фрагменты одной реплики покупателя: (первый токен, последний токен, текст в исходном написании)."""
    spans = []
    for first in range(bisect.bisect_right(ends, start), len(offsets)):
        span_start = offsets[first][0]
        if span_start >= end:
            break
        span_start = max(start, span_start)
        while span_start < end and text[span_start].isspace():
            span_start += 1
        if span_start >= end or not SUM_START.match(text, span_start):
            continue
        if span_start > start and text[span_start - 1].isdigit() and text[span_start].isdigit():
            continue
        for last in range(first, min(first + MAX_SPAN_TOKENS, len(offsets))):
            span_end = offsets[last][1]
            if span_end > end or span_end - span_start > MAX_SPAN_CHARS:
                break
            if span_end <= span_start or text[span_end - 1].isspace():
                continue
            if span_end < end and text[span_end - 1].isdigit() and text[span_end].isdigit():
                continue
            span = text[span_start:span_end]
            if span != original[span_start - start : span_end - start]:
                break
            if span[-1].isalnum() or span[-1] in "₽$€.":
                spans.append((first, last, span))
    return spans


def encode(row, tokenizer):
    """Окна токенов с фрагментами покупателя, каждый ровно в одном окне; None, если фрагментов нет."""
    text, buyer_ranges = model_text(row)
    encoded = tokenizer(
        text, return_offsets_mapping=True, add_special_tokens=False, truncation=False, verbose=False
    )
    token_ids = encoded.input_ids
    offsets = encoded.offset_mapping
    ends = [token_end for _, token_end in offsets]
    spans = []
    for start, end, original in buyer_ranges:
        spans += spans_in_message(text, offsets, ends, start, end, original)
    if not spans:
        return None
    windows = []
    while spans:
        window_start = max(0, min(spans[0][0] - CONTEXT_BEFORE, len(token_ids) - WINDOW))
        window_start = max(window_start, spans[0][1] - WINDOW + 1)
        window_end = window_start + WINDOW
        # Сдвиг на 1 из-за CLS в начале окна.
        inside = [
            (first - window_start + 1, last - window_start + 1, span)
            for first, last, span in spans
            if last < window_end
        ]
        window_ids = [tokenizer.cls_token_id] + token_ids[window_start:window_end] + [tokenizer.sep_token_id]
        windows.append((window_ids, inside))
        spans = [span for span in spans if span[1] >= window_end]
    return windows


class SpanScorer(nn.Module):
    """Оценка фрагмента: начало плюс конец минус оценка «цены нет» по токену CLS."""

    def __init__(self, name):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name, attn_implementation="eager")
        self.head = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(self.enc.config.hidden_size, 3))

    def forward(self, token_ids, mask, span_index):
        token_scores = self.head(self.enc(input_ids=token_ids, attention_mask=mask).last_hidden_state).float()
        window, first, last = span_index
        return token_scores[window, first, 0] + token_scores[window, last, 1] - token_scores[window, 0, 2]


def pack(batch, pad_id, device):
    """Пачка диалогов в тензоры: окна, индексы фрагментов, тексты вариантов, верные варианты и веса рубрик."""
    windows = []
    span_index = []
    choices = []
    is_target = []
    weights = []
    for row, row_windows in batch:
        choices.append([NONE])
        for window_ids, spans in row_windows:
            for first, last, span in spans:
                span_index.append((len(windows), first, last))
                choices[-1].append(span)
            windows.append(window_ids)
        is_target.append([choice == row["target"] for choice in choices[-1]])
        weights.append(VERTICAL_WEIGHTS[row["vertical"]])
    width = math.ceil(max(map(len, windows)) / 8) * 8
    token_ids = torch.tensor([ids + [pad_id] * (width - len(ids)) for ids in windows], device=device)
    most_choices = max(map(len, choices))
    gold = torch.tensor([flags + [False] * (most_choices - len(flags)) for flags in is_target], device=device)
    model_inputs = (token_ids, token_ids.ne(pad_id).long(), torch.tensor(span_index, device=device).T)
    return model_inputs, choices, gold, torch.tensor(weights, device=device)


def logits_loss(span_scores, choices, gold, weights):
    """Оценки вариантов по диалогам (NONE равен нулю) и взвешенная потеря."""
    per_dialogue = span_scores.split([len(row_choices) - 1 for row_choices in choices])
    logits = nn.utils.rnn.pad_sequence(
        [torch.cat((scores.new_zeros(1), scores)) for scores in per_dialogue],
        batch_first=True,
        padding_value=MASKED,
    )
    # Вероятности всех вхождений верной строки складываются.
    nll = torch.logsumexp(logits, 1) - torch.logsumexp(logits.masked_fill(~gold, MASKED), 1)
    # Вклад простых диалогов уменьшается.
    focus = (1 - torch.exp(-nll)).clamp_min(0.01).sqrt()
    return logits, (weights * nll * focus).sum() / weights.sum()


def length_batches(items, shuffle=False):
    """Пачки по 16 диалогов близкой длины; при обучении порядок пачек случайный."""
    ordered = sorted(items, key=lambda item: max(len(window_ids) for window_ids, _ in item[1]))
    batches = [ordered[start : start + BATCH] for start in range(0, len(ordered), BATCH)]
    if shuffle:
        random.shuffle(batches)
    return batches


@torch.no_grad()
def evaluate(model, tokenizer, items, rows, device):
    """Вероятность NONE и шести самых вероятных фрагментов; вхождения одной строки складываются."""
    model.eval()
    result = {}
    for batch in length_batches(items):
        model_inputs, choices, gold, weights = pack(batch, tokenizer.pad_token_id, device)
        with torch.autocast("cuda", dtype=torch.float16):
            logits, _ = logits_loss(model(*model_inputs), choices, gold, weights)
        for (row, _), row_choices, probs in zip(batch, choices, logits.softmax(1).cpu().tolist()):
            by_text = {}
            for span, probability in zip(row_choices[1:], probs[1:]):
                by_text[span] = by_text.get(span, 0) + probability
            top = sorted(by_text.items(), key=lambda pair: -pair[1])[:TOP_SPANS]
            result[row["chat_id"]] = {NONE: probs[0], **dict(top)}
    return [result.get(row["chat_id"], {NONE: 1.0}) for row in rows]


def train_fold(fold):
    """Обучает модель фолда и пишет {fold}.pt, {fold}_dev.json (отложенная часть train) и {fold}_val.json."""
    started = time.time()
    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(2)
    device = "cuda"
    root = data_dir()
    rows, folds = partition(root)
    val = read_csv(root / "val.csv")
    train_index, holdout_index = folds[fold]
    train_rows = [rows[index] for index in train_index]
    holdout = [rows[index] for index in holdout_index]
    for row in holdout + val:
        row["target"] = NONE
    torch.manual_seed(FOLD_SEED + fold)
    print(MODEL_NAME, len(train_rows), len(holdout), len(val), flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = SpanScorer(MODEL_NAME).to(device)
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    print("trainable", fold, trainable, flush=True)

    def encode_rows(rows):
        return [(row, windows) for row in rows if (windows := encode(row, tokenizer))]

    # Обучаемся на диалогах, где эталон NONE или есть среди фрагментов.
    train_items = [
        (row, windows)
        for row, windows in encode_rows(train_rows)
        if row["target"] == NONE or any(span == row["target"] for _, spans in windows for _, _, span in spans)
    ]
    holdout_items = encode_rows(holdout)
    print(fold, "eligible", len(train_items), "seconds", time.time() - started, flush=True)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.enc.parameters(), "lr": ENCODER_LR},
            {"params": model.head.parameters(), "lr": HEAD_LR},
        ],
        weight_decay=WEIGHT_DECAY,
    )
    steps = math.ceil(len(train_items) / BATCH) * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(steps * WARMUP_SHARE), steps)
    scaler = torch.amp.GradScaler("cuda")
    for epoch in range(EPOCHS):
        model.train()
        for step, batch in enumerate(length_batches(train_items, True)):
            model_inputs, choices, gold, weights = pack(batch, tokenizer.pad_token_id, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                _, loss = logits_loss(model(*model_inputs), choices, gold, weights)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            # Шаг с переполнением пропущен: расписание не сдвигаем.
            if scaler.get_scale() >= scale_before:
                scheduler.step()
            if step % LOG_EVERY == 0:
                print(fold, epoch, step, float(loss.detach()), round(time.time() - started), flush=True)

    torch.save({name: value.half() for name, value in model.state_dict().items()}, f"{fold}.pt")
    for part, part_rows, items in [("dev", holdout, holdout_items), ("val", val, encode_rows(val))]:
        results = evaluate(model, tokenizer, items, part_rows, device)
        with open(f"{fold}_{part}.json", "w", encoding="utf8") as file:
            json.dump(dict(zip([row["chat_id"] for row in part_rows], results)), file, ensure_ascii=False)
        print("done", fold, part, len(part_rows), round(time.time() - started), flush=True)


def main():
    """Обучает указанные фолды здесь или все четыре в двух процессах на видеокартах."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folds", type=int, nargs="*", choices=range(FOLD_COUNT))
    args = cli.parse_args()
    if args.folds:
        for fold in args.folds:
            train_fold(fold)
        return
    run_on_gpus(__file__, [["0", "2"], ["1", "3"]], "обучение RuModernBERT")


if __name__ == "__main__":
    main()
