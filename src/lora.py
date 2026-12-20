"""LoRA-слои T-Decision и оценка вариантов за один проход без генерации текста."""

import math

import torch
from torch import nn

RANK = 16
SCALE = 2
DROPOUT = 0.05
TARGET_LAYERS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
ADAPTER_SUFFIXES = (".a", ".b")
MASKED = -1e4
PAD_MULTIPLE = 8
PREDICT_TOKEN_BUDGET = 9000
PREDICT_BATCH = 12


class LoraLinear(nn.Module):
    """Замороженный слой плюс обучаемая добавка малого ранга в fp32."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        device = base.weight.device
        self.a = nn.Parameter(
            torch.randn(RANK, base.in_features, device=device) / math.sqrt(base.in_features)
        )
        self.b = nn.Parameter(torch.zeros(base.out_features, RANK, device=device))

    def forward(self, inputs):
        output = self.base(inputs)
        dropped = nn.functional.dropout(inputs.float(), DROPOUT, self.training)
        return output + (dropped @ self.a.T @ self.b.T * SCALE).to(output.dtype)


def add_lora(model):
    """Замораживает модель, оборачивает целевые линейные слои в LoRA и возвращает обучаемые параметры."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if name in TARGET_LAYERS and isinstance(child, nn.Linear):
                setattr(module, name, LoraLinear(child))
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def adapter_names(model):
    """Имена весов LoRA в state_dict модели."""
    return {name for name in model.state_dict() if name.endswith(ADAPTER_SUFFIXES)}


def load_adapter(model, path, device):
    """Загружает веса LoRA, проверив, что в файле ровно слои этой модели."""
    weights = torch.load(path, map_location=device, weights_only=True)
    if set(weights) != adapter_names(model):
        raise ValueError(f"Неверный набор слоёв в {path}")
    model.load_state_dict({name: value.float() for name, value in weights.items()}, strict=False)


def pad_token_id(tokenizer):
    """Токен заполнения, а если его нет — конец текста."""
    return tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id


def detach_head(model, label_ids):
    """Строки выходного слоя для меток вариантов; сам выходной слой и зрение больше не нужны."""
    head = model.lm_head.weight[label_ids].detach().float().clone()
    model.lm_head = None
    if getattr(model.model, "visual", None) is not None:
        model.model.visual = None
    return head


def label_logits(model, head, batch, pad_id, device):
    """Оценки меток по последнему токену запроса; метки сверх числа вариантов закрыты."""
    width = math.ceil(max(len(item["token_ids"]) for item in batch) / PAD_MULTIPLE) * PAD_MULTIPLE
    token_ids = [[pad_id] * (width - len(item["token_ids"])) + item["token_ids"] for item in batch]
    mask = [[0] * (width - len(item["token_ids"])) + [1] * len(item["token_ids"]) for item in batch]
    hidden = model.model(
        input_ids=torch.tensor(token_ids, device=device),
        attention_mask=torch.tensor(mask, device=device),
        use_cache=False,
    ).last_hidden_state[:, -1]
    scores = hidden.float() @ head.T
    choice_counts = torch.tensor([len(item["choices"]) for item in batch], device=device)
    beyond_choices = torch.arange(len(head), device=device)[None] > choice_counts[:, None]
    return scores.masked_fill(beyond_choices, MASKED)


def length_batches(items, token_budget, max_size):
    """Пачки от длинных запросов к коротким: в пачке не больше token_budget токенов и max_size запросов."""
    items = sorted(items, key=lambda item: -len(item["token_ids"]))
    batches = []
    start = 0
    while start < len(items):
        size = max(1, min(max_size, token_budget // len(items[start]["token_ids"])))
        batches.append(items[start : start + size])
        start += size
    return batches


def probabilities(model, head, items, pad_id, device):
    """Вероятности «цены нет» и каждого варианта для каждого диалога."""
    result = {}
    for batch in length_batches(items, PREDICT_TOKEN_BUDGET, PREDICT_BATCH):
        with torch.inference_mode():
            batch_probs = label_logits(model, head, batch, pad_id, device).softmax(1).tolist()
        for item, row_probs in zip(batch, batch_probs):
            values = row_probs[: len(item["choices"]) + 1]
            if not all(map(math.isfinite, values)):
                raise ValueError(f"Некорректные оценки для {item['chat_id']}")
            result[item["chat_id"]] = dict(options=item["choices"], p=[round(value, 5) for value in values])
    return result
