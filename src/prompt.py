"""Запрос к T-Decision: диалог, вопрос рубрики и варианты с буквенными метками."""

import json
import string

from candidates import NONE, dialogue

MODEL_NAME = "t-tech/T-Decision-1-4B"

# Метки вариантов: A…Z, затем AA…AZ; вариант A всегда «цены нет».
LABELS = list(string.ascii_uppercase) + ["A" + letter for letter in string.ascii_uppercase]

ASK_CLIENT = "Какую максимальную цену клиент сам предложил или назвал приемлемой для себя?"
ASK_BUYER = "Какую максимальную цену покупатель сам предложил или назвал приемлемой для себя?"
QUESTIONS = {
    "Services": ASK_CLIENT + " Клиент может быть заказчиком или сам продавать вещь скупщику:"
    " тогда нужна цена, которую он за неё просит."
    " Чужие расценки, цена исполнителя, скидка и доплата не подходят.",
    "Goods": ASK_BUYER + " Нужна сумма за ту вещь или партию, которую он хочет взять."
    " Переспрошенная цена продавца, размер скидки, доставка, доплата при обмене"
    " и цена в магазине не подходят.",
    "Transport": ASK_BUYER + " Нужна полная сумма за машину, запчасть или аренду."
    " Переспрошенная цена продавца, размер скидки, доплата при обмене, взнос, стоимость ремонта"
    " и цены других машин не подходят.",
    "Realty": ASK_BUYER + " Для аренды нужна сумма за месяц или сутки."
    " Переспрошенная цена продавца, размер скидки, залог, комиссия, первый взнос, платёж по ипотеке"
    " и цены соседних объектов не подходят.",
}


def roles(vertical):
    """Подписи реплик: в «Услугах» клиент и исполнитель, в остальных рубриках покупатель и продавец."""
    if vertical == "Services":
        return "Клиент: ", "Исполнитель: "
    return "Покупатель: ", "Продавец: "


def prompt_text(dialogue_text, choices, vertical):
    """Текст запроса: диалог, вопрос рубрики и пронумерованные варианты, первый из них «цены нет»."""
    customer = "Клиент" if vertical == "Services" else "Покупатель"
    options = [f"{customer} не назвал подходящей цены"] + [
        f"«{' '.join(choice.split())}»" for choice in choices
    ]
    return (
        "Decide using the state below. Return only the label of the best option.\nState:\n"
        + json.dumps(dialogue_text, ensure_ascii=False)
        + "\nQuestion:\n"
        + QUESTIONS[vertical]
        + "\nOptions:\n"
        + "\n".join(f"{label}: {option}" for label, option in zip(LABELS, options))
    )


def chat(tokenizer, content):
    """Запрос в шаблоне чата модели без рассуждения, перед ответом ассистента."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def encode_dialogues(rows, tokenizer):
    """Токены запроса, варианты и номер верного варианта (0 — цены нет, None — эталона нет среди вариантов).

    Диалоги без сумм покупателя пропускаются: их оценивает только BERT.
    """
    items = []
    for row in rows:
        text, choices = dialogue(row["payload"], roles(row["vertical"]))
        if not choices:
            continue
        target = row["target"]
        label = 0 if target == NONE else None
        if target in choices:
            label = choices.index(target) + 1
        prompt = chat(tokenizer, prompt_text(text, choices, row["vertical"]))
        token_ids = tokenizer.encode(prompt, add_special_tokens=False)
        items.append(dict(chat_id=row["chat_id"], token_ids=token_ids, choices=choices, label=label))
    return items


def label_token_ids(tokenizer):
    """Номер токена каждой метки варианта сразу после начала ответа."""
    prefix = chat(tokenizer, "x")
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    token_ids = []
    for label in LABELS:
        encoded = tokenizer.encode(prefix + label, add_special_tokens=False)
        assert encoded[:-1] == prefix_ids, f"метка {label} не один токен"
        token_ids.append(encoded[-1])
    return token_ids
