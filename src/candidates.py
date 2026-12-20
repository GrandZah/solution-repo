"""Поиск сумм в сообщениях покупателя без изменения исходного написания."""

import json
import re

NONE = "NONE"  # ответ «цены нет»
MAX_CHOICES = 50

# Скрытые теги и экранированные эмодзи заменяются пробелами той же длины, чтобы не сдвигать позиции символов.
HIDDEN = re.compile(r"<[^>]+>|\\u[0-9a-fA-F]{4}")
SPACE = r"[^\S\r\n]*"
CURRENCY = r"(?:₽|\$|€|руб(?:лей|ля|ль)?\b|р\b)"
SCALE = (
    r"(?:т\. ?р\.|т[. /]?р\b|тыс(?:яч[иауы]?)?\b|тыщ[аиу]?\b|т\b|кк?\b|k\b"
    r"|м(?:лн|ил(?:л(?:ион(?:а|ов)?)?)?|л)?\b|лям(?:а|ов)?\b|тонн[ы]?\b)"
)
NUMBER_WORDS = (
    r"\b(?:миллион|лям|сотку|тысячу|тыщу|полтинник|полтора|пятьсот|двести|триста|пят[ёе]рку|десятку|сто"
    r"|пять|три|четыре|два|две|шесть|семь|восемь|девять|сорок|пятьдесят|шестьсот|семьсот)\b"
)
DIGITS = r"\d+(?:[.,]\d+|[ \xa0]+\d{3}(?!\d))*"
PRICE = re.compile(
    rf"(?:{DIGITS}|{NUMBER_WORDS})(?:{SPACE}{SCALE})?(?:{SPACE}{CURRENCY})?(?:/(?:мес|м2|час|сутки)\b)?", re.I
)


def hide_markup(text):
    """Текст сообщения, где теги и коды эмодзи закрыты пробелами."""
    return HIDDEN.sub(lambda match: " " * len(match[0]), text)


def dialogue(payload, roles):
    """Диалог одной строкой на реплику и до 50 разных сумм покупателя в порядке появления."""
    lines = []
    choices = []
    for message in json.loads(payload):
        text = hide_markup(message["text"])
        lines.append(roles[int(message["side"])] + " ".join(text.split()))
        if not message["side"]:
            for match in PRICE.finditer(text):
                # Сумма через скрытый тег (12<тег>345) в исходном тексте не встречается: пропускаем.
                if message["text"][match.start() : match.end()] != match[0]:
                    continue
                if match[0] not in choices:
                    choices.append(match[0])
    return "\n".join(lines), choices[:MAX_CHOICES]


def buyer_sums(payload):
    """Суммы, которые назвал покупатель, в его написании."""
    return dialogue(payload, ("", ""))[1]
