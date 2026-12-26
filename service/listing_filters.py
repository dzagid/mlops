"""Извлекаем явные ограничения из запроса перед векторным поиском."""

import re
from decimal import Decimal

ROOMS = {
    "студи": 0,
    "однокомнат": 1,
    "двухкомнат": 2,
    "трехкомнат": 3,
    "четырехкомнат": 4,
    "пятикомнат": 5,
    "однушк": 1,
    "двушк": 2,
    "трешк": 3,
}


def parse_filters(question: str) -> dict[str, int]:
    text = question.lower().replace("ё", "е")
    result = {}
    rooms = {value for word, value in ROOMS.items() if re.search(rf"\b{word}", text)}
    rooms.update(int(n) for n in re.findall(r"\b(\d{1,2})\s*[-–]?\s*(?:комн|к\b)", text))
    if len(rooms) == 1 and not re.search(r"\b(?:от|до|не|минимум|максимум)\s+\S*комн", text):
        result["rooms"] = rooms.pop()

    match = re.search(
        r"\b(?:до|не дороже|не более|не больше|максимум)\s*"
        r"(\d{1,4}(?:[.,]\d{1,6})?)\s*(?:млн|миллион\w*)\b",
        text,
    )
    if match:
        result["max_price"] = int(Decimal(match[1].replace(",", ".")) * 1_000_000)
    else:
        match = re.search(
            r"\b(?:до|не дороже|не более|не больше|максимум)\s*(\d{1,3}(?:\s?\d{3}){2})\b", text
        )
        if match:
            result["max_price"] = int("".join(match[1].split()))
    return result
