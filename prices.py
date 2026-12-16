"""Exact-text candidates in Russian Avito dialogues."""
import csv
import json
import re
from pathlib import Path
from typing import NamedTuple

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"


class Chat(NamedTuple):
    id: str
    vertical: str
    messages: list
    target: str | None


def read_chats(split, folder="data"):
    with open(Path(folder) / f"{split}.csv", newline="", encoding="utf-8-sig") as file:
        rows = [Chat(r["chat_id"], r["vertical"], json.loads(r["payload"]), r.get("target"))
                for r in csv.DictReader(file)]
    if split != 'train':
        assert len({c.id for c in rows}) == len(rows)
    return rows


# Mask redaction indices and literal emoji escapes while keeping source offsets.
MASK = re.compile(r"<[A-Z_0-9#-]+>|\\u[0-9a-fA-F]{4}")
SPACE = r"[ \xa0\u202f]"
NUM = rf"\d+(?:(?:{SPACE}+\d{{3}}(?!\d))|(?:[.,'’]\d+))*"
MIL = r"(?:миллион(?:а|ов)?|милион(?:а|ов)?|мильон|млн|милл?|мл|лям(?:а|ов)?|лимон(?:а|ов)?|кк|м)"
THOU = r"(?:тысяч(?:у|и|а|е)?|тыщ[аиу]?|тыс[ч]?|тисич|тиш|тис|ты[рч]|т/р|т|[kк])"
RUB = r"(?:руб(?:лей|ля|ль)?|р|рэ|₽|\$|€|доллар(?:а|ов)?|лур)"
SEP = rf"{SPACE}*\.?{SPACE}*"
UNITS = rf"(?:(?:{MIL}|{THOU}){SEP}{RUB}|(?:{THOU}|{MIL})|{RUB})(?![а-яёa-z])"
SMALL = (r"один|одну|одна|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|"
         r"одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|"
         r"семнадцать|восемнадцать|девятнадцать|полтор[аы]")
BIG = (r"сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|"
       r"двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|"
       r"тр[её]хсот|десятку|пят[её]рку|полтинник|сотк[ау]|полмиллиона|тысяч[ауи]|тыщ[ауи]|лям|лимон|миллион|милион")
WORD = rf"(?:{BIG}|{SMALL})"
BASE = rf"(?:{NUM}|(?<!\w){WORD}(?!\w)(?:{SPACE}+{WORD}(?!\w)){{0,3}})"
TAIL = rf"{SPACE}*{MIL}{SPACE}*{NUM}(?:{SPACE}*{UNITS})?|{SPACE}*{UNITS}"
PRICE = re.compile(
    rf"(?:(?<!\w)(?:тыс[.]?|тысяч|тыщ|миллион|лям){SPACE}+(?:за{SPACE}+)?{NUM}"
    rf"|{BASE}(?:{TAIL}|{SPACE}+сотен\b)?)"
    rf"(?:/мес(?:яц)?|/час)?", re.I)
TR_DOT = re.compile(r"(?:т\.\s*р|млн\.\s*руб)$", re.I)


def spans(text):
    masked = MASK.sub(lambda m: '#' * len(m[0]), text)
    for match in PRICE.finditer(masked):
        start, end = match.span()
        if masked[end:end+1] == '.' and TR_DOT.search(match[0]):
            end += 1
        yield start, end, text[start:end]

