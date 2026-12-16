"""Adjust the rank for high-precision linguistic patterns, then take one span."""
import re
from collections import defaultdict

from features import normalize, amount, ratio, PHYSICAL, CURRENCY, BETWEEN, BUDGET, AFTER
from prices import spans, NONE

# Decision thresholds are selected on validation by exact price F1.
THRESHOLDS = dict(Goods=.40, Transport=.30, Realty=.46, Services=.26)
EXTRA = re.compile(r"\b(?:к[ао]сар[ья]|полтос|червонец|пятихатк[ау]|штукарь)\b", re.I)
EXPLICIT = re.compile(
    r"(?:бюджет(?: у (?:меня|нас))?|в пределах|на руках|у (?:меня|нас) (?:есть|только)|"
    r"располагаю|есть наличными|наличные|в наличии|предложить|предлагаю|могу дать|"
    r"отдади\w* за|заберу за|куплю за|готов[аы]? (?:отдать|заплатить|платить|дать)|"
    r"готов[аы]? (?:купить|забрать) за|цену вижу|рас+читыва\w*|договорились)"
    r"(?: на| до| от| в| около| примерно| больше| чуть| максимум| сумму| за| всего| только)*[.: ~,+/-]*$")
REJECT = re.compile(
    r"^(?:это )?(?:не (?:готов|возьму|забер|куплю|потян|могу|подход)|"
    r"(?:очень |слишком |мне |для меня )?дорого|агентск|первый взнос|скидк|доплат)")
SECONDARY = re.compile(
    r"(?:доплат\w*|добав\w*|скидк\w*|скин\w*|сброс\w*|перв\w* взнос|залог|"
    r"купил[аи]?|покупал[аи]?|уже продал[аи]?|обошл\w*|ушл[аои]|уехал[аои]?|"
    r"предоплат\w*|доставк\w*|пробег|из них|дешевле на|цена же|написано|указано)"
    r"(?: на| в| за| по| еще| около| примерно)*[ ,:]*$")
RANGE = re.compile(r"(?:\bза|\bдо|\bот|торг\w*|бюджет\w*|интерес\w*|цена|макс\w*|пределах|районе|рас+чит\w*)\s*$")
TIME = re.compile(r"(?:\bчас\w*|\bврем\w*|\bминут\w*|\bс \d+ до|\bпосле|завтра в|сегодня в|в \d+[.:])\s*$")
REFERENCE = re.compile(r"^(?:прода[ею]т|продавал|предлагали|брал[аи]?\b|взял[аи]?\b|наш[её]л|это за что|мотор|запас хода|начало)")
OPINION = re.compile(r"(?:готов\w* на|на руках|у нас|у меня|за|наличными|бюджет|до|по сумме|цена)$")
STRONG = re.compile(r"(?:согласен|устраивает|договоримся|смогу предложить|могу отдать|готов отдать|отдам|предлагаю|могу предложить|заберу|хотел бы купить)(?: вам| сегодня)?(?: за| по)?$")
UNIT_NEXT = re.compile(r"^(?:года|лет|мес|мин|час|дн|см\b|мм\b|м²|кв|км|шт|метр|сот|чел|этаж|взр|ч\b|рождения|кг|тонн|заняти)")


def adjust(chat, ranked):
    if not ranked and not any(EXTRA.search(m['text']) for m in chat.messages if not m['side']):
        return []
    probs = dict((text, prob) for prob, text in ranked)
    out = defaultdict(float)
    seller = ''
    dialogue = ' '.join(normalize(m['text']) for m in chat.messages if not m['side'])
    trade = bool(re.search(r"\bобмен|доплат|поменя|менять|бартер", dialogue))
    for msg in chat.messages:
        raw = msg['text']
        if msg['side']:
            seller = normalize(raw)
            continue
        for match in EXTRA.finditer(raw):
            if re.search(r"за\b|предл|дам\b|отда|забер|бюдж", normalize(raw)):
                out[match[0]] = .85
        for a, b, text in spans(raw):
            score = probs.get(text, 0)
            original = score
            price = normalize(text)
            left = normalize(raw[:a])[-90:]
            right = normalize(raw[b:])[:80]
            post = right.lstrip(' .,!?-:;)')
            monetary = bool(CURRENCY.search(price) or re.search(r"\d{2,}|[.,]\d|сот|сто\b|триста|двести", price))
            physical = PHYSICAL.search(right) or re.search(r"м[²2]?$",price) and not re.search("лям",price)
            ranged = BETWEEN.search(left)
            from_price = bool(re.match(r"^(?:-|–|—|до\b)\s*\d", right))

            time = bool(TIME.search(left) or re.search(r"\bс \d+(?:[.:]\d+)? до$",left))
            if not physical and not from_price and not price.startswith("0") and not time:
                if monetary and EXPLICIT.search(left):
                    score = max(score, .78)
                if re.match(r"^(?:готов[аы]? (?:забрать|отдать|купить)|забер[уе]|отдади|куплю|договорим|не отдад|это (?:мой )?предел|потолок|бюджет|могу предложить)", post):
                    score = max(score, .79)
                if re.search(r"\bза\s*$",left) and AFTER.search(post):
                    score = max(score, .85)
                if re.search(r"(?:бюджет|пределах|рас+читыва\w*|на руках)\b",left[-26:]) and monetary:
                    score = max(score, .68)
                if chat.vertical == 'Realty' and CURRENCY.search(price):
                    if price == normalize(raw).strip(" .?!") or re.search(r"\b(?:до|за)$",left):
                        score = max(score, .61)
                if not left and not post and monetary and not trade and re.search(r"бюджет|цен[ау]|сколько хот", seller):
                    score = max(score, .72)
                if chat.vertical == 'Realty' and not trade:
                    if (monetary and OPINION.search(left) and score > .18) or post.startswith(("+ ку", "+ счетчик", "+ комм")):
                        score = max(score, .60)
                    if re.search(r"\bу (?:нас|меня)$",left) and re.match(r"^(?:есть|на руках)",post):
                        score = max(score, .70)
                if chat.vertical == 'Services' and CURRENCY.search(price) and re.search(r"(?:за |один |кажд\w+ |по )\w*\s*$", left) and re.search(r"интересно|бюджет|оплата",right):
                    score = max(score, .60)
                if ranged and not UNIT_NEXT.match(post):
                    prefix = re.split(r"\d+(?:[.,]\d+)?\s*(?:-|–|—|до|или)\s*$", left)[0]
                    if (RANGE.search(prefix) and not re.search(r"час|врем|минут|\bс \d+ до",left)) or BUDGET.search(left) or not prefix.strip() and (
                            re.search(r"цен|бюджет|торг|сколько да",seller) or re.search(r"договор|интерес",post)):
                        score = max(score, .77)

            # A cue should rescue low-confidence offers without overturning a
            # more likely counteroffer simply because the first one says "за".
            if score > original:
                score = max(original, min(score, THRESHOLDS[chat.vertical]+.015 + original*.12))
            if monetary and not physical and not time and not from_price:
                if STRONG.search(left) and original > .10:
                    score = max(score, min(.82, original+.31))
                if re.match(r"^(?:возьмете|заберете|выкупите|примете)",post) and left.endswith("за"):
                    score = max(score, .84)
                if re.match(r"^(?:отдам|могу предложить|край|максимум|потолок|больше нет)",post):
                    score = max(score, original+.18)
            # A past transaction, a rejected amount or an add-on has lower
            # priority even when a price-like currency suffix is present.
            if (SECONDARY.search(left) and not re.search(r"доставк\w* за$", left)) or (
                REJECT.search(post) and not right.startswith(('.', '!'))
            ) or re.search(r"^(?:застройщик|дилер|в магазине) прода",post):
                score *= .18
            if re.search(r"(?:\bна|до конца|середин\w*|в конце)$",left) and re.fullmatch(r"20[12]\d", price):
                score *= .1
            if re.match(r"^\d+(?:,\d+){2,}$", price) and not re.fullmatch(r"\d{1,3}(?:,\d{3})+",price):
                score *= .15
            if not CURRENCY.search(price) and (UNIT_NEXT.search(right) or re.search(r"\b(?:рост|размер|площадь|минут через|пробег|высота|ширина)\s*$",left)):
                score *= .15
            if REFERENCE.match(post) or re.search(r"назад за$|продаю за$|скидку в$|это все$|за это все$",left):
                score *= .25
            if re.match(r"^[-–—]\s*\d+\s*(?:см\b|мм\b|км\b|м²|метр)", right):
                score *= .1
            if time and not CURRENCY.search(price) and re.fullmatch(r"[012]?\d",price):
                score *= .15
            if re.search(r"(?:все|итого|общая сумма|насчитал|посчитал)[^\d]{0,8}$",left) and re.search(r"правильно|верно|получается",right):
                score *= .25
            if trade and re.search(r"доплат\w*|ценю в|свою продаю", left[-20:]) and not re.search(r"\bза$",left):
                score *= .3
            if 'написано '+price in dialogue and not STRONG.search(left):
                score *= .25
            if from_price and not (re.match(r"^-\d+[а-я]",right) and score>.85):
                score *= .6
            out[text] = max(score, out[text])
    return sorted(((p, v) for v, p in out.items()), reverse=True)


def choose_price(row, options, threshold):
    """Prefer a higher counteroffer among similarly plausible, comparable prices."""
    if not options or options[0][0] < threshold:
        return NONE
    best, answer = options[0]
    if len(options) == 1:
        return answer
    base = amount(normalize(answer))[1]
    largest = 1.0
    for score, text in options[1:]:
        if score < max(.32, best - .35):
            break
        if re.search(r"\d[а-яa-z]\d", text, re.I):
            continue  # Alphanumeric model numbers are unreliable for magnitude comparisons.
        factor = ratio(amount(normalize(text))[1], base)
        if not largest < factor <= 1.6:
            continue
        for msg in row.messages:
            if msg['side'] or text not in msg['text']:
                continue
            left, _, right = msg['text'].partition(text)
            left = normalize(left)[-35:]
            right = normalize(right)[:35]
            explicit = (STRONG.search(left) or re.search(r"давайте(?: мне)? за$", left) or re.match(
                r"^(?:отдад|забер|куплю|договор|это макс|готов|край|предлаг|устроит)", right))
            if explicit or (not left and right in ('', '?')):
                largest, answer = factor, text
                break
    return answer


def infer(rows, ranked, thresholds=THRESHOLDS):
    answers = []
    for row, candidates in zip(rows, ranked, strict=True):
        options = adjust(row, candidates)
        answers.append(choose_price(row, options, thresholds[row.vertical]))
    return answers

