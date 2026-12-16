"""Context and competition features for exact span classification."""
from collections import Counter
import re
from prices import VERTICALS, spans, MASK, MIL, THOU

# Patterns matched in separate windows, so "за" before a price differs from
# "за" before a unit of time. All normalized text stays inside the model.
KEYS = [re.compile(s) for s in (
    r"\bза\b", r"\bдо\b", r"\bпо\b", r"\bот\b", r"\bна\b", r"\bв\b",
    r"бюдж|бюж|бюд|бюжд|рассчит|расчит|рассчет|расчет|улож|уклад|располаг|ориентир",
    r"предл|предал|предож|предлог|предлаг|предлож|предлога",
    r"отда|отдо|отдад|отд[оа]е|отпуст|отд[ао]ш|уступ|уступи|скине|подвин",
    r"заб[еи]р|забр|забир|забер|возьм|вазм|возму|взя|беру|берем|выкуп|куп[ил]|пр[ао]да",
    r"готов|смог|можн|может|возмож|получ|рассмотр|рассмат|расмот|обсуд|устро|интересн|пойд|подой|договор|соглас|устраив",
    r"макс|край|предел|потолок|больше|всего|хотел|хочу|только|хотя бы|дава|сдела|норм|потян|могу|можем",
    r"цен|торг|стоим|стоит|дорог|дешев|сумм|ден[ье]|деньг|руб|тыс|миллион|налич|налом|оплат|запла|платить|плачу",
    r"прие[дх]|вые|сегод|завтра|сразу|забра|сейчас|нал\b|наличк|рук[аи]|сделк",
    r"обмен|меняю|доплат|добав|скид|скину|уступк|сниз|сбро|рассроч|взнос|скидк|сброс|первонач|платеж|достав|пересыл|залог|предопл|аванс",
    r"сколько|какая|какой|почем|скока|скольк|какую|почему|объявлен|указан|написан|выставл|актуаль|правильно",
    r"пробег|объем|двиг|кузов|год|лошад|сотк|метр|размер|площад|час|дней|жить|челов|мес|дата|суток|взросл|ребен|дет[еи]|квартир|комнат|пассаж",
    r"спасибо|дорог|не под|не инте|неинте|без торг|смысла|отказ|не гот|удач|мало|нет\b|извин|дешевле|не могу|не смо|не от|не расс|даже не|никак",
    r"бюдж|сколько да|за сколько|сколько хот|сколько предл|ваша цена|какая цена|вашу цен|ваш[иеа] предл|вариант|рассчит|расчит|сумм|ценник|как[уюой]+ цен",
    r"\bесли|смож|хват|наш[её]л|думал|имею|есть|у меня|планир|готов|вижу|дали|даю|дал бы|найти",
    r"\?", r"\d", r"тыс|млн|милли|руб|₽|\dк\b", r"номер|телефон|адрес|улиц|фото|видео|документ",
)]
UNIT = re.compile(r"^(?:шт|сут|час|мин|ч\b|дн|лет|год|месяц|мес\b|апр|ма[йя]|март|ию[лн]|авг|сент|окт|нояб|дек|янв|фев|чел|человек|взросл|дет|реб|пасс|мест|г\b|км|мм|см|кв|сот|метр|комн|комн|спал|этаж|недел|ноче|ночь|л\b|кг|тон|куб|раз|гб|gb|х\d|x\d|процент|рублей дешев|скид|доплат|%|[:/]\d)")
LEFT = re.compile(r"(?:\bза|\bдо|бюджет\w*|\bв районе|пределах|сумм\w*|примерно|предлагаю|могу|готов|предложить|заберу|отдадите|отдам|давайте|максимум|макс|хочу|хотел\w*|дам|цена|рассчитывал\w*|наличными|уступите|даю|хотя бы|есть|только|рублей|около|предложу|всего)[\W_]*$")
RIGHT = re.compile(r"^(?:отда|можн|прод|заб|готов|буд|выкуп|может|возь|уступ|денег|край|макс|бюдж|сегод|завтра|дорог|нал|если|торг|прие|предл|куп|устро|интер|рассмо|хоч|дам|подой|соглас|пойд|сразу|смог|нет\b|догов|возмож|потолок)")
DATE = re.compile(r"^(?:[012]?\d|3[01])[.,](?:0?[1-9]|1[012])(?:[.,]\d{2,4})?$")
MILLION = re.compile(MIL)
THOUSAND = re.compile(THOU)
NUMERIC = re.compile(r"\d+(?:[.,'’ ]\d+)*")
CLEAN = re.compile(r"\s+")


def normalize(x):
    return CLEAN.sub(" ", MASK.sub(" # ", x).lower().replace("ё", "е")).strip()


def amount(x):
    # Rough magnitudes for comparison only. Short offers like 1.5 and 1.550
    # frequently refer to the same order of magnitude.
    g = NUMERIC.search(x)
    if not g:
        return 0., 0.
    num = g[0].replace(' ', '').replace("'", '').replace("’", '').replace(',', '.')
    if num.count('.') > 1 or re.fullmatch(r"\d+\.\d{3}", num):
        num = num.replace('.', '')
    n = float(num[:16])
    unit = x[g.end():].lstrip()
    if MILLION.match(unit):
        extra = re.search(r"\d+", unit)
        return n, n * 1e6 + (int(extra[0][:7]) * 1000 if extra else 0)
    if THOUSAND.match(unit):
        return n, n * 1e3
    return n, n


def ratio(a, b):
    if min(a, b) <= 0:
        return 0
    q = a/b
    while q > 32:
        q /= 1000
    while q < 0.031:
        q *= 1000
    return q


def chat_features(chat):
    ms = chat.messages
    cand = [(i, s, e, y) for i, m in enumerate(ms) if not m['side']
            for s, e, y in spans(m['text'])]
    if not cand:
        return
    texts = [normalize(m['text']) for m in ms]
    selling = [m['side'] for m in ms]
    amounts = [amount(normalize(y)) for i, s, e, y in cand]
    replies = [i for i in range(len(ms)) if selling[i]]
    seller_numbers = [(j, amount(normalize(y))[1]) for j in replies
                      for _, _, y in spans(ms[j]['text']) if re.search(r'\d', y)]
    counts = Counter(j for j, *_ in cand)
    frequencies = Counter(y for *_, y in cand)
    n = len(ms)
    for k, (i, start, end, source) in enumerate(cand):
        raw = ms[i]['text']
        v = normalize(source)
        before, after = normalize(raw[:start]), normalize(raw[end:])
        left, right = before[-65:], after[:65]
        prev = [j for j in replies if j < i]
        nxt = [j for j in replies if j > i]
        q = ' '.join(texts[j] for j in prev[-2:])[-200:]
        r = ' '.join(texts[j] for j in nxt[:2])[:200]
        next_b = ' '.join(texts[j] for j in range(i+1, min(i+4, n)) if not selling[j])[:110]
        prev_b = ' '.join(texts[j] for j in range(max(0,i-3),i) if not selling[j])[-110:]
        num, value = amounts[k]
        other = [b for a, b in amounts if b > 0 and b != value]
        ss = [b for j, b in seller_numbers if b > 0]
        sp = [b for j, b in seller_numbers if j < i and b > 0]
        sn = [b for j, b in seller_numbers if j > i and b > 0]
        digits = re.sub(r'\D', '', v)
        tail = re.sub(r'^[\d.,\s’\']+', '', v)
        strip_right = right.lstrip(' ,.!?-:)')
        features = [
            *(chat.vertical == c for c in VERTICALS),
            n, sum(selling), len(prev), len(nxt), i, n-i, i/n,
            len(cand), k, len(cand)-1-k, counts[i], frequencies[source],
            k>0 and cand[k-1][0]==i, k+1<len(cand) and cand[k+1][0]==i,
            len(texts[i]), len(before), len(after), not before, not after, after.startswith('?'),
            len(v), len(digits), len(tail), v.isdigit(), v.isalpha(), v.startswith('0'),
            v.count(' '), v.count('.'), v.count(','), '₽' in v, 'р' in tail,
            'т' in tail, 'к' in tail, 'м' in tail, 'ты' in tail, 'руб' in tail,
            tail in ('м','к','т','р'), bool(DATE.match(v)), num, value,
            num % 10, num % 100, num % 1000, num % 5, num.is_integer(), 1900 <= num <= 2035,
            v.endswith('00'), v.endswith('0'), digits.endswith('00'), digits.endswith('0'),
            bool(LEFT.search(left)), bool(RIGHT.search(strip_right)), bool(UNIT.search(right)),
            bool(re.search(r"[а-яa-z]$", raw[:start].lower())),
            bool(re.match(r"[а-яa-z]",raw[end:].lower())),
            bool(re.search(r"\d[\s\-–—/]+$",left)), bool(re.match(r"[-–—/]\s*\d", right)),
            bool(re.search(r"\d\s*(?:до|или|и)$",left)),
            bool(re.search(r"(?:от|до|за)[.: ]*$",left)), bool(re.search(r"бюджет на услугу до:$",left)),
            bool(re.search(r"\bза\s*$",left)), bool(re.search(r"\bдо\s*$",left)),
            bool(re.search(r"(?:^|[^\w])на\s*$",left)), bool(re.search(r"\d:$",left)),
            bool(re.search(r"[0-9]\s*[-–—хx*]\s*$", left)), bool(re.match(r"[-–—хx*]\s*\d", right)),
            len(other), len(ss), len(sp), len(sn), value in sp, value in sn,
            ratio(value, max(other, default=0)), ratio(value, min(other, default=0)),
            ratio(value, sp[-1] if sp else 0), ratio(value, sn[0] if sn else 0),
            ratio(value, amounts[k-1][1] if k else 0),
            ratio(value, amounts[k+1][1] if k+1<len(cand) else 0),
        ]
        for pool in (other, ss, sp, sn):
            rel = [ratio(value, other_value) for other_value in pool]
            features.extend((any(.4 < d < 1 for d in rel), any(1 < d < 2.5 for d in rel),
                             any(d==1 for d in rel)))
        for window in (left[-18:], right[:20], left, right, q, r, prev_b, next_b):
            features.extend(bool(rx.search(window)) for rx in KEYS)
        features.extend(cues(v, left, right, q, r, prev_b, next_b))
        yield source, features, int(source == chat.target)



# Language around a possible price. These signals are learned jointly with
# other features, e.g. "на" can introduce a discount or an entire budget.
BUDGET = re.compile(r"б[юу]д?жет|рас+чит|пределах|потолок|рас+ч[её]т|располага|лимит|хватит|улож|уклад|ограничен|диапазон|планиру|ориентирую|в район|рассматрива|сумм[ауойы]|на руках|есть всего|у меня есть|наличн|одобр|хотел[аи]? бы|думал[аи]? в")
OFFER = re.compile(r"отд[ао]|заб[ие]р|забра|куп[ил]|выкуп|пр[оа]да|уступ|возь?м|предл[оа]|готов|приобр|договор|рас+мотр|соглас|предл[ао]г|бер[уе]|устро|взя[лт]|предл[ао]ж|махн|интересн|пойд|торг|отпусти|сдела|по рукам|(?:^| )дам\b")
REQUEST = re.compile(r"как[аоу][йяюе] (?:у вас )?(?:бюджет|цен|сум)|по цене|ваш[аиуе]? (?:цен|сум|бюджет|предл)|сколько (?:вы |хот|готов|можете|предл|планир)|предлагайте|на какую|сумм|бюдж|цен[ау] хотите|цену видите|рас+читыв|цен[ау][? ]*$")
DECLINE = re.compile(r"нет\b|не гот|не отд|не смо|не под|не инте|неинт|не прод|торга нет|без торг|не расс|не могу|маловато|дешево|не вариант|исключено|не получится|к сожалению|откаж|не буд|мало\b|не устро|за эти|за такую|дешевле|не смеш|не акту|ниже|минимум|край")
NEGATIVE = re.compile(r"не (?:готов|возьму|надо|забер|куплю|интерес|отдам|потян|хочу|могу|подход|буду|рассмат)|дорог|почему|объявлени|указан|написан|стоит же|реально стоит|дешевле|продавал|покупал|брали|брал |купил|взял|мне предл|уже предл|обошл|влож|ремонт|стоил|стоят|уходит|выходит|нашел|нашли|продают|просят|предлагают|выставл|заказал")
DISCOUNT = re.compile(r"доплат|добав|скид|скин|сниз|подвин|сбро|уступк|доставк|пересыл|предопл|залог|платеж|взнос|сдач[иа]|аванс|комисси|рассроч")
SIZE = re.compile(r"возраст|рост|ширин|высот|длин|размер|площад|метраж|сколько (?:лет|человек|комнат|метров|квадрат|штук)|квадратур|вес|пробег|около \d+ лет|года|время|часов|минут|телефон|дата|прие[хд]|суток|когда|сколько вас")
PHYSICAL = re.compile(r"^(?:шт|сут|час|мин|ч\b|дн|лет|год|месяц|мес\b|апр|ма[йя]|март|ию[лн]|авг|сент|окт|нояб|дек|янв|фев|чел|человек|взросл|дет|реб|пасс|мест|г\b|км|мм|см|кв|сот|метр|комн|спал|этаж|недел|ноче|ночь|л\b|кг|тон|куб|раз|гб|gb|х\d|x\d|процент|рублей дешев|скид|доплат|%|[:/]\d|пач|квартир|гр\b|упак|рулон|комплект|пар[уы]|двер|меш|машин|билет|гост|размер|павильон|дюйм|квадрат|кил|окн|короб|лист|литр|номер|соток|штук)")
CURRENCY = re.compile(r"тыс|тыщ|млн|миллион|лям|₽|рубл?|[тткр]$|[тткр]\.$|\$|€")
BETWEEN = re.compile(r"\d\s*(?:[—–\-]|до|или)\s*$")
BEFORE = re.compile(r"(?:\bза|\bдо|\bдам|могу|сдела\w+|(?:предл|отда|заб|готов|уступ|хотел|выкуп|прод|купл|договор)\w*)[ ,.!:?+/-]*$")
AFTER = re.compile(r"^(?:(?:отда|заб|готов|предл|уступ|договор|рассмо|сдела|прод|выкуп|устро|приед|интересн|соглас|может|купл|беру|возь|получит|отпуст)\w*|по рукам|если|нал\b|возмож|макс|край|потолок|могу|дам\b|смогу|не (?:отда|уступ|получит|рассм|хотите|прод))")


def cues(v, left, right, question, reply, prev_b, next_b):
    near = left[-32:]+" @ "+right[:32]
    post = right.lstrip(' ,.!?-:)')
    unit = bool(CURRENCY.search(v))
    range_end = bool(BETWEEN.search(left))
    first = bool(re.match(r"^(?:-|—|–|до|или)\s*\d", right))
    offer = bool(BEFORE.search(left) or AFTER.match(post))
    prior = bool(REQUEST.search(question))
    declined = bool(DECLINE.search(reply))
    budget = bool(BUDGET.search(near))
    negative = bool(NEGATIVE.search(near))
    measure = bool(PHYSICAL.match(right) or re.search(r"\d\s*м(?:[²2])?$", v))
    discount = bool(DISCOUNT.search(near))
    monetary = unit or bool(re.search(r"\d{2,}|\d[.,]\d|миллион|тыс|сот|сто\b",v))
    likely = monetary and not measure and not negative and (budget or offer or prior or declined)
    row = [range_end, first, unit, offer, prior, declined, budget, negative, measure, discount,
           monetary, likely, unit and offer, prior and monetary, declined and monetary,
           offer and declined, (offer or budget) and unit, negative and not offer,
           bool(re.search(r"бюджет|улож|пределах|рас+чит|потолок|на руках|располага",near)),
           bool(re.search(r"\bне (?:готов|возьму|забер|куплю|подходит|потян|могу|буду)|дорог|много",near)),
           bool(re.search(r"(?:скине\w*|уступите|подвин\w*|сброс\w*|скидк\w*)\s*(?:на\s*)?$",left)),
           bool(re.search(r"\bза\s*$",left) and AFTER.match(post)),
           bool(re.match(r"^(?:на|за) (?:час|день|метр|сутки|штуку|квадрат|все|человек)", post)),
           bool(re.search(r"(?:за|до|нал|давай|готов|в|от)\s*[+\-–~]*$",left)),
           bool(re.search(r"^\d+(?:[.,]\d+)?$", v) and not left and (not right or right=='?')),
           bool(re.search(r"^(?:добр\w+ \w+|привет\w*|здравств\w*)[!., ]*$",left)),
           bool(re.search(r"сот|десят|сто|миллион|тысяч|лям|двести|триста|полтор",v)),
           bool(re.search(r"^[\d .,]+$",v) and len(v)>1 and v[0]!='0'),
           bool(re.search(r"(?:^| )(?:я |мы )?(?:продам|продаю|хочу продать|отдам|готов отдать)", near)),
           bool(re.search(r"руб|₽|тыс|млн|\d[кр]\b|цен|стоим|торг|деньг|дорог",question+' '+reply)),
           bool(re.search(r"\d",v) and re.search(r"\d",reply) and declined)]
    for rx in [BUDGET, OFFER, REQUEST, DECLINE, NEGATIVE, DISCOUNT, SIZE]:
        row.extend(bool(rx.search(z)) for z in [left[-25:], right[:24], question, reply, prev_b, next_b])
    return row

