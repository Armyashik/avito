"""Independent format checks and reproducibility from the saved model scores."""
import csv
import json
from pathlib import Path
from collections import Counter

from prices import read_chats, spans, NONE, Chat
from decision import infer


def check_examples():
    for message, expected in [
        ("За 12,5к заберу.", ["12,5к"]),
        ("Ну максимум 13 тысяч", ["13 тысяч"]),
        ("Дам 1\u00a0200\u00a0000 ₽?", ["1\u00a0200\u00a0000 ₽"]),
        ("<PERSON_NAME-#0>, за 10–12 К?", ["10", "12 К"]),
        ("шесть сотен", ["шесть сотен"]),
    ]:
        assert [x for _, _, x in spans(message)] == expected
    chat = Chat("007", "Goods", [
        {"text": "За 12 тысяч заберу.", "side": False},
        {"text": "Могу за 14.", "side": True},
        {"text": "13 тысяч?", "side": False},
    ], None)
    assert infer([chat], [[(.85, "12 тысяч"), (.9, "13 тысяч")]]) == ["13 тысяч"]
    chat = Chat("008", "Goods", [
        {"text": "Торг возможен?", "side": False},
        {"text": "За 14 тысяч отдам", "side": True},
        {"text": "Дорого", "side": False},
    ], None)
    assert infer([chat], [[]]) == [NONE]


def validate(test, path):
    with open(path, newline='', encoding='utf8') as file:
        reader = csv.reader(file)
        assert next(reader) == ['chat_id', 'target_price']
        rows = list(reader)
    assert len(rows) == len(test) == 3349
    assert all(len(r) == 2 for r in rows)
    mapping = dict(rows)
    assert len(mapping) == len(rows) and set(mapping) == {c.id for c in test}
    counts = Counter()
    for c in test:
        y = mapping[c.id]
        assert y and y.strip() == y and not y.endswith('?'), c.id
        if y != NONE:
            assert any(m['side'] is False and y in m['text'] for m in c.messages), (c.id, y)
            counts[c.vertical] += 1
    print(path, 'OK', dict(counts), 'NONE', len(test) - sum(counts.values()))
    return [mapping[c.id] for c in test]


def from_scores(split, rows):
    scores = json.loads(Path(split + '_scores.json').read_text(encoding="utf8"))
    return infer(rows, scores)


if __name__ == '__main__':
    check_examples()
    test = read_chats('test')
    final = validate(test, 'answer.csv')
    if Path('test_scores.json').exists() and Path('answer_auto.csv').exists():
        automatic = validate(test, 'answer_auto.csv')
        assert automatic == from_scores('test', test)
        if final != automatic:
            with open('review.csv', encoding='utf8', newline='') as f:
                changes = list(csv.DictReader(f))
            assert len({r['chat_id'] for r in changes}) == len(changes)
            assert {r['chat_id']: (r['model_price'], r['target_price']) for r in changes} == {
                c.id: (base, revised) for c, base, revised in zip(test, automatic, final) if base != revised}
            print('Revised:', len(changes))
    if Path('val_scores.json').exists():
        from solve import evaluate
        val = read_chats('val')
        evaluate(val, from_scores('val', val))

