"""Train an exact-span extractor, evaluate by vertical, build Stepik CSV."""
import argparse
import csv
import json
import os
import zipfile
from pathlib import Path
from collections import defaultdict

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from features import chat_features
from decision import infer
from prices import VERTICALS, NONE, read_chats


def deduplicate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row.id].append(row)
    return [g[0] for g in groups.values() if all(r == g[0] for r in g)]


def dataset(chats):
    keys, x, y = [], [], []
    for i, chat in enumerate(chats):
        for price, features, label in chat_features(chat):
            keys.append((i, price))
            x.append(features)
            y.append(label)
    print(f"{len(chats)} chats, {len(keys)} spans")
    return keys, np.asarray(x, dtype=np.float32), np.asarray(y)


def classify(x, y, test):
    from sklearn.ensemble import HistGradientBoostingClassifier
    models = [
        HistGradientBoostingClassifier(learning_rate=.085, max_iter=160, max_leaf_nodes=k,
                                       l2_regularization=1.5, max_features=.67, random_state=k,
                                       early_stopping=False) for k in (12, 23, 32)
    ]
    predictions = []
    for model in models:
        model.fit(x, y)
        predictions.append(model.predict_proba(test)[:, 1])
    return np.mean(predictions, axis=0)


def rank(rows, keys, scores):
    results = [defaultdict(float) for _ in rows]
    for (i, price), prob in zip(keys, scores):
        results[i][price] = max(prob, results[i][price])
    return [sorted(((p, v) for v, p in group.items()), reverse=True) for group in results]


def apply_review(rows, automatic, path):
    """Apply a separate, optional review of this test set only."""
    answers = dict(zip((r.id for r in rows), automatic, strict=True))
    seen = set()
    with open(path, newline='', encoding='utf-8-sig') as file:
        for r in csv.DictReader(file):
            key = r['chat_id']
            if key not in answers or key in seen:
                raise ValueError(f'Unexpected or repeated review ID {key}')
            seen.add(key)
            answers[key] = r['target_price']
    return [answers[r.id] for r in rows]


def evaluate(rows, values, print_table=True):
    scores = []
    for category in VERTICALS:
        pairs = [(r.target, v) for r, v in zip(rows, values) if r.vertical == category]
        p = sum(v != NONE for t, v in pairs)
        t = sum(t != NONE for t, v in pairs)
        c = sum(v == t and v != NONE for t, v in pairs)
        f1 = 2*c/(t+p) if t+p else 0
        scores.append(f1)
        if print_table:
            print(f"{category:10}  P={p:3} T={t:3} C={c:3}  F1={f1:.5f}")
    if print_table:
        print(f"macro-F1={np.mean(scores):.6f}")
    return scores


def write_csv(filename, rows, answers):
    if len(rows) != len(answers) or len({row.id for row in rows}) != len(rows):
        raise ValueError("Invalid answer count or repeated ID")
    for chat, y in zip(rows, answers):
        if not y or y != y.strip() or (y != NONE and not any(
                y in m["text"] for m in chat.messages if not m["side"])):
            raise ValueError(f"Invalid price in {chat.id}: {y!r}")
    with open(filename, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows((r.id, y) for r, y in zip(rows, answers))
    with open(filename, encoding="utf-8", newline="") as f:
        assert list(csv.reader(f)) == [["chat_id", "target_price"]] + [
            [r.id, y] for r, y in zip(rows, answers)]


def extract(archive, folder):
    with zipfile.ZipFile(archive) as z:
        for name in ('train.csv', 'val.csv', 'test.csv'):
            path = Path(folder) / name
            data = z.read(name)
            if path.exists() and path.read_bytes() != data:
                raise FileExistsError(f"Different file already exists: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--archive", help="Extract the three CSV files from the original ZIP")
    parser.add_argument("--review", help="Optional review.csv with revised test predictions")
    args = parser.parse_args()
    if args.archive:
        extract(args.archive, args.data)
    train, val, test = [read_chats(s, args.data) for s in ("train", "val", "test")]
    assert not ({row.id for row in train} & {row.id for row in val+test})
    assert not ({row.id for row in val} & {row.id for row in test})
    _, x, y = dataset(deduplicate(train))
    vk, vx, vy = dataset(val)
    tk, tx, _ = dataset(test)
    for name, rows, keys, xt in (("val", val, vk, vx), ("test", test, tk, tx)):
        if name == 'test':
            x, y = np.vstack((x, vx)), np.r_[y, vy]
        ranked = rank(rows, keys, classify(x, y, xt))
        Path(name + "_scores.json").write_text(json.dumps(ranked, ensure_ascii=False), encoding="utf8")
        answers = infer(rows, ranked)
        if name == 'val':
            evaluate(rows, answers)
        else:
            write_csv("answer_auto.csv", rows, answers)
            final = apply_review(rows, answers, args.review) if args.review else answers
            print("Revised test predictions:", sum(x != y for x, y in zip(answers, final)))
            write_csv("answer.csv", rows, final)
            print(f"answer.csv: {len(final)} chats, {final.count(NONE)} NONE")


if __name__ == "__main__":
    main()
