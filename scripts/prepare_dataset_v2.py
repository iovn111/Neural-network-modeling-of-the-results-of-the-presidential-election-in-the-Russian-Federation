"""Подготовка второй версии исторического датасета. Python 3, без зависимостей."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/candidates.csv"
OUT = ROOT / "data/v2"
FIELDS = ("X1", "X2", "X3", "X4", "T1")
SEED = 42

def vector(row):
    return tuple(int(row[f]) for f in FIELDS)

def acceptable(groups, rows):
    train = groups[0]
    if {r["year"] for r in train} != {r["year"] for r in rows}:
        return False
    for f in FIELDS:
        train_values = [int(r[f]) for r in train]
        all_values = [int(r[f]) for r in rows]
        if (min(train_values), max(train_values)) != (min(all_values), max(all_values)):
            return False
    if any({r["X2"] for r in g} != {"0", "1"} for g in groups):
        return False
    seen = {}
    for i, group in enumerate(groups):
        for r in group:
            v = vector(r)
            if v in seen and seen[v] != i:
                return False
            seen[v] = i
    return True

def main():
    with SOURCE.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames)
        rows = list(reader)
    assert len(rows) == 48
    assert len({(r["year"], r["candidate"]) for r in rows}) == 48
    for r in rows:
        r["T1"] = int(r["year"]) - 1996
    state = SEED
    # Fisher–Yates с фиксированным 32-битным генератором.
    # Принимается первое разбиение, удовлетворяющее ограничениям по X.
    # D1 и результаты обучения не участвуют в выборе.
    for attempt in range(1, 10001):
        shuffled = rows.copy()
        for i in range(len(shuffled)-1, 0, -1):
            state = (1664525 * state + 1013904223) % 2**32
            j = state * (i + 1) // 2**32
            shuffled[i], shuffled[j] = shuffled[j], shuffled[i]
        groups = [shuffled[:36], shuffled[36:44], shuffled[44:]]
        if acceptable(groups, rows):
            break
    else:
        raise RuntimeError("Подходящее разбиение не найдено")
    OUT.mkdir(parents=True, exist_ok=True)
    header.insert(header.index("D1"), "T1")
    for name, group in zip(("train", "validation", "test"), groups):
        for r in group:
            r["split"] = name
        with (OUT / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["X1","X2","X3","X4","X5","D1"])
            writer.writerows([*vector(r), r["D1"]] for r in group)
    with (OUT / "candidates.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(shuffled)
    print(f"Seed={SEED}; принятое перемешивание #{attempt}; размеры 36/8/4")

if __name__ == "__main__":
    main()
