"""Проверка результатов пятифакторной модели. Для выпуклой оболочки: numpy, scipy."""
import csv
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data" / "v2"

def read(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def metrics(actual, predictions):
    e = [a-b for a,b in zip(actual, predictions)]
    return statistics.mean(map(abs, e)), math.sqrt(statistics.mean(x*x for x in e))

def main():
    train = read("train.csv")
    val = read("validation.csv")
    test = read("test.csv")
    result = read("results/test_results.csv")
    assert (len(train),len(val),len(test),len(result)) == (36,8,4,4)
    actual = [float(r["D1"]) for r in result]
    predicted = [float(r["Y1"]) for r in result]
    baseline = statistics.mean(float(r["D1"]) for r in train)
    for label, values in [("Model", predicted), ("Mean baseline", [baseline]*len(actual))]:
        print(label, "MAE, RMSE:", metrics(actual, values))
    try:
        import numpy as np
        from scipy.optimize import linprog
    except ImportError:
        print("Convex hull check requires numpy and scipy")
        return
    def vectors(rows):
        return np.array([[float(r[f"X{i}"]) for i in range(1,6)] for r in rows])
    x = vectors(train)
    a = np.vstack([x.T, np.ones(len(x))])
    for label, rows in [("Validation", val), ("Test", test)]:
        inside = [linprog(np.zeros(len(x)), A_eq=a, b_eq=np.r_[row,1],
                          bounds=(0,None), method="highs").success
                  for row in vectors(rows)]
        print(label, "inside convex hull:", sum(inside), "/", len(inside), inside)

if __name__ == "__main__":
    main()
