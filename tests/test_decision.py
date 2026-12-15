"""Emergency decision tests.

Run: .venv/bin/python -m pytest -s tests/test_decision.py
Prints every result and the failing file names. Does not adjust thresholds.
"""
import csv
import glob
import os

import pytest

import pipeline

GROUPS = {}
OUT_TXT = "results/decision_test_report.txt"
OUT_CSV = "results/decision_test_rows.csv"


def _paths(pattern):
    return sorted(glob.glob(pattern))


def _run(paths):
    rows = []
    for path in paths:
        r = pipeline.analyze_file(path)
        sev = r.get("severity") or {}
        rows.append({
            "file": path,
            "action": r["action"],
            "reason": r["reason"],
            "class": r.get("display_class", ""),
            "confidence": ("-" if r.get("confidence") is None
                           else f"{r['confidence']:.3f}"),
            "affected": ("-" if r.get("affected_score") is None
                         else f"{r['affected_score']:.3f}"),
            "green": f"{r.get('plant_fraction', 0) * 100:.1f}%",
            "severity": ("-" if sev.get("pct") is None
                         else f"{sev['pct']}%"),
        })
    return rows


def _print_group(name, rows):
    GROUPS[name] = rows
    print(f"\n=== {name} ({len(rows)}) ===")
    print(f"{'file':52} {'action':16} {'class':28} {'conf':>5} {'score':>5} "
          f"{'green':>6} {'sev':>6}")
    for r in rows:
        print(f"{os.path.basename(r['file'])[:52]:52} {r['action']:16} "
              f"{r['class'][:28]:28} {r['confidence']:>5} "
              f"{r['affected']:>5} {r['green']:>6} {r['severity']:>6}")


def _fail(names):
    return "failing files:\n" + "\n".join(f"  {n}" for n in names)


@pytest.fixture(scope="session", autouse=True)
def write_report():
    yield
    os.makedirs("results", exist_ok=True)
    with open(OUT_TXT, "w") as f:
        f.write("Emergency decision test report\n")
        f.write("Thresholds come from validation only; tests do not change them.\n")
        for name, rows in GROUPS.items():
            f.write(f"\n=== {name} ({len(rows)}) ===\n")
            for r in rows:
                f.write(f"{r['file']}\t{r['action']}\t{r['class']}\t"
                        f"conf={r['confidence']}\tscore={r['affected']}\t"
                        f"green={r['green']}\tseverity={r['severity']}\n")
            f.write(f"actions: {_counts(rows)}\n")
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group", "file", "action", "reason",
                                          "class", "confidence", "affected",
                                          "green", "severity"])
        w.writeheader()
        for name, rows in GROUPS.items():
            for r in rows:
                w.writerow({"group": name, **r})


def _counts(rows):
    out = {}
    for r in rows:
        out[r["action"]] = out.get(r["action"], 0) + 1
    return out


def test_healthy_lab_mostly_skip():
    paths = _paths("samples/test/healthy/*")
    assert len(paths) >= 20, f"need 20 healthy lab photos, found {len(paths)}"
    rows = _run(paths)
    _print_group("healthy lab (target >= 90% Skip)", rows)
    skipped = [r for r in rows if r["action"] == "Skip"]
    bad = [r["file"] for r in rows if r["action"] != "Skip"]
    print(f"Skip: {len(skipped)}/{len(rows)} = "
          f"{100 * len(skipped) / len(rows):.1f}%")
    assert len(skipped) / len(rows) >= 0.90, _fail(bad)


def test_affected_lab_spray_or_check():
    paths = _paths("samples/test/affected/*")
    assert len(paths) >= 20, f"need 20 affected lab photos, found {len(paths)}"
    rows = _run(paths)
    _print_group("affected lab (target >= 80% Spray or Check closer)", rows)
    good = [r for r in rows
            if r["action"] in ("Spray", "Check closer")]
    bad = [r["file"] for r in rows
           if r["action"] not in ("Spray", "Check closer")]
    print(f"Spray or Check closer: {len(good)}/{len(rows)} = "
          f"{100 * len(good) / len(rows):.1f}%")
    assert len(good) / len(rows) >= 0.80, _fail(bad)


def test_non_plant_always_no_plant():
    paths = (_paths("samples/negatives/generated_sand/*.png")
             + _paths("samples/negatives/*.png"))
    assert len(paths) >= 10, f"need at least 10 non-plant photos, found {len(paths)}"
    rows = _run(paths)
    _print_group("non-plant sand/soil/wall/sky (target 100% No plant found)", rows)
    bad = [r["file"] for r in rows if r["action"] != "No plant found"]
    print(f"No plant found: {len(rows) - len(bad)}/{len(rows)} = "
          f"{100 * (len(rows) - len(bad)) / len(rows):.1f}%")
    assert not bad, _fail(bad)


def test_real_healthy_rarely_spray():
    paths = _paths("samples/negatives/healthy_real/*")
    assert len(paths) >= 5, f"need 5 real healthy photos, found {len(paths)}"
    rows = _run(paths)
    _print_group("real healthy plants (target at most 1 in 5 Spray)", rows)
    sprayed = [r["file"] for r in rows if r["action"] == "Spray"]
    limit = max(1, len(rows) // 5)
    print(f"Spray: {len(sprayed)}/{len(rows)} (limit {limit})")
    assert len(sprayed) <= limit, _fail(sprayed)
