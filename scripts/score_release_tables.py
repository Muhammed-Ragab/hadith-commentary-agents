"""Recompute the paper's RQ1 yields, operation profiles (tab:ops) and human check (tab:human).

Reads only the two released label files, which hold IDs and labels and no source text:

    outputs/evaluation/move_labels.csv         one row per move (or per note without a move)
                                               for the study, control and matn-only arms
    outputs/evaluation/human_check_labels.csv  the 120 moves of the two blind review rounds

Run from the repository root:

    python scripts/score_release_tables.py

The bootstrap follows the review protocol: one RNG, random.Random(20261126); for each of
10,000 resamples and for each commentator in the order nawawi, cayni, mazandarani, draw that
commentator's rows with replacement; the same resample serves kappa and AC1; percentile CI
with linear interpolation.
"""
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "outputs" / "evaluation"
COMMS = ["nawawi", "cayni", "mazandarani"]
REQUESTED = {"nawawi": 65, "cayni": 60, "mazandarani": 60}  # sample specs, see RESULTS.md
SEED, NBOOT = 20261126, 10000


def read(name):
    with open(EVAL / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def yields(rows):
    print("RQ1: yield = moves per requested bab")
    print(f"{'arm':12} {'condition':9} {'notes':>5} {'no_move':>7} {'moves':>5} {'yield':>6} {'ratio':>6}")
    for c in COMMS:
        base = None
        for arm in ("study", "control", "matnonly"):
            sub = [r for r in rows if r["arm"] == arm and r["commentator"] == c]
            notes = {r["bab_ref"] for r in sub}
            moves = sum(1 for r in sub if r["move"])
            no_move = len({r["bab_ref"] for r in sub if not r["move"]})
            y = moves / REQUESTED[c]
            base = y if arm == "study" else base
            ratio = "" if arm == "study" else f"{y / base:.3f}"
            print(f"{c:12} {arm:9} {len(notes):5} {no_move:7} {moves:5} {y:6.2f} {ratio:>6}")
    print()


def profiles(rows):
    study = [r for r in rows if r["arm"] == "study" and r["move"]]
    counts = {c: Counter(r["operation"] for r in study if r["commentator"] == c) for c in COMMS}
    totals = {c: sum(counts[c].values()) for c in COMMS}
    ops = sorted({r["operation"] for r in study},
                 key=lambda o: -sum(counts[c][o] / totals[c] for c in COMMS))
    print("tab:ops: share of each commentator's moves (%)")
    print(f"{'operation':30}" + "".join(f"{c:>13}" for c in COMMS))
    for o in ops:
        print(f"{o:30}" + "".join(f"{100 * counts[c][o] / totals[c]:13.1f}" for c in COMMS))
    print(f"{'moves':30}" + "".join(f"{totals[c]:13}" for c in COMMS))
    print()


def kappa_ac1(pairs, cats):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pr = {c: sum(a == c for a, _ in pairs) / n for c in cats}
    pm = {c: sum(b == c for _, b in pairs) / n for c in cats}
    pe_k = sum(pr[c] * pm[c] for c in cats)
    k = (po - pe_k) / (1 - pe_k) if pe_k < 1 else None
    pe_g = sum(((pr[c] + pm[c]) / 2) * (1 - (pr[c] + pm[c]) / 2) for c in cats) / (len(cats) - 1)
    g = (po - pe_g) / (1 - pe_g) if pe_g < 1 else None
    return k, g


def pct(vals, p):
    i = (len(vals) - 1) * p
    lo = int(i)
    hi = min(lo + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (i - lo)


def human(rows):
    cats = ["language", "reports", "law_and_schools", "tawil_and_doctrine", "polemic_and_authority"]
    for rnd in ("1", "2"):
        sub = [r for r in rows if r["round"] == rnd]
        pairs = [(r["reader_family"], r["model_family"]) for r in sub]
        k, g = kappa_ac1(pairs, cats)
        groups = {c: [(r["reader_family"], r["model_family"]) for r in sub if r["commentator"] == c]
                  for c in COMMS}
        rng = random.Random(SEED)
        ks, gs = [], []
        for _ in range(NBOOT):
            sample = []
            for c in COMMS:
                sample += [rng.choice(groups[c]) for _ in range(len(groups[c]))]
            bk, bg = kappa_ac1(sample, cats)
            if bk is not None:
                ks.append(bk)
            if bg is not None:
                gs.append(bg)
        ks.sort()
        gs.sort()
        agree = sum(a == b for a, b in pairs)
        print(f"tab:human, round {rnd} (n = {len(sub)})")
        print(f"  agreement {agree}/{len(sub)}; Cohen's kappa {k:.2f} "
              f"(95% CI {pct(ks, .025):.2f}-{pct(ks, .975):.2f}); Gwet's AC1 {g:.2f} "
              f"(95% CI {pct(gs, .025):.2f}-{pct(gs, .975):.2f})")
        print("  per commentator: " + " / ".join(
            f"{c} {sum(a == b for a, b in groups[c])} of {len(groups[c])}" for c in COMMS))
        print(f"  {'family':24} {'model':>5} {'reader':>6} {'both':>5}")
        for c in cats:
            both = sum(a == b == c for a, b in pairs)
            print(f"  {c:24} {sum(b == c for _, b in pairs):5} {sum(a == c for a, _ in pairs):6} {both:5}")
        print("  confusion matrix, rows reader, columns model (families in the order above)")
        for a in cats:
            print("    " + " ".join(f"{sum(x == a and y == b for x, y in pairs):3}" for b in cats))
        if rnd == "2":
            lenient = sum(r["model_family"] in (r["reader_family"], r["reader_second_family"]) for r in sub)
            print(f"  counting the reader's second family: {lenient}/{len(sub)}")
        else:
            fits = [r for r in sub if r["label_fits"] == "yes"]
            mism = [r for r in fits if r["reader_family"] != r["model_family"]]
            print(f"  after the reveal, model label judged fitting: {len(fits)}, "
                  f"of which the blind family differed: {len(mism)}")
        print()


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    import argparse
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    moves = read("move_labels.csv")
    yields(moves)
    profiles(moves)
    human(read("human_check_labels.csv"))


if __name__ == "__main__":
    main()
