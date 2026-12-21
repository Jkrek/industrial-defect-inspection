"""Rebuild public examples and challenge cases, without any image or network access."""
import argparse
import json
from pathlib import Path

from council import Local, deliberate, fingerprint
from investigation import ARCHIVE, collect, records, rule, summary

# Author labels independently of the rule. Each string is a set of binary observations.
# First triplet = repeating track, reference drift, isolated lot. Second = guide, camera, lot changes.
CHALLENGES = [
    ("100", "101", 0), ("010", "110", 1), ("001", "011", 2), ("110", "110", 3),
    ("100", "000", 3), ("011", "001", 2), ("110", "100", 0), ("111", "010", 1),
    ("000", "111", 3), ("011", "011", 3), ("001", "100", 3), ("101", "101", 3),
]


def challenge(i, symptoms, events):
    return dict(id=f"T{i:02d}",
                shift=dict(zip(["repeated_track", "reference_drift", "isolated_lot"],
                               [s == "1" for s in symptoms])),
                work=dict(zip(["guide_change", "camera_change", "lot_change"],
                              [s == "1" for s in events])))


def evaluate(model):
    results = []
    for i, (symptoms, events, expected) in enumerate(CHALLENGES):
        row = challenge(i, symptoms, events)
        case, docs = collect(row, summary(i % 2 == 0))
        results.append(dict(id=row["id"], expected=expected, baseline=rule(row),
                            procedures=[d["id"] for d in docs],
                            single=deliberate(case, model, False), panel=deliberate(case, model, True)))
        print(row["id"], results[-1]["panel"]["choice"], flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    model = Local(args.model)
    archive = {}
    for row in records()["lines"]:
        for alert in (True, False):
            case, _ = collect(row, summary(alert))
            archive[fingerprint(case)] = dict(single=deliberate(case, model, False),
                                               panel=deliberate(case, model, True))
            ARCHIVE.write_text(json.dumps(archive, indent=2) + "\n")
            print(row["id"], alert, flush=True)
    if args.evaluate:
        Path("benchmarks/triage_eval.json").write_text(json.dumps(evaluate(model), indent=2) + "\n")
