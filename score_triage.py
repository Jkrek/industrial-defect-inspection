"""Re-score the captured decisions and compare the two documentation policies."""
import json
from pathlib import Path
from statistics import median

from investigation import collect, review_sources, rule, summary
from run_investigations import CHALLENGES, challenge


def score(rows):
    if len(rows) != len(CHALLENGES):
        raise ValueError("Incomplete test run")
    counts = dict(baseline=0, single=0, panel=0, search=0, reviewed=0)
    for i, (result, (symptoms, events, expected)) in enumerate(zip(rows, CHALLENGES)):
        row = challenge(i, symptoms, events)
        _, docs = collect(row, summary(i % 2 == 0))
        if (row["id"] != result["id"] or expected != result["expected"] or
                result["procedures"] != [d["id"] for d in docs] or result["baseline"] != rule(row)):
            raise ValueError("Case data changed. Generate a new benchmark.")
        counts["baseline"] += result["baseline"] == expected
        for mode in ("single", "panel"):
            counts[mode] += result[mode]["choice"] == expected
        code = ["SIM-11", "SIM-24", "SIM-32", "SIM-90"][expected]
        counts["search"] += code in result["procedures"]
        counts["reviewed"] += code in [d["id"] for d in review_sources(row, docs)]
    return {"cases": len(rows), "correct": counts,
            "median_ms": {k: median(r[k]["ms"] for r in rows) for k in ("single", "panel")}}


if __name__ == "__main__":
    print(json.dumps(score(json.loads(Path("benchmarks/triage_eval.json").read_text())), indent=2))
