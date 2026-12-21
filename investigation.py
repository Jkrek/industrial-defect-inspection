"""Read-only investigation of simulated shift records. Never controls the detector or a line."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import re
from math import sqrt

from council import replay

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "benchmarks" / "investigations.json"
OPTIONS = ["Check guide alignment", "Check camera and lighting", "Check material lot", "Escalate for more evidence"]
ROLES = {"Vision analyst": "Vision", "Shift investigator": "Shift",
         "Maintenance analyst": "Work orders", "Procedure reviewer": "Procedures"}


@lru_cache(maxsize=1)
def records():
    return json.loads((ROOT / "line_records.json").read_text())


def retrieve(query, k=2):
    """Local passage retrieval over the fictional procedure manual."""
    def features(s):
        return Counter(re.findall(r"[a-z]+", s.lower()))
    q = features(query)
    def score(doc):
        x = features(doc["text"])
        return sum(q[w]*x[w] for w in q) / sqrt(sum(v*v for v in x.values()) or 1)
    docs = sorted(records()["manual"], key=score, reverse=True)
    return [d for d in docs if score(d) > 0][:k]


def collect(row, vision):
    shift = row["shift"]
    work = row["work"]
    signs = []
    if shift["repeated_track"] and work["guide_change"]:
        signs.append("guide alignment repeated track")
    if shift["reference_drift"] and work["camera_change"]:
        signs.append("camera lighting reference drift")
    if shift["isolated_lot"] and work["lot_change"]:
        signs.append("material lot isolated")
    if len(signs) != 1:
        signs.append("conflicting insufficient evidence escalate")
    docs = retrieve(" ".join(signs))
    case = dict(roles=ROLES, chair="Quality lead", options=OPTIONS,
                goal="select a supported inspection follow-up. Escalate if signals conflict or are incomplete.",
                brief=f"Simulated {row['id']}. A heatmap alone cannot establish cause.",
                records={"Vision": vision, "Shift": json.dumps(shift, sort_keys=True),
                         "Work orders": json.dumps(work, sort_keys=True),
                         "Procedures": " ".join(d["id"] + " " + d["text"] for d in docs)})
    return case, docs


def rule(row):
    shift, work = row["shift"], row["work"]
    matches = [i for i, (symptom, event) in enumerate([
        ("repeated_track", "guide_change"), ("reference_drift", "camera_change"),
        ("isolated_lot", "lot_change")]) if shift[symptom] and work[event]]
    return matches[0] if len(matches) == 1 else 3


def review_sources(row, retrieved):
    """Mandatory escalation policy is independent of search ranking and model votes."""
    if rule(row) != 3:
        return retrieved
    required = next(d for d in records()["manual"] if d["id"] == "SIM-90")
    return [required] + [d for d in retrieved if d["id"] != required["id"]]


def summary(alert):
    return "Detector threshold exceeded." if alert else "Below threshold. A faint defect may still be present."


def investigation(result, threshold, line, *, decide=None):
    row = next((r for r in records()["lines"] if r["id"] == line), None)
    if not row:
        raise ValueError("Unknown simulation line")
    peak, x, y = max((value, x, y) for y, values in enumerate(result["heat"])
                     for x, value in enumerate(values))
    alert = result["score"] > threshold
    case, docs = collect(row, summary(alert))
    if decide is not None:
        analysis = decide(case)
    else:
        data = json.loads(ARCHIVE.read_text()) if ARCHIVE.exists() else {}
        analysis = replay(case, data)
    baseline = rule(row)
    reason = ["A repeating track coincides with a guide change.",
              "A reference shift coincides with camera work.",
              "An isolated lot coincides with a material change.",
              "The records lack one unambiguous pair of signals."][baseline]
    return dict(case=case, line=line, shift=row["shift"], work=row["work"], options=OPTIONS, procedures=review_sources(row, docs),
                retrieved_ids=[d["id"] for d in docs],
                rule=baseline, reason=reason, hotspot=dict(row=y+1, column=x+1, distance=peak),
                analysis=analysis, review_required=True, synthetic=True)
