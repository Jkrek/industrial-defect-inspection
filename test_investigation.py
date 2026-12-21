import json
import unittest
from pathlib import Path

from app import create_app
from council import deliberate, fingerprint, replay
from investigation import ARCHIVE, collect, records, rule, summary, review_sources
from run_investigations import CHALLENGES, challenge


class Policy:
    tokens = 0

    def choose(self, role, goal, evidence, options):
        self.tokens += 10
        return 0


class InvestigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = create_app().test_client()

    def test_all_cases(self):
        archive = json.loads(ARCHIVE.read_text())
        for line in records()["lines"]:
            for alert in (True, False):
                case, _ = collect(line, summary(alert))
                saved = replay(case, archive)
                self.assertEqual(len(saved["panel"]["trace"]), 6)
                self.assertEqual(saved["single"]["calls"], 1)
                case["brief"] += " new work order"
                self.assertEqual(replay(case, archive), {})

    def test_no_override_or_data_leak(self):
        for sample in ("good", "scratch", "faint"):
            url = "/inspect?example=" + sample
            original = self.client.post(url).json
            for line in ("L1", "L2", "L3", "L4"):
                report = self.client.post(url + "&line=" + line).json
                self.assertEqual(report["alert"], original["alert"])
                self.assertAlmostEqual(report["score"], original["score"])
                inv = report["investigation"]
                self.assertTrue(inv["review_required"] and inv["synthetic"])
                self.assertNotIn("preview", json.dumps(inv))
                self.assertNotIn("heat", inv)
                self.assertEqual(inv["line"], line)
                self.assertTrue(inv["analysis"])
        self.assertEqual(self.client.post("/inspect?example=good&line=X").status_code, 400)
        with self.client.get("/localPanel.js") as response:
            self.assertEqual(response.status_code, 200)

    def test_conflict_and_citations(self):
        for i, (symptoms, events, expected) in enumerate(CHALLENGES):
            row = challenge(i, symptoms, events)
            self.assertEqual(rule(row), expected)
            _, docs = collect(row, summary(False))
            docs = review_sources(row, docs)
            if expected == 3:
                self.assertEqual(docs[0]["id"], "SIM-90")
            self.assertIn(["SIM-11", "SIM-24", "SIM-32", "SIM-90"][expected], [d["id"] for d in docs])

    def test_invalid_replay_and_call_budget(self):
        case, _ = collect(records()["lines"][0], summary(True))
        panel = deliberate(case, Policy(), True)
        self.assertEqual(panel["tokens"], 100)
        self.assertEqual(panel["calls"], 10)
        panel["choice"] = -1
        self.assertFalse(replay(case, {fingerprint(case): dict(panel=panel, single=panel)}))

    def test_saved_outcomes(self):
        data = json.loads(Path("benchmarks/triage_eval.json").read_text())
        self.assertEqual(len(data),len(CHALLENGES))
        for row, (symptoms, events, expected) in zip(data, CHALLENGES):
            self.assertEqual(row["expected"], expected)
            self.assertEqual(row["baseline"], rule(challenge(0,symptoms,events)))
            for name in ("single", "panel"):
                self.assertIn(row[name]["choice"], range(4))

    def test_all_signal_combinations(self):
        for symptoms in range(8):
            for events in range(8):
                row = challenge(0, format(symptoms, "03b"), format(events, "03b"))
                hits = symptoms & events
                expected = {4:0, 2:1, 1:2}.get(hits, 3)
                self.assertEqual(rule(row), expected)
                _, docs = collect(row, summary(True))
                if expected == 3:
                    self.assertEqual(review_sources(row, docs)[0]["id"], "SIM-90")
