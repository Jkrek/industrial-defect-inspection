import io
import tempfile
import unittest
from pathlib import Path

from app import create_app
from inspection import Inspector, benchmark, dataset, sample


class InspectionTests(unittest.TestCase):
    def test_split_and_baseline(self):
        a, b, test = dataset()
        result = benchmark(Inspector(a, b), test)
        self.assertGreater(result["score_auc"], .95)
        self.assertGreater(result["score_auc"], result["pixel_auc"])

    def test_mvtec_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            for folder, count in [("train/good", 10), ("test/good", 1), ("test/crack", 1)]:
                path = Path(tmp) / folder
                path.mkdir(parents=True)
                for i in range(count):
                    sample(i, folder.endswith("crack")).save(path / f"{i}.png")
            a, b, test = dataset(tmp)
            self.assertEqual((len(a), len(b), len(test)), (8, 2, 2))
            self.assertEqual(sum(y for _, y in test), 1)

    def test_api(self):
        client = create_app().test_client()
        self.assertEqual(client.post("/inspect", data=b"bad").status_code, 400)
        buf = io.BytesIO()
        sample(83, True).save(buf, "PNG")
        row = client.post("/inspect", data=buf.getvalue()).get_json()
        self.assertEqual(len(row["heat"]), 16)
        self.assertEqual(client.get("/metrics").get_json()["count"], 1)
        with client.get("/") as response:
            self.assertEqual(response.status_code, 200)
        for case, expected in [("good", False), ("scratch", True), ("faint", False)]:
            self.assertEqual(client.post("/inspect?example=" + case).json["alert"], expected)
        self.assertTrue(client.get("/ready").json["ready"])
        metrics = client.get("/prometheus").text
        self.assertIn("inspection_seconds_count 4.0", metrics)
        self.assertIn('inspection_decisions_total{result="review"}', metrics)
