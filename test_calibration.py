import unittest
from unittest.mock import patch

import numpy as np

from app import create_app
from calibration import cutoff, operating_point, study


class CalibrationTests(unittest.TestCase):
    def test_rank_and_ties(self):
        self.assertEqual(cutoff(range(19), "conformal"), 18)
        self.assertEqual(cutoff(range(20), "conformal"), 19)
        self.assertEqual(cutoff(range(100), "conformal"), 95)
        result = operating_point([1, 1, 2], ["good", "dent", "dent"], 1)
        self.assertEqual(result["false_alarms"], 0)
        self.assertEqual(result["by_defect"]["dent"], {"missed": 1, "total": 2})

    def test_invalid_inputs(self):
        for scores in ([], [np.nan], [np.inf], range(18)):
            with self.assertRaises(ValueError):
                cutoff(scores, "conformal")
        for alpha in (0, 1, -1, np.nan):
            with self.assertRaises(ValueError):
                cutoff(range(20), alpha=alpha)
        with self.assertRaises(ValueError):
            cutoff(range(20), "unknown")

    def test_exhaustive_leave_one_out(self):
        for n in (20, 21, 100, 101):
            scores = np.arange(n)
            alerts = [x > cutoff(np.delete(scores, x), "conformal") for x in scores]
            self.assertEqual(sum(alerts), n // 20)

    def test_fixed_bank_sensitivity(self):
        labels = ["good", "scratch", "chip"]
        result = study(range(120), [3, 33, 103], labels, repeats=10)
        self.assertEqual(result, study(range(120), [3, 33, 103], labels, repeats=10))
        point = result["policies"]["conformal_100"]["fixed"]
        self.assertEqual(point["missed"], 1)
        self.assertEqual(point["by_defect"]["scratch"]["missed"], 1)
        changed = study(range(120), [500, 501, 502], labels, repeats=10)
        self.assertEqual(point["threshold"], changed["policies"]["conformal_100"]["fixed"]["threshold"])

    @patch.dict("os.environ", {"CALIBRATION": "conformal"})
    def test_service(self):
        client = create_app().test_client()
        row = client.post("/inspect?example=scratch").get_json()
        self.assertEqual(row["calibration"], "conformal")
        self.assertEqual(row["normal_count"], 20)
        self.assertEqual(row["alert"], row["score"] > row["threshold"])
