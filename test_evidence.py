"""Offline checks for energy accounting and reasoning answer separation."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from progress import thermal
from reasoning import check
from score_reasoning import compare


class Evidence(unittest.TestCase):
    def test_window(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.json"
            path.with_suffix(".csv").write_text(
                "seconds,temp_c,clock_mhz\n0,83,500\n1,72,500\n2,74,500\n3,83,500\n"
            )
            d = {
                "begin": 0.5,
                "stop": 3,
                "window_end": 2.5,
                "status": "complete",
                "power_vram": [[i, 10 * i + 10, 100 + i] for i in range(4)],
                "rows": [
                    {"start": 1, "end": 2, "task": 0, "cache": 0, "ms": 900, "n": 10}
                ],
            }
            path.write_text(json.dumps(d))
            stats = thermal(path)
            self.assertEqual(stats["delivered_tps"], 5)
            self.assertEqual(stats["active_tps"], 10)
            self.assertEqual(stats["device_j_per_token"], 5)
            self.assertEqual(stats["peak_c"], 74)
            self.assertEqual(stats["peak_device_mib"], 102)
            d["power_vram"][1][1] = None
            path.write_text(json.dumps(d))
            self.assertNotIn("device_w", thermal(path))

    def test_answers(self):
        case = ("gsm", "1", "question", "42", 24)
        row = {
            "task": "gsm",
            "id": "1",
            "prompt_sha": hashlib.sha256(b"question").hexdigest(),
            "thought_chars": 20,
            "text": "42",
            "finish": "stop",
            "cache": 0,
        }
        self.assertTrue(check(row, case))
        self.assertFalse(check({**row, "finish": "length"}, case))
        self.assertFalse(check({**row, "text": ""}, case))
        for field, value in [
            ("thought_chars", 0),
            ("text", "<think>42"),
            ("cache", 1),
            ("id", "2"),
        ]:
            with self.assertRaises(ValueError):
                check({**row, field: value}, case)
        diff = compare([{**row, "ok": True}], [{**row, "ok": False, "text": "4"}])
        self.assertEqual(diff["losses"], ["gsm/1"])


if __name__ == "__main__":
    unittest.main()
