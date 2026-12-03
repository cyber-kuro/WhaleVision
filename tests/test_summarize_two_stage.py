"""Check aggregation against the committed experiment artifacts."""
import json
import tempfile
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'evaluation'))
from summarize_two_stage import DEFAULT_DIR, summarize_results


class TestTwoStageSummary(unittest.TestCase):
    def test_committed_results(self):
        totals = summarize_results(DEFAULT_DIR)
        expected = {"head_only": [(212, 16), (209, 25), (218, 27)],
                    "fine_tuned": [(226, 14), (222, 14), (229, 11)]}
        for stage, rows in expected.items():
            for seed, (whales, alarms) in zip((42, 0, 1), rows):
                self.assertEqual(totals[stage][seed],
                                 {"whales_found": whales, "false_alarms": alarms})

    def test_missing_fold_is_not_silently_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                summarize_results(Path(directory))

    def test_mismatched_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fold0_seed42.json"
            path.write_text(json.dumps({"fold": 1, "seed": 42}), encoding="utf-8")
            with self.assertRaises(ValueError):
                summarize_results(Path(directory))

