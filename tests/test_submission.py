"""Verify the published results without access to the course image archive."""
import csv
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1] / "assignment1"


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class SubmissionTest(unittest.TestCase):
    def test_ranked_results_agree(self):
        scores, results = read("scores.csv"), read("noisy_labels.csv")
        self.assertEqual(len(scores), 441)
        self.assertEqual(len({row["filename"] for row in scores}), 441)
        self.assertEqual(len({row["annotation_cls"] for row in scores}), 97)
        self.assertEqual(len(results), 50)
        self.assertEqual([row["selected"] for row in scores], ["1"] * 50 + ["0"] * 391)
        self.assertEqual(results, [
            {"filename": row["filename"], "true_label": row["final_label"]}
            for row in scores[:50]
        ])
        gaps = [float(row["gap"]) for row in scores]
        self.assertEqual(gaps, sorted(gaps, reverse=True))

    def test_neighbor_rule(self):
        for row in read("scores.csv"):
            with self.subTest(filename=row["filename"]):
                expected = row["annotation_cls"]
                if row["selected"] == "1":
                    votes = row["neighbor_labels"].split(" | ")
                    self.assertEqual(len(votes), 3)
                    close = float(row["top1_score"]) - float(row["top2_score"]) < 0.02
                    expected = (row["clip_top2"] if close and votes == [row["clip_top2"]] * 3
                                else row["clip_top1"])
                self.assertEqual(row["final_label"], expected)
