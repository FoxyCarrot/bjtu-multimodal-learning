"""Small, offline checks for retrieval metrics, data matching and vocabulary."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from assignment2.evaluate import CLASSES, paper_id_map, read_csv, read_labels
from assignment2.metrics import summarize
from check_results import ROOT, check_labels, check_search
from library.ranking import keywords, TERMS


class EvaluationTest(unittest.TestCase):
    def test_metrics_use_first_relevant_rank(self):
        rows = [{"k": k} for k in ("1", "5", "6")]
        first, five, mrr = summarize(rows, "k")
        self.assertEqual((first, five), (1, 2))
        self.assertAlmostEqual(mrr, (1 + 1/5 + 1/6) / 3)
        for invalid in ([], [{"k": 0}]):
            with self.assertRaises(ValueError):
                summarize(invalid, "k")

    def test_long_phrases_and_original_vocabulary(self):
        self.assertEqual(keywords("自编码器"), ["autoencoder"])
        self.assertEqual(keywords("自编码器", TERMS), ["encoder"])
        self.assertEqual(keywords("图像分割"), ["segmentation"])
        self.assertCountEqual(keywords("最大熵离策略"), ["maximum entropy", "off-policy"])

    def test_title_or_versioned_id(self):
        manifest = read_csv(ROOT / "assignment2/papers.csv")
        names = [r["pdf_url"].split("/")[-1] + r["version"] + ".pdf" for r in manifest]
        names[0] = manifest[0]["title"] + ".pdf"
        self.assertEqual(paper_id_map(names)["1512.03385"], names[0])
        with self.assertRaises(ValueError):
            paper_id_map(names + [names[0]])

    def test_only_score_matched_images(self):
        self.assertEqual(len(CLASSES), 80)
        names = [str(i).zfill(12) for i in range(126)]
        images = names + ["000000000250", "000000000508"]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "coco128.zip"
            with ZipFile(archive, "w") as z:
                for name in names + ["000000000656", "000000000659"]:
                    file = root / (name + ".txt")
                    file.write_text("24 0.5 0.3 0.2 0.2\n" * 2, encoding="utf8")
                    z.write(file, "coco128/labels/train2017/" + file.name)
            expected = {name: {24} for name in names}
            self.assertEqual(read_labels(archive, images), expected)
            self.assertEqual(read_labels(root, images), expected)
            (root / (names[0] + ".txt")).unlink()
            with self.assertRaises(ValueError):
                read_labels(root, images)

    def test_published_tables(self):
        out = io.StringIO()
        with redirect_stdout(out):
            check_labels()
            check_search()
        report = out.getvalue()
        for value in ("0.068372", "17/18", "7/12", "67/71"):
            self.assertIn(value, report)
