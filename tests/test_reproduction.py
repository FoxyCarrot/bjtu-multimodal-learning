"""Check the two reproduction tools without downloading data or model weights."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from assignment2.compare import check_inputs
from library.index import connect

ROOT = Path(__file__).resolve().parents[1]


class ReproductionTest(unittest.TestCase):
    def test_verify_allows_reordering_but_rejects_wrong_or_duplicate_rows(self):
        folder = ROOT / "assignment1"
        with (folder / "noisy_labels.csv").open(encoding="utf8", newline="") as f:
            header, *rows = csv.reader(f)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "test.csv"
            for expected, records in (
                (0, rows[::-1]),
                (1, rows[:-1]),
                (1, [[rows[0][0], "other"], *rows[1:]]),
                (2, [*rows, rows[0]]),
            ):
                with self.subTest(expected=expected, count=len(records)):
                    with output.open("w", encoding="utf8", newline="") as f:
                        csv.writer(f).writerows([header, *records])
                    proc = subprocess.run([sys.executable, folder / "verify.py", output],
                                          capture_output=True)
                    self.assertEqual(proc.returncode, expected, proc.stderr)

    def test_paper_manifest(self):
        with (ROOT / "assignment2/papers.csv").open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 50)
        self.assertEqual(len({r["pdf_url"] for r in rows}), 50)
        self.assertEqual(sum(int(r["pages"]) for r in rows), 1672)

    def test_compare_rejects_mixed_or_outdated_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            db = connect(root / "index.sqlite3")
            try:
                paper = root / "a.pdf"
                paper.write_bytes(b"document")
                db.execute("INSERT INTO files VALUES (?,?,?,?)",
                           (str(paper), "paper", 8, paper.stat().st_mtime_ns))
                with self.assertRaisesRegex(ValueError, "index_images"):
                    check_inputs(db, root)
                extra = root / "b.pdf"
                extra.touch()
                with self.assertRaisesRegex(ValueError, "index_papers"):
                    check_inputs(db, root)
                paper.write_bytes(b"new")
                with self.assertRaisesRegex(ValueError, "已更改"):
                    check_inputs(db, root)
            finally:
                db.close()
