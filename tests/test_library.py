"""Model-free regression tests. All writes are inside a temporary directory."""
import json
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
import numpy as np
import pymupdf

from library.index import connect, index, save, search, pdf_pages, stats
from library.organize import organize, parse_topics
from main import parser, run


class LibraryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.con = connect(self.root / "test.sqlite3")
        self.addCleanup(self.con.close)
        self.paper = self.root / "new.pdf"
        with pymupdf.open() as doc:
            doc.new_page().insert_text((60, 60), "Abstract: Image classification.")
            doc.new_page().insert_text((60, 60), "We compare several neural networks.")
            doc.save(self.paper)

    def seed(self):
        save(self.con, self.paper, "paper", list(pdf_pages(self.paper)),
             np.eye(2), self.paper.stat())

    def test_incremental_and_delete(self):
        self.seed()
        self.assertEqual(index(self.con, self.root, "paper")["unchanged"], 1)
        self.paper.unlink()
        self.assertEqual(index(self.con, self.root, "paper")["removed"], 1)
        self.assertEqual(self.con.execute("select count(*) from parts").fetchone()[0], 0)

    @patch("library.ranking.embed_text", return_value=np.array([[0., 1.]]))
    def test_one_best_page_per_pdf_and_stale_file(self, _):
        self.seed()
        hits = search(self.con, "paper", "networks", 5)
        self.assertEqual([r["page"] for r in hits], [2])
        self.paper.write_bytes(b"changed")
        self.assertFalse(search(self.con, "paper", "networks", 5))

    @patch("library.organize.embed_text", side_effect=lambda x, **kw: np.ones((len(x), 2)))
    def test_preview_collision_move_and_rerun(self, _):
        self.seed()
        target = self.root / "CV"
        target.mkdir()
        old = target / "new.pdf"
        old.write_bytes(self.paper.read_bytes())
        self.con.execute("INSERT INTO files VALUES(?,?,?,?)",
                         (str(old), "paper", old.stat().st_size, old.stat().st_mtime_ns))
        preview = organize(self.con, self.root, "CV", dry_run=True)
        self.assertTrue(self.paper.exists())
        actual = organize(self.con, self.root, "CV")
        self.assertEqual(preview[0]["target"], actual[0]["target"])
        dest = target / "new (1).pdf"
        self.assertTrue(dest.is_file() and old.exists() and not self.paper.exists())
        self.assertEqual(self.con.execute("SELECT DISTINCT path FROM parts").fetchall(), [(str(dest),)])
        self.assertEqual(organize(self.con, self.root, "CV"), [])
        self.assertEqual(organize(self.con, dest, "CV", single=True), [])

    def test_invalid_topics(self):
        self.assertEqual(parse_topics("CV， NLP, CV"), ["CV", "NLP"])
        for bad in ("../x", "CV,..", " , ", "/tmp", "CV\\x"):
            with self.assertRaises(ValueError):
                parse_topics(bad)

    def test_damaged_image_and_pdf(self):
        (self.root / "bad.jpg").write_bytes(b"bad")
        self.paper.write_bytes(b"bad")
        for kind in ("image", "paper"):
            self.assertEqual(index(self.con, self.root, kind)["failed"], 1)

    @patch("library.ranking.embed_text", return_value=np.array([[1., 0.]]))
    def test_json_and_html_escaping(self, _):
        self.seed()
        dest = self.root / "out.html"
        cfg = parser().parse_args(["search_paper", "<script>bad</script>", "--files-only",
                                   "--json", "--html", str(dest)])
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(run(cfg, self.con), 0)
        self.assertEqual(json.loads(out.getvalue()), [str(self.paper)])
        self.assertIn("&lt;script&gt;", dest.read_text(encoding="utf8"))
        self.assertIn("new.pdf#page=1", dest.read_text(encoding="utf8"))

    @patch("library.ranking.embed_text", return_value=np.array([[0., 1.]]))
    def test_legacy_index_upgrades_without_reencoding(self, _):
        old = self.root / "legacy.sqlite3"
        with sqlite3.connect(old) as legacy:
            legacy.execute("CREATE TABLE parts(path TEXT,page INTEGER,body TEXT,vec BLOB)")
            vector = np.array([0., 1.], dtype="<f4").tobytes()
            legacy.execute("INSERT INTO parts VALUES(?,?,?,?)",
                           (str(self.paper), 1, "Object Detection", vector))
        legacy.close()
        con = connect(old)
        self.addCleanup(con.close)
        meta = self.paper.stat()
        con.execute("INSERT INTO files VALUES(?,?,?,?)",
                    (str(self.paper), "paper", meta.st_size, meta.st_mtime_ns))
        self.assertEqual(con.execute("SELECT folded,vec FROM parts").fetchone(),
                         ("object detection", vector))
        self.assertEqual(search(con, "paper", "目标检测", 1)[0]["score"], 1.02167)

    @patch("library.index.SEARCH_BATCH", 1)
    @patch("library.ranking.embed_text", return_value=np.array([[0., 1.]]))
    def test_first_passage_prior_crosses_batch_boundary(self, _):
        self.seed()
        hit, = search(self.con, "paper", "x", 10)
        self.assertEqual((hit["page"], hit["score"]), (2, 0.8))

    def test_stats_without_model(self):
        self.seed()
        self.assertEqual(stats(self.con), {"papers": 1, "pages": 2, "chunks": 2, "images": 0})
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(run(parser().parse_args(["stats", "--json"]), self.con), 0)
        self.assertEqual(json.loads(out.getvalue()), stats(self.con))

    @patch("library.ranking.embed_text", return_value=np.array([[0., 1.]]))
    def test_multiple_queries_keep_order(self, _):
        self.seed()
        args = parser().parse_args(["search_paper", "first", "second", "--json", "--files-only"])
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(run(args, self.con), 0)
        self.assertEqual(json.loads(out.getvalue()),
                         [{"query": q, "results": [str(self.paper)]} for q in ("first", "second")])

    def test_multiple_queries_do_not_overwrite_report(self):
        path = self.root / "out.html"
        path.write_text("original", encoding="utf8")
        args = parser().parse_args(["search_image", "a", "b", "--html", str(path)])
        with self.assertRaises(ValueError):
            run(args, self.con)
        self.assertEqual(path.read_text(encoding="utf8"), "original")

    def test_topic_symlink(self):
        try:
            (self.root / "CV").symlink_to(self.root, target_is_directory=True)
        except OSError:
            self.skipTest("No symlink support")
        with self.assertRaises(ValueError):
            organize(self.con, self.root, "CV")
        self.assertTrue(self.paper.is_file())


if __name__ == "__main__":
    unittest.main()
