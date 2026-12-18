"""Integration checks using the local notebook artifacts, without any downloads."""
import io
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from services.catalog import catalog, split
from services.retrieval import (BACKBONES, CLASSIC, CUSTOM, FUSION, Query, available,
                                embedding, search)
from views.evaluation import evaluate


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = catalog()
        cls.item = cls.db.by_id[3493]
        cls.query = Query(cls.item.path.read_bytes(), cls.item.row)

    def test_catalog(self):
        db = self.db
        self.assertEqual((len(db.rows), len(db.categories)), (3665, 37))
        self.assertFalse(any(".ipynb_checkpoints" in str(item.path) for item in db.by_id.values()))
        self.assertTrue(all(item.path.exists() for item in db.by_id.values()))
        train, test = split()
        self.assertEqual((len(train), len(test)), (2932, 368))
        self.assertFalse(set(train) & set(test))

    def test_gallery_indices(self):
        self.assertEqual(set(available()), set(BACKBONES))
        for method in BACKBONES:
            with self.subTest(method=method):
                e = embedding(method)
                results = search(self.query, method, 15)
                self.assertEqual(results.method, method)
                self.assertEqual(len(results.matches), 15)
                for match in results.matches:
                    self.assertNotEqual(match.item.digest, self.query.digest)
                    self.assertAlmostEqual(match.score, e[self.query.row] @ e[match.item.row], places=5)

    def test_classic(self):
        for method in CLASSIC:
            with self.subTest(method=method):
                result = search(self.query, method, 3, {"HSV": 1, "GLCM": 2, "LBP": 4, "HOG": 3})
                self.assertEqual(len(result.matches), 3)
                self.assertIn("hog_map", result.visuals)
                for match in result.matches:
                    self.assertAlmostEqual(match.score, sum(match.contributions.values()), places=5)
        with self.assertRaises(ValueError):
            search(self.query, CUSTOM, 3, {"HSV": 0})

    def test_upload_cpu(self):
        upload = Query(self.query.raw)
        result = search(upload, "ft", 5, device="cpu")
        self.assertFalse(result.warning)
        self.assertIn("CPU", result.source)
        self.assertEqual(result.matches[0].item.row, search(self.query, "ft", 5).matches[0].item.row)

    def test_formats_and_missing_encoder(self):
        with self.assertRaises(OSError):
            Query(b"not an image")
        with Image.open(io.BytesIO(self.query.raw)) as img:
            for fmt in ["JPEG", "PNG", "WEBP"]:
                buf = io.BytesIO()
                img.resize((200, 200)).save(buf, fmt)
                upload = Query(buf.getvalue())
        with patch("services.retrieval.encoder", side_effect=RuntimeError("missing")):
            with self.assertLogs("services.retrieval", "ERROR"):
                fallback = search(upload, "ft", 3)
        self.assertEqual(fallback.method, FUSION)
        self.assertTrue(fallback.warning)

    def test_evaluation(self):
        rows, details = evaluate()
        self.assertEqual(len(rows), 5)
        for row in rows:
            matrix = details[row["Metode"]][1]
            self.assertEqual(matrix.sum(), len(split()[1]))
            self.assertAlmostEqual(row["P@1"], np.trace(matrix)/matrix.sum()*100, places=2)