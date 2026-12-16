"""Real PDF I/O and CLI with only the model endpoint simulated."""
from __future__ import annotations

import base64
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pipeline
from converter.dependencies import fitz, Image
from embed_images import Embedder


@unittest.skipUnless(isinstance(fitz, ModuleType) and isinstance(Image, ModuleType),
                     "Install requirements.txt for PDF integration tests")
class PDFIntegration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pdf = self.root / "sample.pdf"
        self.output = self.root / "out"
        image = io.BytesIO()
        Image.new("RGB", (100, 100), "blue").save(image, format="PNG")
        with fitz.open() as doc:
            page = doc.new_page()
            page.insert_text((100, 100), "Alpha")
            page.insert_image(fitz.Rect(100, 120, 200, 220), stream=image.getvalue())
            page = doc.new_page()
            page.insert_text((100, 100), "Beta")
            for x in (100, 140, 180):
                page.draw_rect(fitz.Rect(x, 120, x + 40, 200))
            doc.save(self.pdf)
        self.folder = pipeline.document_directory(self.output, self.pdf)
        self.calls = []

    def respond(self, model, messages, **kwargs):
        prompt, image = messages[-1]["content"]
        data = base64.b64decode(image["image_url"]["url"].split(",")[1])
        with Image.open(io.BytesIO(data)) as png:
            self.assertLessEqual(max(png.size), 512)
            png.verify()
        self.calls.append(model)
        text = "Alpha" if "Alpha" in prompt["text"] else "Beta"
        if model == "wrong":
            text = "Gamma"
        choice = SimpleNamespace(message=SimpleNamespace(content=text),
                                 finish_reason="length" if model == "short" else "stop")
        return SimpleNamespace(choices=[choice])

    def invoke(self, *args):
        argv = ["pipeline.py", str(self.pdf), "-o", str(self.output), "--workers", "1",
                "--max-dim", "512", "--model", "good", *args]
        with patch.object(sys, "argv", argv), patch("pipeline.OpenAI") as factory, \
                patch("pipeline.resolve_active_lm_studio_url", return_value="http://localhost"), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            factory.return_value.models.list.return_value.data = [SimpleNamespace(id="good")]
            factory.return_value.chat.completions.create.side_effect = self.respond
            return pipeline.main()

    def test_convert_embed_and_resume_without_inference(self):
        self.assertEqual(self.invoke("--embed-images"), 0)
        md = self.folder / "sample_estratto.md"
        embedded = md.with_suffix(".embedded.md")
        self.assertEqual(pipeline.get_processed_pages(md), {1, 2})
        self.assertEqual(embedded.read_text().count("data:image/png;base64,"), 2)
        self.assertEqual(md.read_text().count("](images/"), 2)
        embedded.unlink()
        self.assertEqual(self.invoke("--embed-images"), 0)
        self.assertTrue(embedded.exists())
        self.assertEqual(self.calls, ["good", "good"])

    def test_benchmark_isolated_scores_and_failures(self):
        refs = self.root / "refs"
        refs.mkdir()
        (refs / "1.md").write_text("Alpha")
        (refs / "2.md").write_text("Beta")
        self.assertEqual(self.invoke("--reference-dir", str(refs), "--benchmark",
                                     "good", "wrong", "short"), 1)
        report = json.loads(next(self.output.rglob("report.json")).read_text())
        good, wrong, short = report["models"]
        self.assertEqual(good["mean_similarity"], 1)
        self.assertEqual(wrong["mean_similarity"], 0)
        self.assertGreater(good["pages_per_minute"], 0)
        self.assertEqual(short["failed"], 2)
        self.assertIsNone(short["mean_similarity"])
        self.assertFalse(self.folder.exists())
        self.assertEqual(self.invoke("--benchmark", "good"), 0)
        self.assertEqual(len(list(self.output.rglob("report.json"))), 2)

    def test_missing_reference_stops_before_inference(self):
        with self.assertRaises(SystemExit) as exc:
            self.invoke("--benchmark", "good", "--reference-dir", str(self.root))
        self.assertEqual(exc.exception.code, 2)
        self.assertFalse(self.calls)

    def test_generated_links_cannot_embed_external_files(self):
        images = self.root / "images"
        images.mkdir()
        (images / "pag_1_fig_1.png").symlink_to(self.pdf)
        emb = Embedder(self.root, images, 0, 0, restricted=True)
        text = "![a](images/pag_1_fig_1.png) ![b](../sample.pdf) ![c](https://example.org/a)"
        self.assertEqual(emb.run(text), text)
        self.assertEqual(len(emb.missing), 2)
