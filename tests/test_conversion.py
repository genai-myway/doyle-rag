"""Opt-in Docling smoke tests. Model artifacts may download on first run."""
from io import BytesIO
import os
import unittest

from rag_service.conversion import convert


@unittest.skipUnless(os.getenv("RAG_TEST_DOCLING") == "1", "Docling smoke tests are opt-in")
class ConversionTests(unittest.TestCase):
    def test_docx(self):
        from docx import Document

        doc = Document()
        doc.add_heading("Invoice", 0)
        doc.add_paragraph("Total 50")
        buf = BytesIO()
        doc.save(buf)
        result = convert("invoice.docx", buf.getvalue())
        self.assertIn("Total 50", str(result.sections))
        self.assertTrue(result.html)
        self.assertTrue(result.structure)

    def test_jpeg_ocr(self):
        from PIL import Image, ImageDraw, ImageFont

        image = Image.new("RGB", (1200, 400), "white")
        ImageDraw.Draw(image).text((60, 100), "Invoice total 50",
                                   font=ImageFont.load_default(size=72), fill="black")
        buf = BytesIO()
        image.save(buf, "JPEG")
        result = convert("invoice.jpeg", buf.getvalue())
        self.assertIn("Invoice", str(result.sections))
