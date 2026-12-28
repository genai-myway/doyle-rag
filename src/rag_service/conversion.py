"""Convert source bytes into page-aware text and optional structured exports."""
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import PurePosixPath

SUPPORTED = frozenset({".txt", ".md", ".pdf", ".docx", ".jpg", ".jpeg", ".png"})


@dataclass
class Converted:
    sections: list[tuple[str, dict]]
    html: str | None = None
    structure: dict | None = None


@lru_cache(maxsize=1)
def converter():
    try:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
        from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption
    except ImportError as exc:
        raise RuntimeError("Install ingestion dependencies with uv sync --extra ingestion") from exc
    options = PdfPipelineOptions(do_ocr=True, do_table_structure=True,
                                 ocr_options=RapidOcrOptions(backend="onnxruntime"))
    image_options = PdfPipelineOptions(do_ocr=True, do_table_structure=True,
                                       ocr_options=RapidOcrOptions(backend="onnxruntime", mode="full_page"))
    return DocumentConverter(format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=options),
        InputFormat.IMAGE: ImageFormatOption(pipeline_options=image_options),
    })


def convert(source: str, data: bytes) -> Converted:
    name = PurePosixPath(source).name
    suffix = PurePosixPath(name).suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"Unsupported file extension: {suffix}")
    if suffix in {".txt", ".md"}:
        return Converted([(data.decode("utf-8-sig"), {})])

    document_converter = converter()
    from docling.datamodel.base_models import ConversionStatus, DocumentStream
    result = document_converter.convert(DocumentStream(name=name, stream=BytesIO(data)))
    if result.status != ConversionStatus.SUCCESS:
        raise ValueError(f"Docling did not fully convert {name}: {result.status}")
    doc = result.document
    pages = sorted(doc.pages)
    sections = [(doc.export_to_markdown(page_no=p, traverse_pictures=True), {"page": p})
                for p in pages] if pages else [(doc.export_to_markdown(traverse_pictures=True), {})]
    return Converted(sections, doc.export_to_html(), doc.export_to_dict())
