"""Deterministic document context for indexing and ranking."""
from pathlib import Path
import re

METADATA_VERSION = 1

# Infer broad categories from filenames only. Unknown names remain generic.
_TYPES = (
    ("loan", r"\bloan\b", "loan financing repayment"),
    ("insurance", r"\b(insurance|policy|policies)\b", "insurance policy coverage premium"),
    ("invoice", r"\b(invoice|bill|receipt)\b", "invoice bill receipt purchase"),
    ("resume", r"\b(resume|résumé|cv)\b", "resume curriculum vitae employment experience"),
)


def readable_title(filename: str) -> str:
    stem = Path(filename).stem
    stem = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", stem)
    stem = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", stem)
    return re.sub(r"[_\-]+", " ", stem).strip()


def enrich_metadata(metadata: dict) -> dict:
    result = dict(metadata)
    filename = str(result.get("filename") or Path(str(result.get("source", "document"))).name)
    title = readable_title(filename) or filename
    kind, terms = "document", ""
    for name, pattern, aliases in _TYPES:
        if re.search(pattern, title, re.IGNORECASE):
            kind, terms = name, aliases
            break
    headings = []
    for level in range(1, 7):
        value = result.get(f"heading_{level}")
        if isinstance(value, str) and value.strip():
            headings.append(value.strip()[:200])
    context = [f"Document: {title}", f"Type: {kind}"]
    if terms:
        context.append(f"Related terms: {terms}")
    if headings:
        context.append("Section: " + " > ".join(headings))
    result.update(filename=filename, document_title=title, document_type=kind,
                  document_context="\n".join(context), document_metadata_version=METADATA_VERSION)
    return result


def contextual_text(text: str, metadata: dict) -> str:
    context = metadata.get("document_context") or enrich_metadata(metadata)["document_context"]
    return f"{context}\n\n{text}"
