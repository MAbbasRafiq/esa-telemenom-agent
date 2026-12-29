"""Knowledge-base documents: text extraction and chunking.

Two places hold documents:
  knowledge/docs/     built-in documents shipped with the project
  data/kb_uploads/    documents uploaded from the Knowledge Base page

Supported: .md, .txt, and .pdf (PDF needs `pip install pypdf`).
Each chunk records its document title and section (Markdown heading) or page
(PDF), so the assistant can say where an answer came from.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
BUILTIN_DIR = ROOT / "knowledge" / "docs"
UPLOAD_DIR = ROOT / "data" / "kb_uploads"
EXTENSIONS = (".md", ".txt", ".pdf")

CHUNK_CHARS = 900       # target chunk size; MiniLM reads ~256 tokens
OVERLAP_CHARS = 150     # tail of the previous chunk carried into the next


class DocumentError(ValueError):
    """A document that cannot be read (shown to the user as-is)."""


@dataclass
class DocInfo:
    name: str           # file name
    title: str          # first heading / first line, else the file name
    kind: str           # builtin | uploaded
    path: Path
    size: int
    modified: float


def pdf_supported() -> bool:
    try:
        import pypdf  # noqa: F401
    except ImportError:
        return False
    return True


def _title_from(path: Path, text: str) -> str:
    for line in text.splitlines():
        line = line.strip().lstrip("#").strip()
        if line:
            return line[:120]
    return path.stem.replace("_", " ")


def read_pages(path: Path) -> List[Tuple[Optional[int], str]]:
    """[(page number or None, text)] for one document."""
    suffix = path.suffix.lower()
    if suffix in (".md", ".txt"):
        try:
            return [(None, path.read_text(encoding="utf-8"))]
        except UnicodeDecodeError as exc:
            raise DocumentError(f"{path.name} is not UTF-8 text.") from exc
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise DocumentError("PDF support needs the pypdf package (pip install pypdf).") from exc
        try:
            reader = PdfReader(str(path))
            pages = [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
        except Exception as exc:  # malformed / encrypted PDFs
            raise DocumentError(f"Could not read {path.name}: {exc}") from exc
        if not any(t.strip() for _, t in pages):
            raise DocumentError(f"{path.name} has no extractable text (scanned images?).")
        return pages
    raise DocumentError(f"Unsupported file type {suffix}; use {', '.join(EXTENSIONS)}.")


def _sections(text: str, markdown: bool) -> Iterable[Tuple[str, str]]:
    """Split into (heading, body) by Markdown headings; plain text is one section."""
    if not markdown:
        yield "", text
        return
    heading, buf = "", []
    for line in text.splitlines():
        m = re.match(r"^#{1,4}\s+(.*)", line)
        if m:
            if "".join(buf).strip():
                yield heading, "\n".join(buf)
            heading, buf = m.group(1).strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        yield heading, "\n".join(buf)


def _pack(paragraphs: List[str]) -> List[str]:
    """Merge paragraphs into ~CHUNK_CHARS pieces with a small overlap."""
    out: List[str] = []
    cur = ""
    for p in paragraphs:
        while len(p) > CHUNK_CHARS * 1.5:          # one huge paragraph: hard split
            head, p = p[:CHUNK_CHARS], p[CHUNK_CHARS - OVERLAP_CHARS:]
            if cur:
                out.append(cur)
                cur = ""
            out.append(head)
        if cur and len(cur) + len(p) + 2 > CHUNK_CHARS:
            out.append(cur)
            tail = cur[-OVERLAP_CHARS:]
            cur = (tail[tail.find(" ") + 1:] if " " in tail else tail) + "\n\n" + p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur.strip():
        out.append(cur)
    return out


def chunk_document(doc: DocInfo) -> List[dict]:
    """Chunks with source = document title, plus section or page."""
    chunks: List[dict] = []
    markdown = doc.path.suffix.lower() == ".md"
    for page, text in read_pages(doc.path):
        text = re.sub(r"[ \t]+\n", "\n", text)
        for heading, body in _sections(text, markdown):
            paragraphs = [re.sub(r"\s*\n\s*", " ", p).strip() for p in re.split(r"\n\s*\n", body)]
            paragraphs = [p for p in paragraphs if len(p) > 1]
            for piece in _pack(paragraphs):
                where = f"page {page}" if page else (f"section \"{heading}\"" if heading else "")
                prefix = f"{doc.title}" + (f" — {heading}" if heading else "")
                chunks.append({
                    "source": doc.title,
                    "file": doc.name,
                    "where": where,
                    "kind": doc.kind,
                    "id": f"{doc.path.stem}_{len(chunks)}",
                    "text": f"{prefix}: {piece}",
                })
    return chunks


def list_documents() -> List[DocInfo]:
    """Built-in documents first, then uploads, each by name."""
    out: List[DocInfo] = []
    for kind, folder in (("builtin", BUILTIN_DIR), ("uploaded", UPLOAD_DIR)):
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in EXTENSIONS or not path.is_file() or path.name.startswith("."):
                continue
            try:
                title = _title_from(path, path.read_text(encoding="utf-8")[:2000]) \
                    if path.suffix.lower() != ".pdf" else path.stem.replace("_", " ")
            except UnicodeDecodeError:
                title = path.stem
            st = path.stat()
            out.append(DocInfo(path.name, title, kind, path, st.st_size, st.st_mtime))
    return out


def safe_name(filename: str) -> str:
    """Upload file name reduced to [A-Za-z0-9._-], keeping a supported extension."""
    base = Path(filename or "").name
    stem, suffix = Path(base).stem, Path(base).suffix.lower()
    if suffix not in EXTENSIONS:
        raise DocumentError(f"Unsupported file type {suffix or '(none)'}; use {', '.join(EXTENSIONS)}.")
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._") or "document"
    return f"{stem[:80]}{suffix}"
