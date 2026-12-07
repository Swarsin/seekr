"""Text extraction for documents, notebooks and lightweight markup formats."""

from __future__ import annotations

import importlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, BinaryIO

from .extract import ExtractionError, ExtractionResult, _read_text, os_open_path
from .models import ExtractedUnit

__all__ = [
    "OcrError",
    "OcrProbe",
    "RapidOcr",
    "TesseractOcr",
    "available_ocr_backends",
    "extract_docx",
    "extract_html",
    "extract_latex",
    "extract_notebook",
    "extract_org",
    "extract_pptx",
    "load_ocr_backend",
    "probe_ocr_backend",
    "resolve_ocr_backend",
]

_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_HEADING_STYLE_RE = re.compile(r"^heading\s+(\d+)$")
_NOTEBOOK_CELL_TYPES = frozenset({"markdown", "code", "raw"})

_BASE_OFFICE_ERRORS: tuple[type[BaseException], ...] = (
    OSError,
    EOFError,
    KeyError,
    ValueError,
    TypeError,
    IndexError,
    AttributeError,
    LookupError,
    RuntimeError,
    UnicodeError,
    zipfile.BadZipFile,
    zipfile.LargeZipFile,
    zlib.error,
    ET.ParseError,
)


_DOCX_EXCEPTION_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("docx.exceptions", ("PythonDocxError",)),
    ("docx.opc.exceptions", ("OpcError",)),
    ("docx.oxml.exceptions", ("XmlchemyError",)),
    (
        "docx.image.exceptions",
        (
            "InvalidImageStreamError",
            "UnexpectedEndOfFileError",
            "UnrecognizedImageError",
        ),
    ),
    ("lxml.etree", ("LxmlError",)),
)
_PPTX_EXCEPTION_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("pptx.exc", ("PythonPptxError",)),
    ("pptx.exceptions", ("PythonPptxError",)),
    ("lxml.etree", ("LxmlError",)),
)


def _load_package(module_name: str, package_name: str, label: str) -> Any:
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise ExtractionError(
            f"{package_name} is required to extract {label} files"
        ) from exc


def _load_docx_types() -> tuple[type[Any], type[Any]]:
    try:
        paragraph_mod = importlib.import_module("docx.text.paragraph")
        table_mod = importlib.import_module("docx.table")
        return paragraph_mod.Paragraph, table_mod.Table
    except (ImportError, AttributeError) as exc:
        raise ExtractionError("python-docx is required to extract Word files") from exc


def _resolve_exception_types(
    root_module: Any,
    specs: tuple[tuple[str, tuple[str, ...]], ...],
) -> tuple[type[BaseException], ...]:
    resolved: list[type[BaseException]] = list(_BASE_OFFICE_ERRORS)
    seen: set[type[BaseException]] = set(resolved)
    prefix = f"{root_module.__name__}."
    for module_name, attr_names in specs:
        target: Any = None
        try:
            target = importlib.import_module(module_name)
        except ImportError:
            if module_name.startswith(prefix):
                cur: Any = root_module
                for part in module_name[len(prefix) :].split("."):
                    cur = getattr(cur, part, None)
                    if cur is None:
                        break
                target = cur
        if target is None:
            continue
        for attr_name in attr_names:
            candidate = getattr(target, attr_name, None)
            if (
                isinstance(candidate, type)
                and issubclass(candidate, BaseException)
                and candidate not in seen
            ):
                seen.add(candidate)
                resolved.append(candidate)
    return tuple(resolved)


def _reject_ole2_header(handle: BinaryIO, source: Path) -> None:
    head = handle.read(len(_OLE2_MAGIC))
    if head == _OLE2_MAGIC:
        raise ExtractionError(
            f"password-protected or binary OLE2 Office document cannot be read: {source}"
        )
    handle.seek(0)


def _clean_inline(text: str) -> str:
    return " ".join(text.split())


def _docx_heading_level(style_name: str) -> int | None:
    normalised = style_name.strip().lower()
    if normalised == "title":
        return 1
    match = _HEADING_STYLE_RE.fullmatch(normalised)
    if match is None:
        return None
    level = int(match.group(1))
    return min(level, 6) if level >= 1 else None


def _format_table_rows(table: Any) -> list[str]:
    rows: list[str] = []
    for row in table.rows:
        cells: list[str] = []
        seen_tcs: set[int] = set()
        for cell in row.cells:
            tc = getattr(cell, "_tc", None)
            if tc is not None:
                tc_id = id(tc)
                if tc_id in seen_tcs:
                    continue
                seen_tcs.add(tc_id)
            cleaned = _clean_inline(cell.text or "")
            if cleaned:
                cells.append(cleaned)
        if cells:
            rows.append(" | ".join(cells))
    return rows


def _format_docx_paragraph(paragraph: Any) -> str:
    text = _clean_inline(paragraph.text or "")
    if not text:
        return ""
    style = getattr(paragraph, "style", None)
    style_name = getattr(style, "name", None) or ""
    level = _docx_heading_level(str(style_name))
    if level is not None:
        return f"{'#' * level} {text}"
    return text


def extract_docx(path: Path) -> ExtractionResult:
    """Extract Markdown-shaped text from a ``.docx`` Word document."""
    source = Path(path)
    docx_mod = _load_package("docx", "python-docx", "Word")
    paragraph_cls, table_cls = _load_docx_types()
    error_types = _resolve_exception_types(docx_mod, _DOCX_EXCEPTION_SPECS)

    lines: list[str] = []
    try:
        with os_open_path(source).open("rb") as handle:
            _reject_ole2_header(handle, source)
            document = docx_mod.Document(handle)
            for item in document.iter_inner_content():
                if isinstance(item, paragraph_cls):
                    line = _format_docx_paragraph(item)
                    if line:
                        lines.append(line)
                elif isinstance(item, table_cls):
                    lines.extend(_format_table_rows(item))
    except FileNotFoundError:
        raise
    except ExtractionError:
        raise
    except error_types as exc:
        raise ExtractionError(f"could not read Word document {source}: {exc}") from exc

    if not lines:
        return ExtractionResult(units=[], warnings=[])
    return ExtractionResult(
        units=[ExtractedUnit(text="\n".join(lines), locator="", loc_start=0.0)],
        warnings=[],
    )


def _collect_pptx_shape_text(
    shape: Any,
    title_element: Any,
    body_parts: list[str],
    table_parts: list[str],
) -> None:
    if title_element is not None and getattr(shape, "element", None) is title_element:
        return
    grouped = getattr(shape, "shapes", None)
    if grouped is not None:
        for child in grouped:
            _collect_pptx_shape_text(child, title_element, body_parts, table_parts)
        return
    if getattr(shape, "has_text_frame", False):
        for para in shape.text_frame.paragraphs:
            cleaned = _clean_inline(para.text or "")
            if cleaned:
                body_parts.append(cleaned)
    if getattr(shape, "has_table", False):
        table_parts.extend(_format_table_rows(shape.table))


def extract_pptx(path: Path) -> ExtractionResult:
    """Extract one unit per slide (with speaker notes) from a ``.pptx`` deck."""
    source = Path(path)
    pptx_mod = _load_package("pptx", "python-pptx", "PowerPoint")
    error_types = _resolve_exception_types(pptx_mod, _PPTX_EXCEPTION_SPECS)

    units: list[ExtractedUnit] = []
    warnings: list[str] = []
    try:
        with os_open_path(source).open("rb") as handle:
            _reject_ole2_header(handle, source)
            presentation = pptx_mod.Presentation(handle)
            for number, slide in enumerate(presentation.slides, start=1):
                title_parts: list[str] = []
                body_parts: list[str] = []
                table_parts: list[str] = []
                notes_parts: list[str] = []

                title_shape = getattr(slide.shapes, "title", None)
                title_element = (
                    getattr(title_shape, "element", None)
                    if title_shape is not None
                    else None
                )
                if title_shape is not None and getattr(title_shape, "has_text_frame", False):
                    title_text = _clean_inline(title_shape.text_frame.text or "")
                    if title_text:
                        title_parts.append(title_text)

                for shape in slide.shapes:
                    _collect_pptx_shape_text(shape, title_element, body_parts, table_parts)

                if getattr(slide, "has_notes_slide", False):
                    notes_tf = getattr(slide.notes_slide, "notes_text_frame", None)
                    if notes_tf is not None:
                        notes_text = _clean_inline(notes_tf.text or "")
                        if notes_text:
                            notes_parts.append(f"Speaker notes: {notes_text}")

                slide_parts = [*title_parts, *body_parts, *table_parts, *notes_parts]
                if not slide_parts:
                    warnings.append(f"slide {number} has no text")
                    continue
                units.append(
                    ExtractedUnit(
                        text="\n".join(slide_parts),
                        locator=f"slide {number}",
                        loc_start=float(number),
                    )
                )
    except FileNotFoundError:
        raise
    except ExtractionError:
        raise
    except error_types as exc:
        raise ExtractionError(f"could not read PowerPoint file {source}: {exc}") from exc

    return ExtractionResult(units=units, warnings=warnings)


def extract_notebook(path: Path) -> ExtractionResult:
    """Extract markdown, code and raw cells from an nbformat-4 ``.ipynb`` notebook."""
    source = Path(path)
    try:
        raw = os_open_path(source).read_bytes()
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ExtractionError(f"cannot read notebook {source}: {exc}") from exc

    try:
        payload = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise ExtractionError(f"invalid notebook JSON in {source}: {exc}") from exc

    if not isinstance(payload, dict):
        raise ExtractionError(f"invalid notebook {source}: root must be a JSON object")

    nbformat = payload.get("nbformat")
    if type(nbformat) is not int or nbformat != 4:
        raise ExtractionError(
            f"unsupported or missing notebook format in {source}: expected nbformat 4"
        )

    if "cells" not in payload or not isinstance(payload["cells"], list):
        raise ExtractionError(f"invalid notebook {source}: missing 'cells' list")

    units: list[ExtractedUnit] = []
    for index, cell in enumerate(payload["cells"], start=1):
        if not isinstance(cell, dict):
            raise ExtractionError(
                f"invalid notebook {source}: cell {index} must be a JSON object"
            )
        if "cell_type" not in cell or not isinstance(cell["cell_type"], str):
            raise ExtractionError(
                f"invalid notebook {source}: cell {index} missing string 'cell_type'"
            )
        if cell["cell_type"] not in _NOTEBOOK_CELL_TYPES:
            continue
        if "source" not in cell:
            raise ExtractionError(
                f"invalid notebook {source}: cell {index} missing 'source'"
            )
        raw_source = cell["source"]
        if isinstance(raw_source, str):
            cell_text = raw_source
        elif isinstance(raw_source, list) and all(isinstance(part, str) for part in raw_source):
            cell_text = "".join(raw_source)
        else:
            raise ExtractionError(
                f"invalid notebook {source}: cell {index} 'source' must be a string or list"
            )

        cleaned = cell_text.strip()
        if not cleaned:
            continue
        units.append(
            ExtractedUnit(
                text=cleaned,
                locator=f"cell {index}",
                loc_start=float(index),
            )
        )

    return ExtractionResult(units=units, warnings=[])


# ---------------------------------------------------------------------------
# HTML, LaTeX and Org
# ---------------------------------------------------------------------------

_HTML_HEADING_TAGS = {f"h{level}": level for level in range(1, 7)}
_HTML_SKIP_TAGS = frozenset(
    {"head", "script", "style", "noscript", "template", "title"}
)
_HTML_BLOCK_TAGS = frozenset(
    {
        "address",
        "article",
        "aside",
        "blockquote",
        "br",
        "dd",
        "div",
        "dl",
        "dt",
        "figcaption",
        "figure",
        "footer",
        "form",
        "header",
        "hr",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "tbody",
        "td",
        "tfoot",
        "th",
        "thead",
        "tr",
        "ul",
    }
)


class _HTMLTextExtractor(HTMLParser):
    """Collect readable block text and Markdown-shaped headings from HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self._skip_stack: list[str] = []
        self._heading_level: int | None = None
        self._heading_parts: list[str] = []
        self._text_parts: list[str] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        tag = tag.lower()
        if self._skip_stack:
            if tag in _HTML_SKIP_TAGS:
                self._skip_stack.append(tag)
            return
        if tag in _HTML_SKIP_TAGS:
            self._skip_stack.append(tag)
            return
        if tag in _HTML_HEADING_TAGS:
            self._flush()
            self._heading_level = _HTML_HEADING_TAGS[tag]
            self._heading_parts = []
            return
        if tag in _HTML_BLOCK_TAGS:
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self._skip_stack:
            if tag in self._skip_stack:
                while self._skip_stack:
                    if self._skip_stack.pop() == tag:
                        break
            return
        if tag in _HTML_HEADING_TAGS or tag in _HTML_BLOCK_TAGS:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._skip_stack:
            return
        if self._heading_level is not None:
            self._heading_parts.append(data)
        else:
            self._text_parts.append(data)

    def finish(self) -> list[str]:
        """Flush any trailing text and return the collected lines."""
        self._flush()
        return self.lines

    def _flush(self) -> None:
        if self._heading_level is not None:
            title = _clean_inline("".join(self._heading_parts))
            if title:
                level = min(max(self._heading_level, 1), 6)
                self.lines.append(f"{'#' * level} {title}")
            self._heading_level = None
            self._heading_parts = []
        text = _clean_inline("".join(self._text_parts))
        if text:
            self.lines.append(text)
        self._text_parts = []


def extract_html(path: Path) -> ExtractionResult:
    """Extract readable paragraphs and heading locators from an HTML file."""
    source = Path(path)
    text, warnings = _read_text(source)
    parser = _HTMLTextExtractor()
    try:
        parser.feed(text)
        parser.close()
    except Exception as exc:  # noqa: BLE001 - malformed markup must not abort a sync.
        warnings.append(f"malformed HTML in {source.name}: {exc}")
    lines = parser.finish()
    if not lines:
        return ExtractionResult(units=[], warnings=warnings)
    return ExtractionResult(
        units=[ExtractedUnit(text="\n\n".join(lines), locator="", loc_start=0.0)],
        warnings=warnings,
    )


_LATEX_HEADING_RE = re.compile(
    r"\\(section|subsection|subsubsection)\*?[ \t]*\{"
)
_LATEX_HEADING_LEVELS = {"section": 1, "subsection": 2, "subsubsection": 3}
_LATEX_DOCUMENT_RE = re.compile(r"\\begin\s*\{document\}")
_LATEX_END_DOCUMENT_RE = re.compile(r"\\end\s*\{document\}")
_LATEX_COMMENT_RE = re.compile(r"(?<!\\)%.*$")
_LATEX_PREAMBLE_LINE_RE = re.compile(r"\s*\\(?:documentclass|usepackage)\b")
_LATEX_INLINE_COMMANDS = (
    "textbf|textit|emph|underline|texttt|textrm|textsf|textsc|textnormal|"
    "text|mbox|caption|footnote|mathrm|mathbf|mathit|operatorname"
)
_LATEX_DROP_COMMANDS = (
    "cite|citep|citet|citeauthor|citeyear|ref|eqref|pageref|label|"
    "includegraphics|bibliography|bibliographystyle|index|glossary|"
    "hypersetup|vspace|hspace|setlength|addtolength"
)


def _take_latex_group(
    text: str, open_index: int, *, stop_at_newline: bool = False
) -> tuple[str, int]:
    """Return the contents of the braced group starting at *open_index*."""
    if open_index >= len(text) or text[open_index] != "{":
        return "", open_index
    depth = 0
    index = open_index
    while index < len(text):
        char = text[index]
        if stop_at_newline and char == "\n":
            return text[open_index + 1 : index], index
        if char == "\\" and index + 1 < len(text):
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[open_index + 1 : index], index + 1
        index += 1
    return text[open_index + 1 :], len(text)


def _latex_inline_text(text: str) -> str:
    """Reduce LaTeX markup to readable prose."""
    text = re.sub(
        r"\\href\s*\{([^{}]*)\}\s*\{([^{}]*)\}", lambda match: match.group(2), text
    )
    text = re.sub(r"\\url\s*\{([^{}]*)\}", lambda match: match.group(1), text)
    for _ in range(3):
        text = re.sub(
            rf"\\(?:{_LATEX_INLINE_COMMANDS})\s*\{{([^{{}}]*)\}}",
            lambda match: match.group(1),
            text,
        )
    text = re.sub(
        rf"\\(?:{_LATEX_DROP_COMMANDS})\*?\s*(?:\[[^\]]*\])?\s*\{{[^{{}}]*\}}",
        "",
        text,
    )
    text = re.sub(r"\\(?:begin|end)\s*\{[^{}]*\}", "\n", text)
    text = re.sub(r"\\item\b", "\n", text)
    text = re.sub(r"\\[a-zA-Z]+\*?", "", text)
    for escaped, plain in (
        ("\\\\", "\n"),
        ("\\%", "%"),
        ("\\&", "&"),
        ("\\_", "_"),
        ("\\#", "#"),
        ("\\{", "{"),
        ("\\}", "}"),
        ("\\$", "$"),
        ("\\ ", " "),
        ("\\,", " "),
        ("\\;", " "),
        ("\\[", ""),
        ("\\]", ""),
    ):
        text = text.replace(escaped, plain)
    text = text.replace("{", "").replace("}", "").replace("$", "")
    return text.replace("~", " ")


def _replace_latex_headings(text: str) -> str:
    parts: list[str] = []
    index = 0
    while True:
        match = _LATEX_HEADING_RE.search(text, index)
        if match is None:
            parts.append(text[index:])
            break
        parts.append(text[index : match.start()])
        content, end = _take_latex_group(
            text, match.end() - 1, stop_at_newline=True
        )
        title = _clean_inline(_latex_inline_text(content))
        if title:
            level = _LATEX_HEADING_LEVELS[match.group(1)]
            parts.append(f"\n{'#' * level} {title}\n")
        else:
            parts.append("\n")
        index = end
    return "".join(parts)


def _strip_latex_preamble(text: str) -> str:
    begin = _LATEX_DOCUMENT_RE.search(text)
    if begin is not None:
        text = text[begin.end() :]
    else:
        text = "\n".join(
            line for line in text.splitlines() if not _LATEX_PREAMBLE_LINE_RE.match(line)
        )
    end = _LATEX_END_DOCUMENT_RE.search(text)
    if end is not None:
        text = text[: end.start()]
    return text


def _normalise_paragraph_lines(text: str) -> str:
    lines: list[str] = []
    for raw in text.splitlines():
        line = _clean_inline(raw)
        if line:
            lines.append(line)
        elif lines and lines[-1] != "":
            lines.append("")
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


def extract_latex(path: Path) -> ExtractionResult:
    """Extract prose and section locators from a LaTeX source file."""
    source = Path(path)
    text, warnings = _read_text(source)
    text = "\n".join(_LATEX_COMMENT_RE.sub("", line) for line in text.splitlines())
    text = _strip_latex_preamble(text)
    text = _replace_latex_headings(text)
    text = _normalise_paragraph_lines(_latex_inline_text(text))
    if not text:
        return ExtractionResult(units=[], warnings=warnings)
    return ExtractionResult(
        units=[ExtractedUnit(text=text, locator="", loc_start=0.0)],
        warnings=warnings,
    )


_ORG_HEADING_RE = re.compile(r"^(\*{1,6})[ \t]+(.*)$")
_ORG_DRAWER_RE = re.compile(r"^:[A-Za-z0-9_-]+:$")
_ORG_LINK_RE = re.compile(r"\[\[([^\[\]]+)\](?:\[([^\[\]]*)\])?\]")


def _org_inline_text(text: str) -> str:
    def link(match: re.Match[str]) -> str:
        label = match.group(2)
        return label if label is not None else match.group(1)

    return _ORG_LINK_RE.sub(link, text)


def extract_org(path: Path) -> ExtractionResult:
    """Extract headings, prose and body text from an Org mode file."""
    source = Path(path)
    text, warnings = _read_text(source)
    lines: list[str] = []
    in_drawer = False
    for raw in text.splitlines():
        stripped = raw.strip()
        heading = _ORG_HEADING_RE.match(raw)
        if in_drawer:
            if stripped.upper() == ":END:":
                in_drawer = False
                continue
            if heading is None and stripped:
                continue
            in_drawer = False
        if stripped.startswith("#+"):
            continue
        if stripped == "#" or stripped.startswith("# "):
            continue
        if _ORG_DRAWER_RE.match(stripped) and stripped.upper() != ":END:":
            in_drawer = True
            continue
        if heading is not None:
            title = _clean_inline(_org_inline_text(heading.group(2)))
            if title:
                level = min(len(heading.group(1)), 6)
                lines.append(f"{'#' * level} {title}")
            continue
        body = _clean_inline(_org_inline_text(raw))
        if body:
            lines.append(body)
        elif lines and lines[-1] != "":
            lines.append("")
    while lines and lines[-1] == "":
        lines.pop()
    if not lines:
        return ExtractionResult(units=[], warnings=warnings)
    return ExtractionResult(
        units=[ExtractedUnit(text="\n".join(lines), locator="", loc_start=0.0)],
        warnings=warnings,
    )


# -- optional local OCR backends ---------------------------------------------
#
# Both engines run entirely on this machine.  rapidocr_onnxruntime ships its
# models inside the wheel and tesseract reads locally installed language data,
# so neither downloads anything.  Neither is a required dependency.

_RAPIDOCR_MODULE = "rapidocr_onnxruntime"
_TESSERACT_TIMEOUT_SECONDS = 120.0
_TESSERACT_PROBE_TIMEOUT_SECONDS = 10.0
# ``tesseract stdin stdout`` without ``-l`` reads English language data.
_TESSERACT_LANGUAGE = "eng"


class OcrError(RuntimeError):
    """Raised when a local OCR engine fails to recognize a page image."""


def _no_window_kwargs() -> dict[str, Any]:
    if sys.platform == "win32":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {}


class TesseractOcr:
    """OCR through a locally installed ``tesseract`` executable."""

    name = "tesseract"

    def __init__(
        self, executable: str, *, timeout: float = _TESSERACT_TIMEOUT_SECONDS
    ) -> None:
        self.executable = executable
        self.timeout = timeout

    def verify(self) -> None:
        """Run ``tesseract --list-langs`` offline and check English data exists.

        Raises :class:`OcrError` when the executable cannot run, exits with an
        error, or has no ``eng`` language data (which recognition relies on).
        """
        try:
            completed = subprocess.run(
                [self.executable, "--list-langs"],
                capture_output=True,
                timeout=_TESSERACT_PROBE_TIMEOUT_SECONDS,
                check=False,
                **_no_window_kwargs(),
            )
        except subprocess.TimeoutExpired as exc:
            raise OcrError(
                f"tesseract --list-langs timed out after {_TESSERACT_PROBE_TIMEOUT_SECONDS:g}s"
            ) from exc
        except OSError as exc:
            raise OcrError(f"cannot run tesseract: {exc}") from exc
        stdout = completed.stdout.decode("utf-8", errors="replace")
        stderr = completed.stderr.decode("utf-8", errors="replace")
        if completed.returncode != 0:
            detail = stderr.strip() or stdout.strip()
            raise OcrError(
                detail or f"tesseract --list-langs exited with status {completed.returncode}"
            )
        # Older releases print the list on stderr; the first line is a header.
        languages = {line.strip() for line in (stdout + "\n" + stderr).splitlines()}
        if _TESSERACT_LANGUAGE not in languages:
            raise OcrError(
                f"tesseract has no {_TESSERACT_LANGUAGE!r} language data; install the "
                f"{_TESSERACT_LANGUAGE} traineddata (for example tesseract-ocr-eng)"
            )

    def recognize(self, image: bytes) -> str:
        try:
            completed = subprocess.run(
                [self.executable, "stdin", "stdout"],
                input=image,
                capture_output=True,
                timeout=self.timeout,
                check=False,
                **_no_window_kwargs(),
            )
        except subprocess.TimeoutExpired as exc:
            raise OcrError(f"tesseract timed out after {self.timeout:g}s") from exc
        except OSError as exc:
            raise OcrError(f"cannot run tesseract: {exc}") from exc
        if completed.returncode != 0:
            detail = completed.stderr.decode("utf-8", errors="replace").strip()
            raise OcrError(detail or f"tesseract exited with status {completed.returncode}")
        return completed.stdout.decode("utf-8", errors="replace")


class RapidOcr:
    """OCR through the optional ``rapidocr_onnxruntime`` package."""

    name = "rapidocr"

    def __init__(self) -> None:
        module = importlib.import_module(_RAPIDOCR_MODULE)
        self._engine = module.RapidOCR()

    def recognize(self, image: bytes) -> str:
        result, _elapsed = self._engine(image)
        lines: list[str] = []
        for item in result or ():
            if len(item) > 1 and item[1]:
                lines.append(str(item[1]).strip())
        return "\n".join(line for line in lines if line)


def _rapidocr_location() -> str | None:
    try:
        spec = importlib.util.find_spec(_RAPIDOCR_MODULE)
    except (ImportError, ValueError):
        return None
    if spec is None:
        return None
    return str(getattr(spec, "origin", None) or _RAPIDOCR_MODULE)


def available_ocr_backends() -> dict[str, str | None]:
    """Return where each local OCR backend is installed, without loading it."""
    return {"rapidocr": _rapidocr_location(), "tesseract": shutil.which("tesseract")}


OcrBackendLoader = Callable[[str, str], Any]

# Backends each ocr_mode tries, in order of preference.
_OCR_CANDIDATES: dict[str, tuple[str, ...]] = {
    "auto": ("rapidocr", "tesseract"),
    "rapidocr": ("rapidocr",),
    "tesseract": ("tesseract",),
}


@dataclass(frozen=True)
class OcrProbe:
    """Which OCR backend *mode* would actually run, and why others did not load."""

    backend: str | None
    location: str | None
    failures: tuple[tuple[str, str], ...] = ()


def load_ocr_backend(name: str, location: str) -> RapidOcr | TesseractOcr:
    """Instantiate and check the installed backend *name* found at *location*.

    tesseract is verified offline with ``--list-langs``; an engine that cannot
    actually run raises, exactly as it would during indexing.
    """
    if name == "rapidocr":
        return RapidOcr()
    if name == "tesseract":
        backend = TesseractOcr(location)
        backend.verify()
        return backend
    raise ValueError(f"unknown OCR backend {name!r}")


def _load_first_ocr_backend(
    mode: str, available: dict[str, str | None], load: OcrBackendLoader
) -> tuple[Any, str | None, list[tuple[str, Exception]]]:
    failures: list[tuple[str, Exception]] = []
    for name in _OCR_CANDIDATES.get(mode, ()):
        location = available.get(name)
        if location is None:
            continue
        try:
            return load(name, location), name, failures
        except Exception as exc:  # noqa: BLE001 - try the next installed backend
            failures.append((name, exc))
    return None, None, failures


def resolve_ocr_backend(mode: str) -> RapidOcr | TesseractOcr | None:
    """Load the local OCR backend selected by *mode*, or ``None`` if missing.

    ``auto`` prefers rapidocr_onnxruntime and falls back to tesseract.  When
    every installed candidate fails to load, the first load error is raised so
    callers can report why.
    """
    backend, _name, failures = _load_first_ocr_backend(
        mode, available_ocr_backends(), load_ocr_backend
    )
    if backend is None and failures:
        raise failures[0][1]
    return backend


def probe_ocr_backend(
    mode: str,
    *,
    available: dict[str, str | None] | None = None,
    load: OcrBackendLoader | None = None,
) -> OcrProbe:
    """Load backends exactly as indexing would and report what *mode* runs.

    Unlike :func:`available_ocr_backends`, an installed engine that cannot be
    instantiated (for example a broken onnxruntime) is reported as a failure
    rather than as ready.
    """
    locations = available_ocr_backends() if available is None else available
    _backend, name, failures = _load_first_ocr_backend(
        mode, locations, load or load_ocr_backend
    )
    return OcrProbe(
        backend=name,
        location=locations.get(name) if name is not None else None,
        failures=tuple(
            (failed, f"{exc.__class__.__name__}: {exc}") for failed, exc in failures
        ),
    )
