"""Text extraction for the file types seekr can index."""

from __future__ import annotations

import html
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Protocol

from . import pathnorm
from .models import ExtractedUnit

if TYPE_CHECKING:
    from .config import Config

_KIND_BY_SUFFIX = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".html": "markdown",
    ".htm": "markdown",
    ".tex": "markdown",
    ".org": "markdown",
    ".txt": "text",
    ".rst": "text",
    ".py": "code",
    ".c": "code",
    ".h": "code",
    ".cpp": "code",
    ".hpp": "code",
    ".java": "code",
    ".js": "code",
    ".ts": "code",
    ".tsx": "code",
    ".rs": "code",
    ".go": "code",
    ".pdf": "pdf",
    ".vtt": "transcript",
    ".srt": "transcript",
    ".docx": "word",
    ".pptx": "slides",
    ".ipynb": "notebook",
}

_LANGUAGE_BY_SUFFIX = {
    ".py": "python",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".java": "java",
    ".js": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".rs": "rust",
    ".go": "go",
}

_TEXT_KINDS = frozenset({"markdown", "text", "code"})
_MIN_PDF_PAGE_WORDS = 20
_BINARY_SNIFF_BYTES = 8192
_PDF_ERRORS = (RuntimeError, ValueError, KeyError, IndexError, TypeError)
_OCR_DPI = 200
# Only pathological pages (longer than 50 inches) exceed this at 200 DPI; they
# are rendered at a lower DPI so one page cannot exhaust memory.
_OCR_MAX_PIXELS_PER_SIDE = 10_000
_OCR_INSTALL_HINT = (
    "install the optional rapidocr_onnxruntime package or the tesseract executable, "
    'or set ocr_mode = "off" in config.toml'
)
_OCR_MISSING_LABELS = {
    "auto": "no local OCR backend (rapidocr_onnxruntime or tesseract) is installed",
    "rapidocr": "the rapidocr_onnxruntime package is not installed",
    "tesseract": "the tesseract executable is not installed",
}

_TIMESTAMP_PATTERN = r"(?:\d+:){1,2}\d{1,2}(?:[.,]\d{1,3})?"
_CUE_TIMING_RE = re.compile(
    rf"^\s*({_TIMESTAMP_PATTERN})\s*-->\s*({_TIMESTAMP_PATTERN})(?:\s+.*)?$"
)
_TAG_RE = re.compile(r"<[^>]*>")


class ExtractionError(Exception):
    """Raised when a supported file cannot be read, decoded or parsed."""


@dataclass(frozen=True)
class ExtractionResult:
    """The text units and non-fatal warnings produced by one extraction."""

    units: list[ExtractedUnit]
    warnings: list[str]


class OcrBackend(Protocol):
    """A local OCR engine that turns a rendered page image into text."""

    name: str

    def recognize(self, image: bytes) -> str:
        """Return the text recognized in a PNG-encoded *image*."""
        ...


OcrResolver = Callable[[str], "OcrBackend | None"]


def _default_ocr_resolver(mode: str) -> OcrBackend | None:
    from . import extract_documents

    return extract_documents.resolve_ocr_backend(mode)


class PdfOcr:
    """Optional OCR fallback for PDF pages with little embedded text.

    The backend is resolved lazily, the first time a page actually needs OCR,
    so corpora without scanned pages never load an OCR engine.  When no local
    backend is available, affected pages are counted instead of failing and
    :meth:`take_summary` reports them once.
    """

    def __init__(
        self,
        mode: str,
        min_words: int = _MIN_PDF_PAGE_WORDS,
        *,
        backend: OcrBackend | None = None,
        resolver: OcrResolver | None = None,
    ) -> None:
        if mode == "off":
            raise ValueError("PdfOcr requires an enabled ocr_mode")
        self.mode = mode
        self.min_words = min_words
        self._backend = backend
        self._resolved = backend is not None
        self._resolver = resolver or _default_ocr_resolver
        self._unavailable_detail = ""
        self._pages_without_backend = 0
        self._lock = threading.Lock()

    @classmethod
    def from_config(cls, cfg: Config) -> PdfOcr | None:
        """Return the OCR fallback configured by *cfg*, or ``None`` when off."""
        if cfg.ocr_mode == "off":
            return None
        return cls(cfg.ocr_mode, cfg.ocr_min_words)

    def _resolve(self) -> OcrBackend | None:
        if not self._resolved:
            self._resolved = True
            try:
                self._backend = self._resolver(self.mode)
            except Exception as exc:  # noqa: BLE001 - a broken optional engine must not stop indexing
                self._backend = None
                self._unavailable_detail = f"{exc.__class__.__name__}: {exc}"
        return self._backend

    def recognize(self, page: Any, *, notes: list[str] | None = None) -> str | None:
        """Render *page* offline at 200 DPI and return its OCR text.

        Returns ``None`` when no backend is available.  Rendering and engine
        failures propagate so the caller can report them per page.  When a
        pathologically large page has to be rendered below 200 DPI, a message
        saying so is appended to *notes*.
        """
        with self._lock:
            backend = self._resolve()
            if backend is None:
                self._pages_without_backend += 1
                return None
            zoom, note = _ocr_zoom(page)
            if note is not None and notes is not None:
                notes.append(note)
            if zoom is None:
                pixmap = page.get_pixmap(dpi=_OCR_DPI)
            else:
                # An exact scale, not an integer DPI: even 1 DPI would exceed
                # the cap on a page longer than 10,000 inches.
                matrix = _load_pymupdf().Matrix(zoom, zoom)
                pixmap = page.get_pixmap(matrix=matrix)
            image = pixmap.tobytes("png")
            return backend.recognize(image)

    def take_summary(self) -> str | None:
        """Return one warning for pages skipped without a backend, then reset."""
        with self._lock:
            count = self._pages_without_backend
            self._pages_without_backend = 0
        if count == 0:
            return None
        reason = _OCR_MISSING_LABELS.get(self.mode, f"OCR backend {self.mode!r} is unavailable")
        if self._unavailable_detail:
            reason = (
                f"the {self.mode} OCR backend could not be loaded "
                f"({self._unavailable_detail})"
            )
        return (
            f"{count} PDF page(s) with fewer than {self.min_words} embedded words were "
            f'indexed without OCR because ocr_mode = "{self.mode}" but {reason}; '
            f"{_OCR_INSTALL_HINT}"
        )


def _ocr_zoom(page: Any) -> tuple[float | None, str | None]:
    """Return ``(None, None)`` to render *page* at 200 DPI, else a capped scale.

    The capped scale keeps the longest rendered side within
    ``_OCR_MAX_PIXELS_PER_SIDE`` pixels, with one pixel of headroom for the
    renderer rounding the page box outwards; the note explains the downscale.
    """
    try:
        width = float(page.rect.width)
        height = float(page.rect.height)
    except (AttributeError, TypeError, ValueError):
        return None, None
    longest_side_points = max(abs(width), abs(height))
    if longest_side_points * _OCR_DPI / 72 <= _OCR_MAX_PIXELS_PER_SIDE:
        return None, None
    zoom = (_OCR_MAX_PIXELS_PER_SIDE - 1) / longest_side_points
    return zoom, (
        f"page is {width / 72:g} x {height / 72:g} inches, so it was rendered for OCR "
        f"at {zoom * 72:.3g} DPI instead of {_OCR_DPI} DPI to stay within "
        f"{_OCR_MAX_PIXELS_PER_SIDE} pixels per side"
    )


def kind_for(path: Path) -> str | None:
    """Return the seekr file kind for *path*, or ``None`` when unsupported."""
    return _KIND_BY_SUFFIX.get(Path(path).suffix.lower())


def language_for(path: Path) -> str | None:
    """Return the canonical tree-sitter language name for a code file."""
    return _LANGUAGE_BY_SUFFIX.get(Path(path).suffix.lower())


def extract(path: Path, kind: str, *, ocr: PdfOcr | None = None) -> ExtractionResult:
    """Extract location-tagged text units from *path*.

    ``FileNotFoundError`` is deliberately allowed to propagate so the indexer
    can treat a file that vanished between scanning and reading as removed.
    All other read and parse failures are reported as :class:`ExtractionError`.
    *ocr* enables the optional OCR fallback for sparse PDF pages.
    """
    source = Path(path)
    suffix = source.suffix.lower()
    if kind == "html" or (kind == "markdown" and suffix in {".html", ".htm"}):
        from .extract_documents import extract_html

        return extract_html(source)
    if kind == "latex" or (kind == "markdown" and suffix == ".tex"):
        from .extract_documents import extract_latex

        return extract_latex(source)
    if kind == "org" or (kind == "markdown" and suffix == ".org"):
        from .extract_documents import extract_org

        return extract_org(source)
    if kind in _TEXT_KINDS:
        text, warnings = _read_text(source)
        return ExtractionResult(
            units=[ExtractedUnit(text=text, locator="", loc_start=0.0)],
            warnings=warnings,
        )
    if kind == "pdf":
        return _extract_pdf(source, ocr)
    if kind == "transcript":
        return _extract_transcript(source)
    if kind == "word":
        from .extract_documents import extract_docx

        return extract_docx(source)
    if kind == "slides":
        from .extract_documents import extract_pptx

        return extract_pptx(source)
    if kind == "notebook":
        from .extract_documents import extract_notebook

        return extract_notebook(source)
    raise ExtractionError(f"unsupported file kind {kind!r} for {source}")


def os_open_path(path: Path) -> Path:
    """Return *path* in the form the OS opens (long-path prefix on Windows)."""
    return Path(pathnorm.os_path(str(path)))


def _read_bytes(path: Path) -> bytes:
    try:
        return os_open_path(path).read_bytes()
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ExtractionError(f"cannot read {path}: {exc}") from exc


def _read_text(path: Path) -> tuple[str, list[str]]:
    raw = _read_bytes(path)
    # Check UTF-16 BOM before the NUL-byte binary sniff because ASCII code points
    # in UTF-16 contain NUL bytes on every other octet.
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")) and not raw.startswith(b"\xff\xfe\x00\x00"):
        try:
            decoded = raw.decode("utf-16")
        except UnicodeDecodeError:
            decoded = ""
        else:
            if "\x00" not in decoded[:_BINARY_SNIFF_BYTES]:
                return decoded, ["file is UTF-16 encoded; decoded with UTF-16 fallback"]
    if b"\x00" in raw[:_BINARY_SNIFF_BYTES]:
        raise ExtractionError(f"binary file {path}: NUL byte in the first 8 KB")
    if raw.startswith(b"\xef\xbb\xbf"):
        try:
            return raw.decode("utf-8-sig"), []
        except UnicodeDecodeError:
            return raw.decode("latin-1"), ["file is not valid UTF-8; used latin-1 fallback"]
    try:
        return raw.decode("utf-8"), []
    except UnicodeDecodeError:
        return raw.decode("latin-1"), ["file is not valid UTF-8; used latin-1 fallback"]


def _extract_transcript(path: Path) -> ExtractionResult:
    text, warnings = _read_text(path)
    lines = text.splitlines()
    units: list[ExtractedUnit] = []
    index = 0

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if _is_ignored_transcript_block(stripped):
            index = _skip_transcript_block(lines, index)
            continue
        if "-->" not in line:
            index += 1
            continue

        line_number = index + 1
        match = _CUE_TIMING_RE.match(line)
        if match is None:
            warnings.append(f"malformed cue timestamp at line {line_number}")
            index = _skip_transcript_block(lines, index)
            continue
        try:
            start = _parse_timestamp(match.group(1))
            _parse_timestamp(match.group(2))
        except ValueError:
            warnings.append(f"malformed cue timestamp at line {line_number}")
            index = _skip_transcript_block(lines, index)
            continue

        index += 1
        cue_lines: list[str] = []
        while index < len(lines) and lines[index].strip():
            cue_lines.append(lines[index])
            index += 1

        cue_text = _clean_cue_text(" ".join(cue_lines))
        if cue_text:
            units.append(
                ExtractedUnit(
                    text=cue_text,
                    locator=_format_timestamp(start),
                    loc_start=start,
                )
            )
        else:
            warnings.append(f"cue at line {line_number} has no text")

    return ExtractionResult(units=units, warnings=warnings)


def _is_ignored_transcript_block(line: str) -> bool:
    upper = line.upper()
    return upper.startswith(("WEBVTT", "NOTE")) or upper in {"STYLE", "REGION"}


def _skip_transcript_block(lines: list[str], index: int) -> int:
    index += 1
    while index < len(lines) and lines[index].strip():
        index += 1
    return index


def _clean_cue_text(text: str) -> str:
    without_tags = _TAG_RE.sub("", text)
    return " ".join(html.unescape(without_tags).split())


def _parse_timestamp(value: str) -> float:
    clock, _, fraction = value.replace(",", ".").partition(".")
    parts = clock.split(":")
    if len(parts) == 2:
        hours = 0
        minutes, seconds = (int(part) for part in parts)
    elif len(parts) == 3:
        hours, minutes, seconds = (int(part) for part in parts)
    else:
        raise ValueError(f"invalid timestamp: {value!r}")
    if minutes >= 60 or seconds >= 60:
        raise ValueError(f"invalid timestamp: {value!r}")
    milliseconds = int(fraction.ljust(3, "0")) if fraction else 0
    return hours * 3600 + minutes * 60 + seconds + milliseconds / 1000


def _format_timestamp(seconds: float) -> str:
    whole_seconds = int(seconds)
    hours, remainder = divmod(whole_seconds, 3600)
    minutes, remaining_seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{remaining_seconds:02d}"


def _load_pymupdf() -> ModuleType:
    try:
        import pymupdf
    except ImportError:
        try:
            import fitz as pymupdf  # type: ignore[no-redef]
        except ImportError as exc:
            raise ExtractionError("PyMuPDF is required to extract PDF files") from exc
    return pymupdf


def _ocr_page_text(ocr: PdfOcr, page: Any, number: int, warnings: list[str]) -> str:
    """Return the stripped OCR text for *page*, or ``""`` when there is none."""
    notes: list[str] = []
    try:
        recognized = ocr.recognize(page, notes=notes)
    except Exception as exc:  # noqa: BLE001 - one bad page must not stop the file
        recognized = None
        notes.append(f"OCR failed: {exc}")
    warnings.extend(f"page {number} {note}" for note in notes)
    return (recognized or "").strip()


def _extract_pdf(path: Path, ocr: PdfOcr | None = None) -> ExtractionResult:
    pymupdf = _load_pymupdf()
    pdf_errors = _PDF_ERRORS
    native_error = getattr(getattr(pymupdf, "mupdf", None), "FzErrorBase", None)
    if native_error is not None:
        pdf_errors += (native_error,)
    # A failed open leaves PyMuPDF's half-built document (and its open file)
    # reachable from the error's traceback; on Windows that locks the file
    # for as long as the error lives.  Raise outside the handler, unchained.
    failure: str | None = None
    vanished = False
    try:
        document = pymupdf.open(os_open_path(path))
    except FileNotFoundError:
        raise
    except OSError as exc:
        failure = f"cannot read PDF {path}: {exc}"
    except pdf_errors as exc:
        vanished = not path.exists()
        failure = f"could not open corrupt or unreadable PDF {path}: {exc}"
    if vanished:
        raise FileNotFoundError(path)
    if failure is not None:
        raise ExtractionError(failure)

    units: list[ExtractedUnit] = []
    warnings: list[str] = []
    read_errors: list[str] = []
    try:
        if getattr(document, "needs_pass", False):
            raise ExtractionError(f"encrypted PDF cannot be read: {path}")
        # With OCR on, a page at or above ocr_min_words keeps its embedded
        # text even when that threshold is below the default noise floor.
        min_words = (
            _MIN_PDF_PAGE_WORDS if ocr is None else min(ocr.min_words, _MIN_PDF_PAGE_WORDS)
        )
        # Index pages explicitly: iterating a Document stops silently at the
        # first page whose load raises IndexError, and other load errors would
        # abort the whole file instead of skipping one corrupt page.
        for index in range(len(document)):
            number = index + 1
            try:
                page = document.load_page(index)
                page_text = (page.get_text("text") or "").strip()
            except pdf_errors as exc:
                warning = f"page {number} could not be read: {exc}"
                warnings.append(warning)
                read_errors.append(warning)
                continue
            word_count = len(page_text.split())
            ocr_found_text = False
            if ocr is not None and word_count < ocr.min_words:
                ocr_text = _ocr_page_text(ocr, page, number, warnings)
                if ocr_text:
                    # Keep whichever reading has more words; never drop a
                    # page that OCR found text on.
                    ocr_found_text = True
                    if len(ocr_text.split()) > word_count:
                        page_text = ocr_text
            if not ocr_found_text and word_count < min_words:
                warnings.append(f"page {number} has no extractable text")
                continue
            units.append(
                ExtractedUnit(
                    text=page_text,
                    locator=f"p.{number}",
                    loc_start=float(number),
                )
            )
    except pdf_errors as exc:
        if not path.exists():
            raise FileNotFoundError(path) from exc
        raise ExtractionError(f"could not read PDF {path}: {exc}") from exc
    finally:
        document.close()

    if not units and read_errors:
        count = len(read_errors)
        raise ExtractionError(
            f"no text extracted from PDF {path} after {count} page read "
            f"error{'s' if count != 1 else ''}: {read_errors[0]}"
        )
    return ExtractionResult(units=units, warnings=warnings)
