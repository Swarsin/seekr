"""Incremental indexing with chunk-level vector reuse and safe sync semantics.

The indexer talks to an object that satisfies the small subset of the
:class:`seekr.store.Store` API it needs, so it can be tested without the
sqlite-vec extension.  Paths are stored as absolute resolved strings, which
makes rename detection and prune comparisons component-safe.
"""

from __future__ import annotations

import errno
import fnmatch
import hashlib
import logging
import os
import stat as stat_module
import time
import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Literal

from . import extract as _extract_module
from . import pathnorm
from .chunking import ChunkingWarning, MissingGrammarWarning, chunk
from .config import Config
from .course import CourseLabel, compile_week_pattern, label_for, labels_signature
from .extract import ExtractionError, ExtractionResult, PdfOcr
from .logging_config import log_event
from .models import text_sha
from .store import DocRow, StoredChunk

_LOGGER = logging.getLogger(__name__)

if TYPE_CHECKING:
    from .embed import Embedder
    from .store import Store

__all__ = [
    "MAX_FILE_ATTEMPTS",
    "IndexResult",
    "Indexer",
    "SyncReport",
    "grammar_summary_message",
    "is_ignored",
]

IndexResult = Literal["added", "updated", "unchanged", "skipped", "removed"]

#: Number of stat/hash/extract/re-stat rounds before a changing file is skipped.
MAX_FILE_ATTEMPTS = 3
_READ_BLOCK = 1024 * 1024
_SYNC_BATCH_FILES = 64
_SYNC_BATCH_CHUNKS = 128
_LEGACY_OFFICE_SUFFIXES = frozenset({".doc", ".ppt"})
_LEGACY_OFFICE_WARNING = (
    "legacy Office format is not indexed; save it as .docx/.pptx to include it"
)


@dataclass
class SyncReport:
    """Counts and per-path diagnostics produced by one synchronous scan."""

    added: int = 0
    updated: int = 0
    unchanged: int = 0
    removed: int = 0
    skipped: int = 0
    errors: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[tuple[str, str]] = field(default_factory=list)
    missing_grammars: dict[str, int] = field(default_factory=dict)

    @property
    def error_count(self) -> int:
        return len(self.errors)

    @property
    def warning_count(self) -> int:
        return len(self.warnings)


def grammar_summary_message(counts: dict[str, int]) -> str:
    """Format one summary warning for files missing cached tree-sitter grammars."""
    langs = sorted(lang for lang, count in counts.items() if count > 0)
    total = sum(counts[lang] for lang in langs)
    breakdown = ", ".join(f"{lang}: {counts[lang]}" for lang in langs)
    return (
        f"{total} code file(s) used 60-line windows because tree-sitter grammars are "
        f"not installed ({breakdown}); install them with: "
        "seekr models pull --grammars"
    )


def _record_missing_grammars(
    counts: dict[str, int], languages: Iterable[str]
) -> None:
    for lang in languages:
        counts[lang] = counts.get(lang, 0) + 1


@dataclass
class _Outcome:
    result: IndexResult
    errors: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[tuple[str, str]] = field(default_factory=list)
    missing_grammars: list[str] = field(default_factory=list)


@dataclass
class _PreparedFile:
    key: str
    path: Path
    kind: str
    after_stat: os.stat_result
    sha256: str
    existed: bool
    chunks: list[tuple[object, str]]
    warnings: list[tuple[str, str]]
    missing_grammars: tuple[str, ...] = ()
    label: CourseLabel = field(default_factory=CourseLabel)


def _error_text(exc: BaseException) -> str:
    message = str(exc).strip()
    return message or exc.__class__.__name__


def _warn_if_legacy_office(
    path: Path, key: str, warnings_list: list[tuple[str, str]]
) -> None:
    if path.suffix.lower() in _LEGACY_OFFICE_SUFFIXES:
        warnings_list.append((key, _LEGACY_OFFICE_WARNING))


# Thin proxies keep the extractor patchable both as ``seekr.indexer.extract``
# (tests) and as ``seekr.extract.extract`` (the module's public location).
def extract(path: Path, kind: str, *, ocr: PdfOcr | None = None) -> ExtractionResult:
    if ocr is None:
        return _extract_module.extract(path, kind)
    return _extract_module.extract(path, kind, ocr=ocr)


def kind_for(path: Path) -> str | None:
    return _extract_module.kind_for(path)


def language_for(path: Path) -> str | None:
    return _extract_module.language_for(path)


def _canonical_walked(path: Path) -> Path:
    """Return a walked file path in canonical (NFC on macOS) form."""
    text = str(path)
    normalized = pathnorm.normalize_unicode(text)
    return path if normalized == text else Path(normalized)


def _is_within(path: Path, root: Path) -> bool:
    """Return whether *path* is *root* or below it using path components."""
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


# Meta key holding the wall-clock time (ns) of the latest write of any
# document.  An equal-size edit within the filesystem's timestamp granularity
# (a 15.6 ms tick on Windows, 2 s on FAT/SMB, a few ms on Linux) keeps
# (mtime, size) unchanged.  So a file whose mtime is within _RACY_WINDOW_NS of
# that marker is hashed instead of trusted.  The marker is store-wide, not per
# document: the edit is caught only if the file is checked again before later
# writes move the marker more than the window past its mtime (for example, a
# quick re-save picked up by the next sync or watcher event).  During a long
# sync that keeps writing other documents, an earlier file's window can expire.
_LAST_WRITE_META = "last_document_write_ns"
# The ocr_mode PDFs in this index were last fully extracted with.  Absent
# means some may have been indexed without OCR (before it was enabled, or
# while no OCR backend was available).
_PDF_OCR_META = "pdf_ocr_mode"
_RACY_WINDOW_NS = 2_000_000_000


def _signature(stat_result: os.stat_result) -> tuple[int, int]:
    return int(stat_result.st_mtime_ns), int(stat_result.st_size)


def _is_symlink_loop(exc: BaseException) -> bool:
    return getattr(exc, "errno", None) == errno.ELOOP


def _compile_ignore_patterns(
    patterns: Sequence[str],
) -> tuple[frozenset[str], tuple[str, ...]]:
    exact_parts: set[str] = set()
    glob_patterns: list[str] = []
    for raw_pattern in patterns:
        pattern = str(raw_pattern).strip().removeprefix("./")
        if not pattern:
            continue
        if not any(ch in pattern for ch in ("/", "*", "?", "[", "]")):
            exact_parts.add(pattern)
        else:
            glob_patterns.append(pattern)
    return frozenset(exact_parts), tuple(glob_patterns)


def _is_ignored_compiled(
    path: Path,
    root: Path | None,
    exact_parts: frozenset[str],
    glob_patterns: tuple[str, ...],
) -> bool:
    if not exact_parts and not glob_patterns:
        return False

    candidate = Path(path)
    if exact_parts and any(part in exact_parts for part in candidate.parts if part):
        return True
    if not glob_patterns:
        return False

    relatives: list[str] = []
    if root is not None:
        try:
            relatives.append(candidate.relative_to(root).as_posix())
        except ValueError:
            pass
    relatives.append(candidate.as_posix())

    for pattern in glob_patterns:
        if any(fnmatch.fnmatchcase(part, pattern) for part in candidate.parts if part):
            return True
        for relative in relatives:
            if fnmatch.fnmatchcase(relative, pattern):
                return True
            try:
                if PurePosixPath(relative).match(pattern):
                    return True
            except ValueError:
                continue
    return False


def is_ignored(path: Path, root: Path | None, globs: Sequence[str]) -> bool:
    """Return whether *path* under *root* matches any pattern in *globs*."""
    exact_parts, glob_patterns = _compile_ignore_patterns(globs)
    return _is_ignored_compiled(path, root, exact_parts, glob_patterns)


@dataclass(frozen=True)
class _GitIgnoreRule:
    pattern: str
    negated: bool
    directory_only: bool
    anchored: bool


def _load_gitignore_rules(root: Path) -> tuple[_GitIgnoreRule, ...]:
    """Read simple ``.gitignore`` rules for a git-backed root.

    Only a root that contains both ``.git`` and ``.gitignore`` is considered.
    Unreadable files and malformed lines are ignored rather than failing a
    sync.
    """
    marker = root / ".git"
    ignore_file = root / ".gitignore"
    try:
        if not marker.exists() or not ignore_file.is_file():
            return ()
        text = ignore_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ()

    rules: list[_GitIgnoreRule] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        if negated:
            line = line[1:].strip()
        if not line:
            continue
        directory_only = line.endswith("/")
        if directory_only:
            line = line.rstrip("/")
        anchored = line.startswith("/") or "/" in line
        line = line.lstrip("/")
        if not line:
            continue
        rules.append(
            _GitIgnoreRule(
                pattern=line,
                negated=negated,
                directory_only=directory_only,
                anchored=anchored,
            )
        )
    return tuple(rules)


def _gitignore_rule_matches(
    rule: _GitIgnoreRule, relative: PurePosixPath, is_dir: bool
) -> bool:
    if rule.directory_only and not is_dir:
        return False
    if rule.anchored:
        return fnmatch.fnmatchcase(relative.as_posix(), rule.pattern)
    return fnmatch.fnmatchcase(relative.name, rule.pattern)


def _is_gitignored(
    path: Path, root: Path, rules: tuple[_GitIgnoreRule, ...]
) -> bool:
    """Return whether *path* is excluded by the root's ``.gitignore`` rules.

    A matching directory rule excludes every file below it.  Negation follows
    the usual last-match-wins order for a path; a file cannot be re-included
    when one of its parent directories is still ignored.
    """
    if not rules:
        return False
    try:
        relative = Path(path).relative_to(root)
    except ValueError:
        return False
    parts = relative.parts
    if not parts:
        return False

    for index in range(1, len(parts) + 1):
        candidate = PurePosixPath(*parts[:index])
        is_dir = index < len(parts)
        ignored = False
        for rule in rules:
            if _gitignore_rule_matches(rule, candidate, is_dir):
                ignored = not rule.negated
        if ignored:
            return True
    return False


class Indexer:
    """Synchronise files into a Store without re-embedding unchanged text."""

    def __init__(self, store: Store, embedder: Embedder, cfg: Config) -> None:
        self.store = store
        self.embedder = embedder
        self.cfg = cfg
        self._last_report: SyncReport | None = None
        self._last_outcome: _Outcome | None = None
        # Set for the duration of sync(); None means "read it when needed".
        self._racy_cutoff_ns: int | None = None
        self._ignore_cache_key: tuple[str, ...] | None = None
        self._ignore_exact_parts: frozenset[str] = frozenset()
        self._ignore_glob_patterns: tuple[str, ...] = ()
        self._compile_ignore_patterns()
        resolved_roots: list[Path] = []
        for raw_root in self.cfg.roots:
            resolved, _ = self._resolve(Path(raw_root))
            if resolved is not None:
                resolved_roots.append(resolved)
        self._resolved_roots: tuple[Path, ...] = tuple(resolved_roots)
        self._week_re = compile_week_pattern(self.cfg.week_pattern)
        self._ocr = PdfOcr.from_config(cfg)
        self._unchanged_pdfs = 0

    def _compile_ignore_patterns(self) -> None:
        patterns = self.cfg.ignore_globs
        if self._ignore_cache_key is patterns:
            return
        self._ignore_exact_parts, self._ignore_glob_patterns = (
            _compile_ignore_patterns(patterns)
        )
        self._ignore_cache_key = patterns

    # -- public API --------------------------------------------------------

    def get_report(self) -> SyncReport | None:
        """Return the report from the most recent completed :meth:`sync`."""
        return self._last_report

    def label(self, path: Path) -> CourseLabel:
        """Derive module and week labels for *path* under configured roots."""
        if not self.cfg.course_structure:
            return CourseLabel()
        resolved, _ = self._resolve(Path(path))
        target = resolved if resolved is not None else Path(path)
        return label_for(target, self._resolved_roots, self._week_re)

    def _note_unchanged(self, kind: str) -> None:
        if kind == "pdf":
            self._unchanged_pdfs += 1

    def _is_full_sync(self, roots: list[Path], healthy_roots: list[Path]) -> bool:
        """Whether this sync walked every configured root successfully.

        A watcher or ``seekr index <path>`` sync of a single file or folder
        is partial: it says nothing about PDFs elsewhere in the index.
        """
        healthy = set(healthy_roots)
        if self._resolved_roots:
            return all(root in healthy for root in self._resolved_roots)
        return bool(roots) and len(healthy_roots) == len(roots)

    def _finish_pdf_ocr_state(
        self,
        report: SyncReport,
        where: str,
        *,
        full_sync: bool,
        ocr_complete: bool,
    ) -> None:
        """Hint at ``seekr reindex`` when OCR is on but old PDFs were skipped.

        Unchanged files are never re-extracted, so PDFs indexed while OCR was
        off keep their old text after OCR is enabled.  The index remembers the
        ocr_mode its PDFs were extracted with.  An enabled mode is recorded
        only after a full sync (such as the first sync of a ``seekr reindex``)
        that met no PDFs indexed before OCR and had a working OCR backend for
        every page that needed one; anything less leaves the record alone so
        the hint stays accurate once a backend is installed.
        """
        mode = self.cfg.ocr_mode
        try:
            stored = self.store.get_meta_value(_PDF_OCR_META) or "off"
            stale = mode != "off" and stored == "off"
            if stale and self._unchanged_pdfs:
                count = self._unchanged_pdfs
                message = (
                    f'ocr_mode = "{mode}" applies only to new or changed PDFs; '
                    f"{count} unchanged PDF(s) indexed without OCR were not re-read; "
                    "run `seekr reindex` with an OCR backend installed to OCR their "
                    "scanned pages"
                )
                report.warnings.append((where, message))
            elif (
                full_sync
                and (stored == "off") != (mode == "off")
                and (mode == "off" or ocr_complete)
            ):
                self.store.set_meta_value(_PDF_OCR_META, mode)
        except Exception as exc:  # OCR bookkeeping must not hide the report.
            report.warnings.append(
                (str(self.cfg.db_path), f"could not record OCR state: {_error_text(exc)}")
            )
        finally:
            self._unchanged_pdfs = 0

    def relabel_if_needed(self) -> bool:
        """Recompute stored labels when label-affecting configuration changed."""
        sig = labels_signature(
            self._resolved_roots, self.cfg.week_pattern, self.cfg.course_structure
        )
        if self.store.get_meta_value("labels_signature") == sig:
            return False
        with self.store.transaction(write=True):
            paths = self.store.list_paths()
            if paths:
                labels: list[tuple[str, str | None, int | None]] = []
                for raw_path in paths:
                    lbl = self.label(Path(raw_path))
                    labels.append((raw_path, lbl.module, lbl.week))
                self.store.set_document_labels(labels)
            self.store.set_meta_value("labels_signature", sig)
        return True

    def index_path(self, path: Path) -> IndexResult:
        """Index one path, recording failures instead of raising them."""
        outcome = self._index_path(Path(path))
        self._last_outcome = outcome
        return outcome.result

    def remove_path(self, path: Path) -> None:
        """Remove one indexed document.  A missing row is a no-op."""
        resolved, _ = self._resolve(Path(path))
        if resolved is not None:
            self.store.delete_document(str(resolved))

    def move_path(self, src: Path, dst: Path) -> IndexResult:
        """Move an indexed document after a watcher move event.

        The source document and its vectors are retained until the destination
        has been prepared successfully.  An unchanged ordinary rename is a
        metadata-only operation with no embedding calls.
        """
        outcome = self._move_path(Path(src), Path(dst))
        self._last_outcome = outcome
        return outcome.result

    def sync(
        self,
        roots: list[Path],
        *,
        on_file: Callable[[Path], None] | None = None,
    ) -> SyncReport:
        """Index every supported file below *roots*, then prune vanished files."""
        started = time.monotonic()
        log_event(_LOGGER, logging.INFO, "indexer.sync.start", roots=len(roots))
        report = SyncReport()
        seen: set[str] = set()
        healthy_roots: list[Path] = []
        self._racy_cutoff_ns = self._load_racy_cutoff()
        if self._ocr is not None:
            self._ocr.take_summary()  # Count only pages skipped during this sync.
        self._unchanged_pdfs = 0

        try:
            try:
                self.relabel_if_needed()
            except Exception as exc:
                report.errors.append(
                    (
                        str(self.cfg.db_path),
                        f"cannot relabel documents: {_error_text(exc)}",
                    )
                )

            for raw_root in list(roots):
                root, issue = self._resolve(Path(raw_root))
                if root is None:
                    report.errors.append((str(raw_root), issue or "cannot resolve root"))
                    continue
                try:
                    root_stat = root.stat()
                except FileNotFoundError as exc:
                    report.errors.append(
                        (str(root), f"root is missing or offline: {_error_text(exc)}")
                    )
                    continue
                except OSError as exc:
                    report.errors.append(
                        (str(root), f"cannot stat root: {_error_text(exc)}")
                    )
                    continue

                if stat_module.S_ISREG(root_stat.st_mode):
                    self._index_walked_file(root, root, seen, report, on_file=on_file)
                    healthy_roots.append(root)
                elif stat_module.S_ISDIR(root_stat.st_mode):
                    walk_ok = self._sync_dir_root(root, seen, report, on_file=on_file)
                    if walk_ok:
                        healthy_roots.append(root)
                else:
                    report.errors.append(
                        (str(root), "root is not a regular file or directory")
                    )

            for root in self._unique_roots(healthy_roots):
                self._prune_root(root, seen, report)
        finally:
            self._racy_cutoff_ns = None
            first_root = healthy_roots[0] if healthy_roots else (roots[0] if roots else "")
            if report.missing_grammars:
                report.missing_grammars = dict(sorted(report.missing_grammars.items()))
                report.warnings.append(
                    (
                        str(first_root),
                        grammar_summary_message(report.missing_grammars),
                    )
                )
            ocr_summary = self._ocr.take_summary() if self._ocr is not None else None
            if ocr_summary is not None:
                report.warnings.append((str(first_root), ocr_summary))
            self._finish_pdf_ocr_state(
                report,
                str(first_root),
                full_sync=self._is_full_sync(roots, healthy_roots),
                ocr_complete=ocr_summary is None,
            )
            self._last_report = report
            try:
                self.store.set_last_error_count(len(report.errors))
            except Exception as exc:  # Persisting diagnostics must not hide the report.
                report.warnings.append(
                    (
                        str(self.cfg.db_path),
                        f"could not persist last error count: {_error_text(exc)}",
                    )
                )
            log_event(
                _LOGGER,
                logging.INFO,
                "indexer.sync.done",
                added=report.added,
                updated=report.updated,
                unchanged=report.unchanged,
                removed=report.removed,
                skipped=report.skipped,
                errors=len(report.errors),
                warnings=len(report.warnings),
                elapsed_ms=round((time.monotonic() - started) * 1000.0, 2),
            )
        return report

    # -- scanning ----------------------------------------------------------

    def _walk_root(self, root: Path, report: SyncReport) -> tuple[list[Path], bool]:
        files: list[Path] = []
        walk_ok = True

        def onerror(exc: OSError) -> None:
            nonlocal walk_ok
            walk_ok = False
            filename = getattr(exc, "filename", None) or str(root)
            report.errors.append(
                (str(filename), f"cannot read directory: {_error_text(exc)}")
            )

        try:
            for dirpath, dirnames, filenames in os.walk(
                root, topdown=True, onerror=onerror, followlinks=False
            ):
                # os.walk lists symlinked directories in dirnames even when it
                # does not follow them; drop them so loops and escapes stay out.
                dirnames[:] = [
                    name for name in dirnames if not os.path.islink(os.path.join(dirpath, name))
                ]
                for name in filenames:
                    files.append(_canonical_walked(Path(dirpath) / name))
        except OSError as exc:
            walk_ok = False
            report.errors.append((str(root), f"cannot walk root: {_error_text(exc)}"))

        files.sort(key=lambda item: str(item))
        return files, walk_ok

    def _sync_dir_root(
        self,
        root: Path,
        seen: set[str],
        report: SyncReport,
        *,
        on_file: Callable[[Path], None] | None = None,
    ) -> bool:
        docs_cache: dict[str, DocRow] | None = None
        get_meta = getattr(self.store, "get_documents_metadata", None)
        if callable(get_meta):
            try:
                docs_cache = dict(get_meta(str(root)))
            except Exception:
                docs_cache = None

        files, walk_ok = self._walk_root(root, report)
        gitignore_rules = _load_gitignore_rules(root)
        pending: list[_PreparedFile] = []
        pending_chunks = 0

        for file_path in files:
            if _is_gitignored(file_path, root, gitignore_rules):
                report.skipped += 1
                continue
            if self._is_ignored(file_path, root):
                report.skipped += 1
                continue

            resolved, key, before_opt = self._resolve_walked_entry(
                file_path, root, seen, report, on_file=on_file
            )
            if resolved is None or key is None:
                continue

            prepared = None
            outcome = None
            notify_file = False
            try:
                kind = kind_for(resolved)
                if kind is None:
                    _warn_if_legacy_office(resolved, key, report.warnings)
                    report.skipped += 1
                    continue
                notify_file = True

                if before_opt is not None:
                    if before_opt.st_size > self.cfg.max_file_bytes:
                        report.warnings.append(
                            (
                                key,
                                f"file is larger than max_file_bytes ({self.cfg.max_file_bytes}); skipped",
                            )
                        )
                        report.skipped += 1
                        continue
                    try:
                        doc = (
                            docs_cache.get(key)
                            if docs_cache is not None
                            else self.store.get_document(key)
                        )
                    except Exception as exc:
                        report.errors.append(
                            (key, f"cannot read document metadata: {_error_text(exc)}")
                        )
                        continue
                    if (
                        doc is not None
                        and (doc.mtime_ns, doc.size) == _signature(before_opt)
                        and doc.kind == kind
                        and self._signature_trusted(doc)
                    ):
                        report.unchanged += 1
                        self._note_unchanged(kind)
                        continue

                prepared, outcome = self._prepare_resolved_path(
                    resolved,
                    key,
                    kind,
                    initial_stat=before_opt,
                    docs_cache=docs_cache,
                )
            except FileNotFoundError:
                tmp_outcome = _Outcome(result="skipped")
                tmp_outcome.result = self._remove_vanished(resolved, tmp_outcome)
                self._merge_outcome(report, tmp_outcome)
                continue
            except Exception as exc:  # Isolate every malformed or unreadable file.
                report.skipped += 1
                report.errors.append((key, _error_text(exc)))
                continue
            finally:
                if notify_file and on_file is not None:
                    on_file(resolved)

            if outcome is not None:
                self._merge_outcome(report, outcome)
                continue

            assert prepared is not None
            pending.append(prepared)
            pending_chunks += len(prepared.chunks)
            if len(pending) >= _SYNC_BATCH_FILES or pending_chunks >= _SYNC_BATCH_CHUNKS:
                self._flush_batch(pending, report, docs_cache=docs_cache)
                pending.clear()
                pending_chunks = 0

        if pending:
            self._flush_batch(pending, report, docs_cache=docs_cache)
        return walk_ok

    def _resolve_walked_entry(
        self,
        path: Path,
        root: Path,
        seen: set[str],
        report: SyncReport,
        *,
        on_file: Callable[[Path], None] | None = None,
    ) -> tuple[Path | None, str | None, os.stat_result | None]:
        try:
            lstat_res = os.lstat(path)
        except OSError:
            resolved, issue = self._resolve(path)
            if resolved is None:
                report.skipped += 1
                report.warnings.append((str(path), issue or "cannot resolve path"))
                return None, None, None
            if not _is_within(resolved, root):
                report.skipped += 1
                report.warnings.append(
                    (str(path), "path resolves outside the indexed root; skipped")
                )
                return None, None, None
            self._index_resolved_walked_file(
                resolved, seen, report, on_file=on_file
            )
            return None, None, None

        if stat_module.S_ISLNK(lstat_res.st_mode):
            resolved, issue = self._resolve(path)
            if resolved is None:
                report.skipped += 1
                report.warnings.append((str(path), issue or "cannot resolve path"))
                return None, None, None
            if not _is_within(resolved, root):
                report.skipped += 1
                report.warnings.append(
                    (str(path), "path resolves outside the indexed root; skipped")
                )
                return None, None, None
            key = str(resolved)
            if key in seen:
                return None, None, None
            seen.add(key)
            if self._is_ignored(resolved):
                report.skipped += 1
                return None, None, None
            return resolved, key, None

        if not stat_module.S_ISREG(lstat_res.st_mode):
            key = str(path)
            if key not in seen:
                seen.add(key)
                report.skipped += 1
            return None, None, None

        key = str(path)
        if key in seen:
            return None, None, None
        seen.add(key)
        return path, key, lstat_res

    def _index_resolved_walked_file(
        self,
        resolved: Path,
        seen: set[str],
        report: SyncReport,
        *,
        on_file: Callable[[Path], None] | None = None,
    ) -> None:
        key = str(resolved)
        if key in seen:
            return
        seen.add(key)
        if self._is_ignored(resolved):
            report.skipped += 1
            return
        if kind_for(resolved) is None:
            _warn_if_legacy_office(resolved, key, report.warnings)
            report.skipped += 1
            return
        try:
            self._merge_outcome(report, self._index_path(resolved))
        finally:
            if on_file is not None:
                on_file(resolved)

    def _index_walked_file(
        self,
        path: Path,
        root: Path,
        seen: set[str],
        report: SyncReport,
        *,
        on_file: Callable[[Path], None] | None = None,
    ) -> None:
        if self._is_ignored(path, root):
            report.skipped += 1
            return

        resolved, issue = self._resolve(path)
        if resolved is None:
            report.skipped += 1
            report.warnings.append((str(path), issue or "cannot resolve path"))
            return
        if not _is_within(resolved, root):
            report.skipped += 1
            report.warnings.append(
                (str(path), "path resolves outside the indexed root; skipped")
            )
            return

        self._index_resolved_walked_file(resolved, seen, report, on_file=on_file)

    def _prune_root(self, root: Path, seen: set[str], report: SyncReport) -> None:
        try:
            indexed_paths = self.store.list_paths(str(root))
        except Exception as exc:
            report.errors.append(
                (str(root), f"cannot list indexed paths: {_error_text(exc)}")
            )
            return

        for doc_path in indexed_paths:
            candidate = Path(doc_path)
            if doc_path in seen or not _is_within(candidate, root):
                continue
            try:
                os.lstat(candidate)
            except FileNotFoundError:
                try:
                    self.store.delete_document(doc_path)
                except Exception as exc:
                    report.errors.append(
                        (doc_path, f"cannot remove vanished document: {_error_text(exc)}")
                    )
                else:
                    report.removed += 1
            except OSError as exc:
                # Permission problems and transient I/O errors must never be
                # interpreted as deletion.
                report.warnings.append(
                    (doc_path, f"cannot verify path ({_error_text(exc)}); keeping document")
                )

    @staticmethod
    def _unique_roots(roots: list[Path]) -> list[Path]:
        unique: list[Path] = []
        for root in roots:
            if root not in unique:
                unique.append(root)
        return unique

    # -- one-file indexing -------------------------------------------------

    def _index_path(self, raw_path: Path, *, force: bool = False) -> _Outcome:
        outcome = _Outcome(result="skipped")
        try:
            return self._index_path_attempts(Path(raw_path), outcome, force=force)
        except FileNotFoundError:
            outcome.result = self._remove_vanished(Path(raw_path), outcome)
            return outcome
        except Exception as exc:  # Isolate every malformed or unreadable file.
            outcome.result = "skipped"
            outcome.errors.append((str(raw_path), _error_text(exc)))
            return outcome

    def _index_path_attempts(
        self, raw_path: Path, outcome: _Outcome, *, force: bool = False
    ) -> _Outcome:
        path, issue = self._resolve(raw_path)
        if path is None:
            outcome.warnings.append((str(raw_path), issue or "cannot resolve path"))
            return outcome
        key = str(path)

        if self._is_ignored(path):
            return outcome
        kind = kind_for(path)
        if kind is None:
            _warn_if_legacy_office(path, key, outcome.warnings)
            return outcome

        prepared, early = self._prepare_resolved_path(path, key, kind, force=force)
        if early is not None:
            return early
        assert prepared is not None
        return self._commit_prepared_file(prepared)

    def _prepare_resolved_path(
        self,
        path: Path,
        key: str,
        kind: str,
        *,
        initial_stat: os.stat_result | None = None,
        docs_cache: dict[str, DocRow] | None = None,
        force: bool = False,
    ) -> tuple[_PreparedFile | None, _Outcome | None]:
        outcome = _Outcome(result="skipped")
        for attempt in range(MAX_FILE_ATTEMPTS):
            if attempt == 0 and initial_stat is not None:
                before = initial_stat
            else:
                try:
                    before = path.stat()
                except FileNotFoundError:
                    outcome.result = self._remove_vanished(
                        path, outcome, docs_cache=docs_cache
                    )
                    return None, outcome
                except OSError as exc:
                    if _is_symlink_loop(exc):
                        outcome.warnings.append(
                            (str(path), f"symlink loop; skipped: {_error_text(exc)}")
                        )
                    else:
                        outcome.errors.append(
                            (str(path), f"cannot stat file: {_error_text(exc)}")
                        )
                    return None, outcome

            if not stat_module.S_ISREG(before.st_mode):
                return None, outcome
            if before.st_size > self.cfg.max_file_bytes:
                outcome.warnings.append(
                    (
                        str(path),
                        f"file is larger than max_file_bytes ({self.cfg.max_file_bytes}); skipped",
                    )
                )
                return None, outcome

            try:
                if docs_cache is not None and attempt == 0:
                    doc = docs_cache.get(key)
                else:
                    doc = self.store.get_document(key)
            except Exception as exc:
                outcome.errors.append(
                    (str(path), f"cannot read document metadata: {_error_text(exc)}")
                )
                return None, outcome

            signature = _signature(before)
            if (
                not force
                and doc is not None
                and (doc.mtime_ns, doc.size) == signature
                and doc.kind == kind
                and self._signature_trusted(doc)
            ):
                outcome.result = "unchanged"
                self._note_unchanged(kind)
                return None, outcome

            try:
                sha256 = self._sha256_file(path)
            except FileNotFoundError:
                outcome.result = self._remove_vanished(
                    path, outcome, docs_cache=docs_cache
                )
                return None, outcome
            except OSError as exc:
                self._record_read_error(path, exc, outcome, "cannot hash file")
                return None, outcome

            if doc is not None and doc.sha256 == sha256 and doc.kind == kind:
                after = self._restat_after_read(path, outcome, docs_cache=docs_cache)
                if after is None:
                    return None, outcome
                if signature != _signature(after):
                    continue
                label = self.label(path)
                try:
                    with self.store.transaction(write=True):
                        doc_id = self._upsert_document(
                            key,
                            before.st_mtime_ns,
                            before.st_size,
                            sha256,
                            kind,
                            label,
                        )
                except Exception as exc:
                    outcome.errors.append(
                        (str(path), f"cannot update metadata: {_error_text(exc)}")
                    )
                    return None, outcome
                if docs_cache is not None:
                    docs_cache[key] = DocRow(
                        id=doc_id,
                        path=key,
                        mtime_ns=before.st_mtime_ns,
                        size=before.st_size,
                        sha256=sha256,
                        kind=kind,
                        module=label.module,
                        week=label.week,
                    )
                outcome.result = "unchanged"
                self._note_unchanged(kind)
                return None, outcome

            try:
                if self._ocr is not None and kind == "pdf":
                    extraction = extract(path, kind, ocr=self._ocr)
                else:
                    extraction = extract(path, kind)
            except FileNotFoundError:
                outcome.result = self._remove_vanished(
                    path, outcome, docs_cache=docs_cache
                )
                return None, outcome
            except ExtractionError as exc:
                outcome.errors.append((str(path), _error_text(exc)))
                return None, outcome
            except (OSError, UnicodeError) as exc:
                self._record_read_error(path, exc, outcome, "cannot read file")
                return None, outcome
            except Exception as exc:
                outcome.errors.append(
                    (str(path), f"extraction failed: {_error_text(exc)}")
                )
                return None, outcome

            after = self._restat_after_read(path, outcome, docs_cache=docs_cache)
            if after is None:
                return None, outcome
            if signature != _signature(after):
                continue
            if after.st_size > self.cfg.max_file_bytes:
                outcome.warnings.append(
                    (
                        str(path),
                        f"file is larger than max_file_bytes ({self.cfg.max_file_bytes}); skipped",
                    )
                )
                return None, outcome

            try:
                specs, chunk_warnings, missing_grammars = self._make_chunks(
                    kind, extraction, path
                )
            except Exception as exc:
                outcome.errors.append(
                    (str(path), f"chunking failed: {_error_text(exc)}")
                )
                return None, outcome

            file_warnings = [
                *((str(path), warning) for warning in extraction.warnings),
                *((str(path), warning) for warning in chunk_warnings),
            ]
            chunk_pairs = [
                (spec, text_sha(spec.text))  # type: ignore[attr-defined]
                for spec in specs
            ]
            return (
                _PreparedFile(
                    key=key,
                    path=path,
                    kind=kind,
                    after_stat=after,
                    sha256=sha256,
                    existed=doc is not None,
                    chunks=chunk_pairs,
                    warnings=file_warnings,
                    missing_grammars=missing_grammars,
                    label=self.label(path),
                ),
                None,
            )

        outcome.errors.append(
            (
                str(path),
                f"file kept changing while indexing; gave up after {MAX_FILE_ATTEMPTS} attempts",
            )
        )
        return None, outcome

    def _flush_batch(
        self,
        batch: list[_PreparedFile],
        report: SyncReport,
        *,
        docs_cache: dict[str, DocRow] | None = None,
    ) -> None:
        all_pairs = [pair for item in batch for pair in item.chunks]
        try:
            found = self._resolve_chunk_vectors(all_pairs)
        except Exception:
            for item in batch:
                self._merge_outcome(
                    report,
                    self._commit_prepared_file(item, docs_cache=docs_cache),
                )
            return

        prepared_writes = [
            (
                item,
                [
                    StoredChunk(spec=spec, text_sha=sha, vector=found[sha])
                    for spec, sha in item.chunks
                ],
            )
            for item in batch
        ]

        written_docs: list[tuple[str, DocRow]] = []
        try:
            with self.store.transaction(write=True):
                for item, stored in prepared_writes:
                    doc_id = self._upsert_document(
                        item.key,
                        item.after_stat.st_mtime_ns,
                        item.after_stat.st_size,
                        item.sha256,
                        item.kind,
                        item.label,
                    )
                    self.store.replace_chunks(doc_id, stored)
                    written_docs.append(
                        (
                            item.key,
                            DocRow(
                                id=doc_id,
                                path=item.key,
                                mtime_ns=item.after_stat.st_mtime_ns,
                                size=item.after_stat.st_size,
                                sha256=item.sha256,
                                kind=item.kind,
                                module=item.label.module,
                                week=item.label.week,
                            ),
                        )
                    )
        except Exception:
            for item, stored in prepared_writes:
                self._merge_outcome(
                    report,
                    self._write_prepared_single(item, stored, docs_cache=docs_cache),
                )
            return

        if docs_cache is not None:
            for key, row in written_docs:
                docs_cache[key] = row
        for item in batch:
            if item.existed:
                report.updated += 1
            else:
                report.added += 1
            report.warnings.extend(item.warnings)
            _record_missing_grammars(report.missing_grammars, item.missing_grammars)

    def _commit_prepared_file(
        self,
        prepared: _PreparedFile,
        *,
        docs_cache: dict[str, DocRow] | None = None,
    ) -> _Outcome:
        outcome = _Outcome(result="skipped")
        try:
            found = self._resolve_chunk_vectors(prepared.chunks)
        except Exception as exc:
            outcome.errors.append(
                (prepared.key, f"cannot prepare chunks: {_error_text(exc)}")
            )
            return outcome
        stored = [
            StoredChunk(spec=spec, text_sha=sha, vector=found[sha])
            for spec, sha in prepared.chunks
        ]
        return self._write_prepared_single(prepared, stored, docs_cache=docs_cache)

    def _load_racy_cutoff(self) -> int:
        """Return the mtime at or above which a stored signature is not trusted."""
        try:
            raw = self.store.get_meta_value(_LAST_WRITE_META)
        except Exception:  # an unreadable marker: hash rather than guess
            return -(2**63)
        if raw is None:
            # An index from before the marker existed: trust signatures, as
            # earlier versions did, until the next write records one.
            return 2**63
        try:
            return int(raw) - _RACY_WINDOW_NS
        except (TypeError, ValueError):
            return -(2**63)

    def _signature_trusted(self, doc: DocRow) -> bool:
        cutoff = self._racy_cutoff_ns
        if cutoff is None:
            cutoff = self._load_racy_cutoff()
        return doc.mtime_ns < cutoff

    def _upsert_document(
        self,
        path: str,
        mtime_ns: int,
        size: int,
        sha256: str,
        kind: str,
        label: CourseLabel,
    ) -> int:
        doc_id = self._upsert_document_row(path, mtime_ns, size, sha256, kind, label)
        self.store.set_meta_value(_LAST_WRITE_META, str(time.time_ns()))
        return doc_id

    def _upsert_document_row(
        self,
        path: str,
        mtime_ns: int,
        size: int,
        sha256: str,
        kind: str,
        label: CourseLabel,
    ) -> int:
        try:
            return self.store.upsert_document(
                path,
                mtime_ns,
                size,
                sha256,
                kind,
                module=label.module,
                week=label.week,
            )
        except TypeError as exc:
            message = str(exc)
            if "unexpected keyword argument" not in message or not any(
                name in message for name in ("'module'", "'week'")
            ):
                raise
            doc_id = self.store.upsert_document(path, mtime_ns, size, sha256, kind)
            set_labels = getattr(self.store, "set_document_labels", None)
            if callable(set_labels):
                set_labels([(path, label.module, label.week)])
            return doc_id

    def _write_prepared_single(
        self,
        prepared: _PreparedFile,
        stored: list[StoredChunk],
        *,
        docs_cache: dict[str, DocRow] | None = None,
    ) -> _Outcome:
        outcome = _Outcome(result="skipped")
        try:
            with self.store.transaction(write=True):
                doc_id = self._upsert_document(
                    prepared.key,
                    prepared.after_stat.st_mtime_ns,
                    prepared.after_stat.st_size,
                    prepared.sha256,
                    prepared.kind,
                    prepared.label,
                )
                self.store.replace_chunks(doc_id, stored)
        except Exception as exc:
            outcome.errors.append(
                (prepared.key, f"cannot write document: {_error_text(exc)}")
            )
            return outcome
        if docs_cache is not None:
            docs_cache[prepared.key] = DocRow(
                id=doc_id,
                path=prepared.key,
                mtime_ns=prepared.after_stat.st_mtime_ns,
                size=prepared.after_stat.st_size,
                sha256=prepared.sha256,
                kind=prepared.kind,
                module=prepared.label.module,
                week=prepared.label.week,
            )
        outcome.result = "updated" if prepared.existed else "added"
        outcome.warnings.extend(prepared.warnings)
        outcome.missing_grammars.extend(prepared.missing_grammars)
        return outcome

    def _restat_after_read(
        self,
        path: Path,
        outcome: _Outcome,
        *,
        docs_cache: dict[str, DocRow] | None = None,
    ) -> os.stat_result | None:
        try:
            return path.stat()
        except FileNotFoundError:
            outcome.result = self._remove_vanished(
                path, outcome, docs_cache=docs_cache
            )
            return None
        except OSError as exc:
            self._record_read_error(path, exc, outcome, "cannot re-stat file")
            return None

    def _record_read_error(
        self, path: Path, exc: OSError, outcome: _Outcome, action: str
    ) -> None:
        if _is_symlink_loop(exc):
            outcome.warnings.append(
                (str(path), f"symlink loop; skipped: {_error_text(exc)}")
            )
        else:
            outcome.errors.append((str(path), f"{action}: {_error_text(exc)}"))

    def _remove_vanished(
        self,
        path: Path,
        outcome: _Outcome,
        *,
        docs_cache: dict[str, DocRow] | None = None,
    ) -> IndexResult:
        resolved, issue = self._resolve(path)
        if resolved is None:
            outcome.warnings.append((str(path), issue or "cannot resolve path"))
            return "skipped"
        key = str(resolved)
        if docs_cache is not None:
            docs_cache.pop(key, None)
        try:
            if self.store.get_document(key) is not None:
                self.store.delete_document(key)
            return "removed"
        except Exception as exc:
            outcome.errors.append(
                (str(path), f"cannot remove vanished file: {_error_text(exc)}")
            )
            return "skipped"

    def _make_chunks(
        self, kind: str, extraction: object, path: Path
    ) -> tuple[list[object], list[str], tuple[str, ...]]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            specs = chunk(
                kind,
                extraction.units,  # type: ignore[attr-defined]
                self.cfg,
                language=language_for(path) if kind == "code" else None,
            )
        chunk_warnings: list[str] = []
        missing_languages: list[str] = []
        seen_languages: set[str] = set()
        for item in caught:
            if isinstance(item.message, MissingGrammarWarning):
                lang = item.message.language
                if lang not in seen_languages:
                    seen_languages.add(lang)
                    missing_languages.append(lang)
            elif issubclass(item.category, ChunkingWarning):
                chunk_warnings.append(str(item.message))
        return list(specs), chunk_warnings, tuple(missing_languages)

    def _resolve_chunk_vectors(
        self, chunk_pairs: list[tuple[object, str]]
    ) -> dict[str, object]:
        ordered_shas: list[str] = []
        sha_texts: dict[str, str] = {}
        for spec, sha in chunk_pairs:
            if sha not in sha_texts:
                sha_texts[sha] = spec.text  # type: ignore[attr-defined]
                ordered_shas.append(sha)

        if not ordered_shas:
            return {}

        found: dict[str, object] = {}
        find_many = getattr(self.store, "find_vectors_by_text_shas", None)
        if callable(find_many):
            try:
                found = dict(find_many(ordered_shas))
            except Exception as exc:
                raise RuntimeError(f"vector lookup failed: {_error_text(exc)}") from exc
        else:
            for sha in ordered_shas:
                try:
                    vector = self.store.find_vector_by_text_sha(sha)
                except Exception as exc:
                    raise RuntimeError(f"vector lookup failed: {_error_text(exc)}") from exc
                if vector is not None:
                    found[sha] = vector

        missing_shas = [sha for sha in ordered_shas if sha not in found]
        if missing_shas:
            missing_texts = [sha_texts[sha] for sha in missing_shas]
            try:
                vectors = self.embedder.embed_documents(missing_texts)
            except Exception as exc:
                raise RuntimeError(f"embedding failed: {_error_text(exc)}") from exc
            try:
                vector_count = len(vectors)  # type: ignore[arg-type]
            except TypeError as exc:
                raise RuntimeError("embedder returned a batch without a length") from exc
            if vector_count != len(missing_texts):
                raise RuntimeError(
                    "embedder returned "
                    f"{vector_count} vectors for {len(missing_texts)} texts"
                )
            for index, sha in enumerate(missing_shas):
                found[sha] = vectors[index]  # type: ignore[index]

        return found

    def _prepare_chunks(self, specs: list[object]) -> list[StoredChunk]:
        chunk_pairs = [
            (spec, text_sha(spec.text))  # type: ignore[attr-defined]
            for spec in specs
        ]
        found = self._resolve_chunk_vectors(chunk_pairs)
        return [
            StoredChunk(spec=spec, text_sha=sha, vector=found[sha])
            for spec, sha in chunk_pairs
        ]

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(_READ_BLOCK), b""):
                digest.update(block)
        return digest.hexdigest()

    # -- rename / move -----------------------------------------------------

    def _remove_moved_source(
        self, src_path: Path, src_key: str, outcome: _Outcome
    ) -> _Outcome:
        """Drop the old row for a completed move whose destination is unusable."""
        try:
            self.store.delete_document(src_key)
        except Exception as exc:
            outcome.errors.append(
                (str(src_path), f"cannot remove moved source: {_error_text(exc)}")
            )
            return outcome
        outcome.result = "removed"
        return outcome

    def _move_path(self, src: Path, dst: Path) -> _Outcome:
        outcome = _Outcome(result="skipped")
        try:
            return self._move_path_attempts(src, dst, outcome)
        except Exception as exc:
            outcome.result = "skipped"
            outcome.errors.append((str(src), f"move failed: {_error_text(exc)}"))
            return outcome

    def _move_path_attempts(
        self, src: Path, dst: Path, outcome: _Outcome
    ) -> _Outcome:
        src_resolved, src_issue = self._resolve(src)
        dst_resolved, dst_issue = self._resolve(dst)
        if src_resolved is None:
            outcome.warnings.append((str(src), src_issue or "cannot resolve source"))
            return outcome
        if dst_resolved is None:
            outcome.warnings.append((str(dst), dst_issue or "cannot resolve destination"))
            return outcome

        src_key = str(src_resolved)
        dst_key = str(dst_resolved)
        if src_key == dst_key:
            return self._index_path(dst_resolved)

        try:
            src_doc = self.store.get_document(src_key)
        except Exception as exc:
            outcome.errors.append(
                (str(src), f"cannot read source metadata: {_error_text(exc)}")
            )
            return outcome
        if src_doc is None:
            return self._index_path(dst_resolved)

        if self._is_ignored(dst_resolved):
            # The move completed, so the source path no longer exists.  An
            # ignored destination must not leave the old path searchable.
            return self._remove_moved_source(src_resolved, src_key, outcome)
        dst_kind = kind_for(dst_resolved)
        if dst_kind is None:
            _warn_if_legacy_office(dst_resolved, dst_key, outcome.warnings)
            return self._remove_moved_source(src_resolved, src_key, outcome)

        dst_stat: os.stat_result | None = None
        for attempt in range(MAX_FILE_ATTEMPTS):
            try:
                dst_stat = dst_resolved.stat()
            except FileNotFoundError:
                if attempt + 1 >= MAX_FILE_ATTEMPTS:
                    outcome.warnings.append(
                        (
                            str(dst),
                            "destination is missing; removing stale source document",
                        )
                    )
                    return self._remove_moved_source(
                        src_resolved, src_key, outcome
                    )
                continue
            except OSError as exc:
                outcome.errors.append(
                    (str(dst), f"cannot stat destination: {_error_text(exc)}")
                )
                return outcome
            break
        assert dst_stat is not None

        if not stat_module.S_ISREG(dst_stat.st_mode):
            return self._remove_moved_source(src_resolved, src_key, outcome)
        if dst_stat.st_size > self.cfg.max_file_bytes:
            outcome.warnings.append(
                (
                    str(dst),
                    (
                        f"destination is larger than max_file_bytes "
                        f"({self.cfg.max_file_bytes}); removing stale source document"
                    ),
                )
            )
            return self._remove_moved_source(src_resolved, src_key, outcome)

        try:
            dst_doc = self.store.get_document(dst_key)
        except Exception as exc:
            outcome.errors.append(
                (str(dst), f"cannot read destination metadata: {_error_text(exc)}")
            )
            return outcome

        try:
            dst_sha = self._sha256_file(dst_resolved)
        except FileNotFoundError:
            outcome.warnings.append(
                (str(dst), "destination vanished; removing stale source document")
            )
            return self._remove_moved_source(src_resolved, src_key, outcome)
        except OSError as exc:
            outcome.errors.append(
                (str(dst), f"cannot hash destination: {_error_text(exc)}")
            )
            return outcome

        same_content_and_kind = (
            src_doc.sha256 == dst_sha
            and src_doc.kind == dst_kind
            and self._same_chunking_language(src_doc.path, dst_resolved, dst_kind)
        )
        dst_label = self.label(dst_resolved)

        if same_content_and_kind and dst_doc is None:
            try:
                with self.store.transaction(write=True):
                    self.store.move_document(
                        src_key,
                        dst_key,
                        mtime_ns=dst_stat.st_mtime_ns,
                        size=dst_stat.st_size,
                    )
                    self.store.set_document_labels(
                        [(dst_key, dst_label.module, dst_label.week)]
                    )
            except KeyError:
                return self._index_path(dst_resolved)
            except ValueError:
                # A destination row appeared concurrently; re-index it below
                # so the newest file content wins.
                pass
            except Exception as exc:
                outcome.errors.append(
                    (str(dst), f"cannot move document: {_error_text(exc)}")
                )
                return outcome
            else:
                outcome.result = "unchanged"
                return outcome

        if (
            same_content_and_kind
            and dst_doc is not None
            and dst_doc.sha256 == dst_sha
            and dst_doc.kind == dst_kind
        ):
            try:
                with self.store.transaction(write=True):
                    self._upsert_document(
                        dst_key,
                        dst_stat.st_mtime_ns,
                        dst_stat.st_size,
                        dst_doc.sha256,
                        dst_doc.kind,
                        dst_label,
                    )
                    self.store.delete_document(src_key)
            except Exception as exc:
                outcome.errors.append(
                    (str(dst), f"cannot finalise move: {_error_text(exc)}")
                )
                return outcome
            outcome.result = "removed"
            return outcome

        # Destination content or kind differs: prepare it while the source
        # document (and therefore its vectors) still exists for chunk reuse.
        # If a stale destination row claims a different hash but the file still
        # happens to match its old stat, force a real re-read rather than
        # trusting the metadata cache.
        stale_destination = dst_doc is not None and dst_doc.sha256 != dst_sha
        destination = self._index_path(dst_resolved, force=stale_destination)
        if destination.result not in {"added", "updated", "unchanged"}:
            return destination

        try:
            self.store.delete_document(src_key)
        except Exception as exc:
            destination.errors.append(
                (str(src), f"destination prepared but source cleanup failed: {_error_text(exc)}")
            )
        return destination

    # -- path helpers ------------------------------------------------------

    @staticmethod
    def _same_chunking_language(
        old_path: str, new_path: Path, kind: str
    ) -> bool:
        if kind != "code":
            return True
        return language_for(Path(old_path)) == language_for(new_path)

    @staticmethod
    def _resolve(path: Path) -> tuple[Path | None, str | None]:
        try:
            expanded = Path(path).expanduser()
        except (OSError, RuntimeError) as exc:
            return None, f"cannot expand path: {_error_text(exc)}"
        try:
            # On Linux this is exactly Path.resolve(); macOS also applies NFC.
            return Path(pathnorm.canonical_path(expanded)), None
        except (OSError, RuntimeError) as exc:
            return None, f"cannot resolve path: {_error_text(exc)}"

    def _is_ignored(self, path: Path, root: Path | None = None) -> bool:
        self._compile_ignore_patterns()
        return _is_ignored_compiled(
            path, root, self._ignore_exact_parts, self._ignore_glob_patterns
        )

    @staticmethod
    def _merge_outcome(report: SyncReport, outcome: _Outcome) -> None:
        if outcome.result == "added":
            report.added += 1
        elif outcome.result == "updated":
            report.updated += 1
        elif outcome.result == "unchanged":
            report.unchanged += 1
        elif outcome.result == "removed":
            report.removed += 1
        else:
            report.skipped += 1
        report.errors.extend(outcome.errors)
        report.warnings.extend(outcome.warnings)
        _record_missing_grammars(report.missing_grammars, outcome.missing_grammars)
