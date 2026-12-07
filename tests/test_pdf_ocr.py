"""Tests for the optional, offline OCR fallback for scanned PDF pages."""

from __future__ import annotations

import dataclasses
import subprocess
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

from seekr import extract_documents
from seekr.config import Config, ConfigError, load_config
from seekr.doctor import DoctorProbes, run_doctor
from seekr.extract import ExtractionError, PdfOcr, extract
from seekr.indexer import Indexer
from test_indexer import FakeStore, RecordingEmbedder

pymupdf = pytest.importorskip("pymupdf")

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _words(prefix: str, count: int) -> str:
    return " ".join(f"{prefix}{index}" for index in range(count))


def _make_pdf(path: Path, pages: list[str | None]) -> Path:
    document = pymupdf.open()
    try:
        for page_text in pages:
            page = document.new_page()
            if page_text is not None:
                page.insert_textbox(pymupdf.Rect(72, 72, 540, 720), page_text, fontsize=11)
        document.save(path)
    finally:
        document.close()
    return path


class FakeOcr:
    """Records rendered page images and returns scripted text."""

    name = "fake"

    def __init__(self, texts: list[str | BaseException] | None = None) -> None:
        self.images: list[bytes] = []
        self._texts = list(texts or [])

    def recognize(self, image: bytes) -> str:
        self.images.append(image)
        if self._texts:
            item = self._texts.pop(0)
        else:
            item = f"recognized scanned words from image number {len(self.images)}"
        if isinstance(item, BaseException):
            raise item
        return item


def _no_backend(_mode: str) -> None:
    return None


_LANGS_OK = subprocess.CompletedProcess(
    args=[],
    returncode=0,
    stdout=b'List of available languages in "/usr/share/tessdata/" (2):\neng\nosd\n',
    stderr=b"",
)


def _fake_tesseract_run(langs: subprocess.CompletedProcess | BaseException = _LANGS_OK,
                        ocr_stdout: bytes = b"hello scanned page\n"):
    """Return a ``subprocess.run`` stand-in for a local tesseract executable."""

    def run(argv, *args, **kwargs):
        if "--list-langs" in argv:
            if isinstance(langs, BaseException):
                raise langs
            return langs
        return subprocess.CompletedProcess(
            args=argv, returncode=0, stdout=ocr_stdout, stderr=b""
        )

    return run


# -- configuration --------------------------------------------------------


def test_ocr_config_defaults_are_off_and_twenty_words() -> None:
    cfg = Config()

    assert cfg.ocr_mode == "off"
    assert cfg.ocr_min_words == 20


def test_ocr_config_loads_from_toml(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('ocr_mode = "auto"\nocr_min_words = 12\n', encoding="utf-8")

    cfg = load_config(path)

    assert cfg.ocr_mode == "auto"
    assert cfg.ocr_min_words == 12


@pytest.mark.parametrize("mode", ["off", "auto", "tesseract", "rapidocr"])
def test_ocr_mode_accepts_supported_values(mode: str) -> None:
    assert Config(ocr_mode=mode).ocr_mode == mode


@pytest.mark.parametrize("mode", ["", "AUTO", "easyocr", "on", 1, True, None])
def test_ocr_mode_rejects_unsupported_values(mode: object) -> None:
    with pytest.raises(ConfigError, match="ocr_mode"):
        Config(ocr_mode=mode)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", ["ocr_min_words = 0", "ocr_min_words = -3",
                                   "ocr_min_words = true", 'ocr_min_words = "20"',
                                   "ocr_min_words = 2.5", 'ocr_mode = "Auto"'])
def test_invalid_ocr_values_in_toml_raise_config_error(tmp_path: Path, value: str) -> None:
    path = tmp_path / "config.toml"
    path.write_text(value + "\n", encoding="utf-8")

    with pytest.raises(ConfigError, match=value.split(" ", 1)[0]):
        load_config(path)


def test_pdf_ocr_from_config_is_none_when_off() -> None:
    assert PdfOcr.from_config(Config()) is None

    ocr = PdfOcr.from_config(Config(ocr_mode="tesseract", ocr_min_words=7))

    assert ocr is not None
    assert ocr.mode == "tesseract"
    assert ocr.min_words == 7


# -- extraction -----------------------------------------------------------


def test_sparse_pages_are_ocred_and_keep_page_locators(tmp_path: Path) -> None:
    path = _make_pdf(
        tmp_path / "lecture.pdf", [_words("alpha", 25), None, _words("gamma", 5)]
    )
    backend = FakeOcr(["scanned slide two text", _words("ocr", 30)])

    result = extract(path, "pdf", ocr=PdfOcr("auto", backend=backend))

    assert [(unit.locator, unit.loc_start) for unit in result.units] == [
        ("p.1", 1.0),
        ("p.2", 2.0),
        ("p.3", 3.0),
    ]
    assert "alpha0" in result.units[0].text
    assert result.units[1].text == "scanned slide two text"
    assert result.units[2].text == _words("ocr", 30)
    assert len(backend.images) == 2
    assert all(image.startswith(_PNG_SIGNATURE) for image in backend.images)
    assert result.warnings == []


def test_pages_with_enough_embedded_words_skip_ocr_entirely(tmp_path: Path) -> None:
    path = _make_pdf(tmp_path / "text.pdf", [_words("alpha", 20), _words("beta", 40)])
    backend = FakeOcr()

    with mock.patch.object(
        pymupdf.Page, "get_pixmap", side_effect=AssertionError("must not render")
    ):
        result = extract(path, "pdf", ocr=PdfOcr("auto", backend=backend))

    assert [unit.locator for unit in result.units] == ["p.1", "p.2"]
    assert backend.images == []


def test_ocr_off_never_renders_pages(tmp_path: Path) -> None:
    path = _make_pdf(tmp_path / "scan.pdf", [None, _words("beta", 25)])

    with mock.patch.object(
        pymupdf.Page, "get_pixmap", side_effect=AssertionError("must not render")
    ):
        result = extract(path, "pdf")

    assert [unit.locator for unit in result.units] == ["p.2"]
    assert result.warnings == ["page 1 has no extractable text"]


def test_custom_min_words_threshold_and_embedded_text_wins_when_richer(
    tmp_path: Path,
) -> None:
    embedded = _words("alpha", 25)
    path = _make_pdf(tmp_path / "threshold.pdf", [embedded])
    backend = FakeOcr(["only three words"])

    result = extract(path, "pdf", ocr=PdfOcr("auto", min_words=30, backend=backend))

    assert len(backend.images) == 1
    assert [(unit.locator, " ".join(unit.text.split())) for unit in result.units] == [
        ("p.1", embedded)
    ]


def test_empty_ocr_result_reports_page_without_text(tmp_path: Path) -> None:
    path = _make_pdf(tmp_path / "blank.pdf", [None, _words("beta", 25)])

    result = extract(path, "pdf", ocr=PdfOcr("auto", backend=FakeOcr(["   "])))

    assert [unit.locator for unit in result.units] == ["p.2"]
    assert result.warnings == ["page 1 has no extractable text"]


def test_unrenderable_page_does_not_halt_remaining_pages(tmp_path: Path) -> None:
    path = _make_pdf(tmp_path / "scans.pdf", [None, None, None])
    real_get_pixmap = pymupdf.Page.get_pixmap

    def flaky_get_pixmap(page, *args, **kwargs):
        if page.number == 1:
            raise RuntimeError("cannot render broken page")
        return real_get_pixmap(page, *args, **kwargs)

    backend = FakeOcr()
    with mock.patch.object(pymupdf.Page, "get_pixmap", flaky_get_pixmap):
        result = extract(path, "pdf", ocr=PdfOcr("auto", backend=backend))

    assert [unit.locator for unit in result.units] == ["p.1", "p.3"]
    assert len(backend.images) == 2
    assert any(
        "page 2" in warning and "cannot render broken page" in warning
        for warning in result.warnings
    )


def test_backend_failure_on_one_page_keeps_other_pages(tmp_path: Path) -> None:
    path = _make_pdf(tmp_path / "scans.pdf", [None, None])
    backend = FakeOcr([RuntimeError("engine crashed"), "second page recognized text"])

    result = extract(path, "pdf", ocr=PdfOcr("auto", backend=backend))

    assert [(unit.locator, unit.text) for unit in result.units] == [
        ("p.2", "second page recognized text")
    ]
    assert any("page 1" in w and "engine crashed" in w for w in result.warnings)


def test_missing_backend_skips_gracefully_with_one_summary(tmp_path: Path) -> None:
    resolver = mock.Mock(side_effect=_no_backend)
    ocr = PdfOcr("auto", resolver=resolver)
    first = _make_pdf(tmp_path / "a.pdf", [None, _words("alpha", 25)])
    second = _make_pdf(tmp_path / "b.pdf", [None, None])

    result = extract(first, "pdf", ocr=ocr)
    extract(second, "pdf", ocr=ocr)

    assert [unit.locator for unit in result.units] == ["p.2"]
    assert result.warnings == ["page 1 has no extractable text"]
    resolver.assert_called_once_with("auto")
    summary = ocr.take_summary()
    assert summary is not None
    assert "3 PDF page(s)" in summary
    assert "rapidocr_onnxruntime" in summary and "tesseract" in summary
    assert ocr.take_summary() is None


def test_backend_that_fails_to_load_counts_as_missing(tmp_path: Path) -> None:
    ocr = PdfOcr("rapidocr", resolver=mock.Mock(side_effect=ImportError("bad onnx")))
    path = _make_pdf(tmp_path / "scan.pdf", [None])

    result = extract(path, "pdf", ocr=ocr)

    assert result.units == []
    summary = ocr.take_summary()
    assert summary is not None
    assert "rapidocr" in summary and "bad onnx" in summary


def test_no_summary_when_no_page_needed_ocr(tmp_path: Path) -> None:
    resolver = mock.Mock(side_effect=_no_backend)
    ocr = PdfOcr("auto", resolver=resolver)
    path = _make_pdf(tmp_path / "text.pdf", [_words("alpha", 25)])

    extract(path, "pdf", ocr=ocr)

    resolver.assert_not_called()
    assert ocr.take_summary() is None


# -- local backends -------------------------------------------------------


def test_resolve_backend_returns_none_when_nothing_is_installed() -> None:
    with (
        mock.patch.object(extract_documents.shutil, "which", return_value=None),
        mock.patch.object(extract_documents.importlib.util, "find_spec", return_value=None),
    ):
        assert extract_documents.available_ocr_backends() == {
            "rapidocr": None,
            "tesseract": None,
        }
        for mode in ("auto", "tesseract", "rapidocr"):
            assert extract_documents.resolve_ocr_backend(mode) is None


def test_tesseract_backend_pipes_image_through_local_executable() -> None:
    with (
        mock.patch.object(extract_documents.shutil, "which", return_value="/bin/tesseract"),
        mock.patch.object(
            extract_documents.subprocess, "run", side_effect=_fake_tesseract_run()
        ) as run,
    ):
        backend = extract_documents.resolve_ocr_backend("tesseract")
        assert backend is not None
        text = backend.recognize(_PNG_SIGNATURE + b"data")

    assert backend.name == "tesseract"
    assert text == "hello scanned page\n"
    argv = run.call_args.args[0]
    assert argv[:3] == ["/bin/tesseract", "stdin", "stdout"]
    assert run.call_args.kwargs["input"] == _PNG_SIGNATURE + b"data"
    assert run.call_args.kwargs["timeout"] > 0


def test_tesseract_backend_failure_raises() -> None:
    completed = subprocess.CompletedProcess(
        args=[], returncode=1, stdout=b"", stderr=b"Error: no tessdata"
    )
    backend = extract_documents.TesseractOcr("/bin/tesseract")
    with (
        mock.patch.object(extract_documents.subprocess, "run", return_value=completed),
        pytest.raises(extract_documents.OcrError, match="no tessdata"),
    ):
        backend.recognize(b"image")


def test_rapidocr_backend_joins_recognized_lines() -> None:
    calls: list[object] = []

    class FakeEngine:
        def __call__(self, image: object):
            calls.append(image)
            return [[[0, 0], "first line", 0.9], [[0, 1], "second line", 0.8]], [0.1]

    module = types.ModuleType("rapidocr_onnxruntime")
    module.RapidOCR = FakeEngine  # type: ignore[attr-defined]
    with (
        mock.patch.dict(sys.modules, {"rapidocr_onnxruntime": module}),
        mock.patch.object(
            extract_documents.importlib.util, "find_spec", return_value=object()
        ),
        mock.patch.object(extract_documents.shutil, "which", return_value=None),
    ):
        backend = extract_documents.resolve_ocr_backend("auto")
        assert backend is not None
        assert backend.name == "rapidocr"
        assert backend.recognize(b"png") == "first line\nsecond line"
        assert calls == [b"png"]


def test_auto_prefers_rapidocr_and_falls_back_to_tesseract() -> None:
    with (
        mock.patch.object(extract_documents.importlib.util, "find_spec", return_value=None),
        mock.patch.object(extract_documents.shutil, "which", return_value="/bin/tesseract"),
        mock.patch.object(
            extract_documents.subprocess, "run", side_effect=_fake_tesseract_run()
        ),
    ):
        backend = extract_documents.resolve_ocr_backend("auto")

    assert backend is not None
    assert backend.name == "tesseract"


# -- indexer integration --------------------------------------------------


def _indexer(tmp_path: Path, **overrides: object) -> tuple[Indexer, FakeStore, Path]:
    root = tmp_path / "root"
    root.mkdir()
    values: dict[str, object] = {
        "roots": (root,),
        "db_path": tmp_path / "index.db",
        "chunk_target_words": 50,
        "chunk_max_words": 60,
        "chunk_overlap_words": 0,
    }
    values.update(overrides)
    store = FakeStore()
    return Indexer(store, RecordingEmbedder(), Config(**values)), store, root  # type: ignore[arg-type]


def _ocr_summaries(report) -> list[str]:
    return [message for _path, message in report.warnings if "OCR" in message]


def test_indexer_emits_one_missing_backend_summary_per_sync(tmp_path: Path) -> None:
    indexer, _store, root = _indexer(tmp_path, ocr_mode="auto")
    _make_pdf(root / "scan-a.pdf", [None, None])
    _make_pdf(root / "scan-b.pdf", [None])
    _make_pdf(root / "notes.pdf", [_words("alpha", 25)])

    with mock.patch.object(
        extract_documents, "resolve_ocr_backend", side_effect=_no_backend
    ) as resolver:
        report = indexer.sync([root])
        again = indexer.sync([root])

    assert report.errors == []
    summaries = _ocr_summaries(report)
    assert len(summaries) == 1
    assert "3 PDF page(s)" in summaries[0]
    # No second missing-backend summary; the PDFs indexed without OCR now
    # get the reindex hint instead.
    assert [m for m in _ocr_summaries(again) if "PDF page(s)" in m] == []
    assert len(_reindex_hints(again)) == 1
    resolver.assert_called_once_with("auto")


def test_indexer_indexes_ocr_text_with_page_locators(tmp_path: Path) -> None:
    indexer, store, root = _indexer(tmp_path, ocr_mode="auto")
    _make_pdf(root / "scan.pdf", [_words("alpha", 25), None])
    backend = FakeOcr(["handwritten derivation of the chain rule"])

    with mock.patch.object(extract_documents, "resolve_ocr_backend", return_value=backend):
        report = indexer.sync([root])

    assert report.errors == []
    assert _ocr_summaries(report) == []
    chunks = sorted(store.chunks.values(), key=lambda chunk: chunk.loc_start)
    assert [chunk.locator for chunk in chunks] == ["p.1", "p.2"]
    assert "chain rule" in chunks[1].text


def test_indexer_with_ocr_off_never_resolves_a_backend(tmp_path: Path) -> None:
    indexer, _store, root = _indexer(tmp_path)
    _make_pdf(root / "scan.pdf", [None, _words("alpha", 25)])

    with mock.patch.object(
        extract_documents,
        "resolve_ocr_backend",
        side_effect=AssertionError("ocr_mode off must not resolve a backend"),
    ):
        report = indexer.sync([root])

    assert report.errors == []
    assert _ocr_summaries(report) == []


# -- doctor ---------------------------------------------------------------


def _doctor_ocr_check(
    cfg: Config,
    backends: dict[str, str | None],
    langs: subprocess.CompletedProcess | BaseException = _LANGS_OK,
):
    probes = DoctorProbes(
        model_cached=lambda _asset: True,
        grammars_missing=list,
        mounts=list,
        is_wsl=lambda: False,
        daemon_state=lambda: "stopped",
        ocr_backends=lambda: dict(backends),
    )
    with mock.patch.object(
        extract_documents.subprocess, "run", side_effect=_fake_tesseract_run(langs)
    ):
        report = run_doctor(cfg=cfg, probes=probes)
    checks = {check.name: check for check in report.checks}
    return checks["OCR"]


def test_doctor_reports_ocr_off_as_informational() -> None:
    check = _doctor_ocr_check(Config(), {"rapidocr": None, "tesseract": None})

    assert check.ok
    assert check.severity == "info"
    assert "off" in check.detail


def test_doctor_reports_auto_without_backend() -> None:
    check = _doctor_ocr_check(
        Config(ocr_mode="auto"), {"rapidocr": None, "tesseract": None}
    )

    assert not check.ok
    assert check.severity == "info"
    assert "rapidocr_onnxruntime" in check.hint and "tesseract" in check.hint


def test_doctor_reports_selected_backend_ready() -> None:
    check = _doctor_ocr_check(
        Config(ocr_mode="auto"), {"rapidocr": None, "tesseract": "/usr/bin/tesseract"}
    )

    assert check.ok
    assert "tesseract" in check.detail


def test_doctor_reports_explicit_backend_missing() -> None:
    check = _doctor_ocr_check(
        Config(ocr_mode="rapidocr"), {"rapidocr": None, "tesseract": "/usr/bin/tesseract"}
    )

    assert not check.ok
    assert check.severity == "info"
    assert "rapidocr" in check.detail


# -- review follow-ups ----------------------------------------------------


def test_page_that_fails_to_load_is_skipped_with_a_warning(tmp_path: Path) -> None:
    path = _make_pdf(
        tmp_path / "corrupt.pdf",
        [_words("alpha", 25), _words("beta", 25), _words("gamma", 25)],
    )
    real_load_page = pymupdf.Document.load_page

    def flaky_load_page(document, number, *args, **kwargs):
        if number == 1:
            raise RuntimeError("broken page object")
        return real_load_page(document, number, *args, **kwargs)

    with mock.patch.object(pymupdf.Document, "load_page", flaky_load_page):
        result = extract(path, "pdf", ocr=PdfOcr("auto", backend=FakeOcr()))

    assert [unit.locator for unit in result.units] == ["p.1", "p.3"]
    assert any(
        "page 2" in warning and "broken page object" in warning
        for warning in result.warnings
    )


@pytest.mark.parametrize("error", [RuntimeError("bad"), IndexError("bad index")])
def test_page_load_failure_on_every_page_fails_closed(
    tmp_path: Path, error: Exception
) -> None:
    path = _make_pdf(tmp_path / "corrupt.pdf", [_words("alpha", 25), _words("beta", 25)])

    with (
        mock.patch.object(pymupdf.Document, "load_page", side_effect=error),
        pytest.raises(ExtractionError, match="page read error"),
    ):
        extract(path, "pdf", ocr=PdfOcr("auto", backend=FakeOcr()))


def test_exact_threshold_page_is_kept_without_rendering(tmp_path: Path) -> None:
    path = _make_pdf(
        tmp_path / "threshold.pdf", [_words("alpha", 10), _words("beta", 12)]
    )
    backend = FakeOcr()

    with mock.patch.object(
        pymupdf.Page, "get_pixmap", side_effect=AssertionError("must not render")
    ) as get_pixmap:
        result = extract(path, "pdf", ocr=PdfOcr("auto", min_words=10, backend=backend))

    get_pixmap.assert_not_called()
    assert backend.images == []
    assert [unit.locator for unit in result.units] == ["p.1", "p.2"]
    assert result.warnings == []


def test_sparse_embedded_text_is_kept_when_ocr_finds_fewer_words(tmp_path: Path) -> None:
    embedded = _words("alpha", 5)
    path = _make_pdf(tmp_path / "sparse.pdf", [embedded, _words("beta", 4)])
    backend = FakeOcr(["two words", _words("ocr", 4)])

    result = extract(path, "pdf", ocr=PdfOcr("auto", backend=backend))

    assert [(unit.locator, " ".join(unit.text.split())) for unit in result.units] == [
        ("p.1", embedded),
        ("p.2", _words("beta", 4)),
    ]
    assert result.warnings == []


def test_embedded_text_above_default_floor_survives_ocr_failure(tmp_path: Path) -> None:
    embedded = _words("alpha", 25)
    path = _make_pdf(tmp_path / "rich.pdf", [embedded])
    backend = FakeOcr([RuntimeError("engine crashed")])

    result = extract(path, "pdf", ocr=PdfOcr("auto", min_words=30, backend=backend))

    assert [unit.locator for unit in result.units] == ["p.1"]


class _FakePixmap:
    def tobytes(self, _fmt: str) -> bytes:
        return _PNG_SIGNATURE + b"pixels"


def _rendered_side(longest_points: float, kwargs: dict) -> float:
    """Pixels on the longest side for one ``get_pixmap`` call's arguments."""
    if kwargs.get("matrix") is not None:
        matrix = kwargs["matrix"]
        return longest_points * max(abs(matrix.a), abs(matrix.d))
    return longest_points * kwargs["dpi"] / 72


class _FakePage:
    def __init__(self, width: float, height: float) -> None:
        self.rect = types.SimpleNamespace(width=width, height=height)
        self.dpi: list[int | None] = []
        self.calls: list[dict] = []

    def get_pixmap(self, **kwargs) -> _FakePixmap:
        self.calls.append(kwargs)
        self.dpi.append(kwargs.get("dpi"))
        return _FakePixmap()

    def rendered_side(self) -> float:
        longest = max(self.rect.width, self.rect.height)
        return _rendered_side(longest, self.calls[-1])


@pytest.mark.parametrize(
    ("width", "height"),
    [(612, 792), (595, 842), (720, 405), (960, 540), (2384, 3370), (3370, 2384)],
    ids=["letter", "a4", "slide-16x9", "widescreen", "a0-poster", "a0-landscape"],
)
def test_standard_pages_render_at_exactly_200_dpi(width: float, height: float) -> None:
    page = _FakePage(width, height)
    notes: list[str] = []

    PdfOcr("auto", backend=FakeOcr()).recognize(page, notes=notes)

    assert page.dpi == [200]
    assert notes == []


def test_pathological_giant_page_is_capped_with_a_warning(tmp_path: Path) -> None:
    page = _FakePage(14400, 14400)  # 200 in square, 40,000 px at 200 DPI
    notes: list[str] = []

    PdfOcr("auto", backend=FakeOcr()).recognize(page, notes=notes)

    assert len(page.calls) == 1
    assert 9_000 < page.rendered_side() <= 10_000
    assert len(notes) == 1 and "DPI" in notes[0]


@pytest.mark.parametrize("side", [1_000_000.0, 72_000_000.0])
def test_cap_holds_even_below_one_dpi(side: float) -> None:
    page = _FakePage(side, side / 2)
    notes: list[str] = []

    PdfOcr("auto", backend=FakeOcr()).recognize(page, notes=notes)

    assert len(page.calls) == 1
    assert 0 < page.rendered_side() <= 10_000
    assert len(notes) == 1


def test_giant_page_warning_reaches_extraction_warnings(tmp_path: Path) -> None:
    path = tmp_path / "poster.pdf"
    document = pymupdf.open()
    try:
        document.new_page(width=4000, height=4000)
        document.save(path)
    finally:
        document.close()
    rendered: list[tuple[int, int]] = []

    def spy_get_pixmap(page, *args, **kwargs):
        # Measure the pixmap the real renderer would allocate, without
        # allocating it.
        matrix = kwargs.get("matrix")
        if matrix is None:
            zoom = kwargs["dpi"] / 72
            matrix = pymupdf.Matrix(zoom, zoom)
        box = (page.rect * matrix).irect
        rendered.append((box.width, box.height))
        return _FakePixmap()

    with mock.patch.object(pymupdf.Page, "get_pixmap", spy_get_pixmap):
        result = extract(path, "pdf", ocr=PdfOcr("auto", backend=FakeOcr()))

    assert len(rendered) == 1
    assert 9_000 < max(rendered[0]) <= 10_000
    assert any("page 1" in w and "DPI" in w for w in result.warnings)


def _fake_rapidocr_module(engine: type) -> types.ModuleType:
    module = types.ModuleType("rapidocr_onnxruntime")
    module.RapidOCR = engine  # type: ignore[attr-defined]
    return module


class _BrokenEngine:
    def __init__(self) -> None:
        raise OSError("onnxruntime shared library missing")


def test_probe_reports_rapidocr_load_failure_and_tesseract_fallback() -> None:
    probe = extract_documents.probe_ocr_backend(
        "auto",
        available={"rapidocr": "/site/rapidocr", "tesseract": "/bin/tesseract"},
        load=lambda name, location: (
            _BrokenEngine() if name == "rapidocr" else extract_documents.TesseractOcr(location)
        ),
    )

    assert probe.backend == "tesseract"
    assert probe.location == "/bin/tesseract"
    assert [name for name, _detail in probe.failures] == ["rapidocr"]
    assert "onnxruntime shared library missing" in probe.failures[0][1]


def test_doctor_does_not_report_unloadable_rapidocr_as_ready() -> None:
    with mock.patch.dict(sys.modules, {"rapidocr_onnxruntime": _fake_rapidocr_module(_BrokenEngine)}):
        check = _doctor_ocr_check(
            Config(ocr_mode="rapidocr"), {"rapidocr": "/site/rapidocr", "tesseract": None}
        )

    assert not check.ok
    assert "failed to load" in check.detail
    assert "onnxruntime shared library missing" in check.detail


def test_doctor_auto_reports_tesseract_when_rapidocr_cannot_load() -> None:
    with mock.patch.dict(sys.modules, {"rapidocr_onnxruntime": _fake_rapidocr_module(_BrokenEngine)}):
        check = _doctor_ocr_check(
            Config(ocr_mode="auto"),
            {"rapidocr": "/site/rapidocr", "tesseract": "/usr/bin/tesseract"},
        )

    assert check.ok
    assert "using tesseract" in check.detail
    assert "rapidocr" in check.detail and "failed to load" in check.detail


def test_doctor_auto_with_only_unloadable_rapidocr_is_not_ready() -> None:
    with mock.patch.dict(sys.modules, {"rapidocr_onnxruntime": _fake_rapidocr_module(_BrokenEngine)}):
        check = _doctor_ocr_check(
            Config(ocr_mode="auto"), {"rapidocr": "/site/rapidocr", "tesseract": None}
        )

    assert not check.ok
    assert "failed to load" in check.detail


def test_doctor_reports_loadable_rapidocr_ready() -> None:
    class WorkingEngine:
        def __call__(self, image: object):
            return [], [0.0]

    with mock.patch.dict(sys.modules, {"rapidocr_onnxruntime": _fake_rapidocr_module(WorkingEngine)}):
        check = _doctor_ocr_check(
            Config(ocr_mode="auto"),
            {"rapidocr": "/site/rapidocr", "tesseract": "/usr/bin/tesseract"},
        )

    assert check.ok
    assert "using rapidocr" in check.detail
    assert "failed" not in check.detail


def _reindex_hints(report) -> list[str]:
    return [message for _path, message in report.warnings if "seekr reindex" in message]


def test_enabling_ocr_warns_once_about_unchanged_pdfs(tmp_path: Path) -> None:
    indexer, store, root = _indexer(tmp_path)
    _make_pdf(root / "scan-a.pdf", [None, _words("alpha", 25)])
    _make_pdf(root / "scan-b.pdf", [_words("beta", 25)])
    (root / "notes.md").write_text(_words("gamma", 30), encoding="utf-8")
    first = indexer.sync([root])
    assert first.added == 3
    assert _reindex_hints(first) == []

    ocr_indexer = Indexer(
        store, RecordingEmbedder(), dataclasses.replace(indexer.cfg, ocr_mode="auto")
    )
    with mock.patch.object(
        extract_documents, "resolve_ocr_backend", return_value=FakeOcr()
    ):
        report = ocr_indexer.sync([root])
        again = ocr_indexer.sync([root])

    assert report.unchanged == 3
    hints = _reindex_hints(report)
    assert len(hints) == 1
    assert "2 " in hints[0] and "PDF" in hints[0]
    assert len(_reindex_hints(again)) == 1


def test_no_reindex_hint_when_pdfs_were_indexed_with_ocr(tmp_path: Path) -> None:
    indexer, _store, root = _indexer(tmp_path, ocr_mode="auto")
    _make_pdf(root / "scan.pdf", [None, _words("alpha", 25)])

    with mock.patch.object(
        extract_documents, "resolve_ocr_backend", return_value=FakeOcr()
    ):
        first = indexer.sync([root])
        second = indexer.sync([root])

    assert first.added == 1
    assert second.unchanged == 1
    assert _reindex_hints(first) == []
    assert _reindex_hints(second) == []


def test_no_reindex_hint_when_ocr_is_off(tmp_path: Path) -> None:
    indexer, _store, root = _indexer(tmp_path)
    _make_pdf(root / "scan.pdf", [None, _words("alpha", 25)])

    indexer.sync([root])
    second = indexer.sync([root])

    assert second.unchanged == 1
    assert _reindex_hints(second) == []


def test_ocr_state_is_not_recorded_while_a_root_is_offline(tmp_path: Path) -> None:
    indexer, store, root = _indexer(tmp_path)
    _make_pdf(root / "scan.pdf", [None, _words("alpha", 25)])
    indexer.sync([root])

    offline = tmp_path / "offline"
    ocr_indexer = Indexer(
        store, RecordingEmbedder(), dataclasses.replace(indexer.cfg, ocr_mode="auto")
    )
    with mock.patch.object(
        extract_documents, "resolve_ocr_backend", return_value=FakeOcr()
    ):
        partial = ocr_indexer.sync([offline])
        later = ocr_indexer.sync([root])

    assert partial.errors
    assert _reindex_hints(partial) == []
    assert len(_reindex_hints(later)) == 1


# -- tesseract readiness ----------------------------------------------------


def test_tesseract_loader_verifies_execution_and_language_data() -> None:
    with mock.patch.object(
        extract_documents.subprocess, "run", side_effect=_fake_tesseract_run()
    ) as run:
        backend = extract_documents.load_ocr_backend("tesseract", "/bin/tesseract")

    assert backend.name == "tesseract"
    argv = run.call_args.args[0]
    assert argv == ["/bin/tesseract", "--list-langs"]
    assert 0 < run.call_args.kwargs["timeout"] <= 30


def test_tesseract_loader_accepts_language_list_on_stderr() -> None:
    old_style = subprocess.CompletedProcess(
        args=[], returncode=0, stdout=b"",
        stderr=b"List of available languages (1):\neng\n",
    )
    with mock.patch.object(
        extract_documents.subprocess, "run", side_effect=_fake_tesseract_run(old_style)
    ):
        assert extract_documents.load_ocr_backend("tesseract", "/bin/tesseract")


@pytest.mark.parametrize(
    ("langs", "message"),
    [
        (subprocess.CompletedProcess(args=[], returncode=1, stdout=b"",
                                     stderr=b"Error opening data file"),
         "Error opening data file"),
        (subprocess.CompletedProcess(args=[], returncode=0,
                                     stdout=b"List of available languages (1):\nosd\n",
                                     stderr=b""),
         "eng"),
        (subprocess.CompletedProcess(args=[], returncode=0,
                                     stdout=b"List of available languages (0):\n",
                                     stderr=b""),
         "eng"),
        (OSError("exec format error"), "exec format error"),
        (subprocess.TimeoutExpired(cmd="tesseract", timeout=10), "timed out"),
    ],
    ids=["nonzero-exit", "no-eng", "no-languages", "cannot-exec", "timeout"],
)
def test_tesseract_loader_rejects_unusable_installs(
    langs: subprocess.CompletedProcess | BaseException, message: str
) -> None:
    with (
        mock.patch.object(
            extract_documents.subprocess, "run", side_effect=_fake_tesseract_run(langs)
        ),
        pytest.raises(extract_documents.OcrError, match=message),
    ):
        extract_documents.load_ocr_backend("tesseract", "/bin/tesseract")


def test_resolve_raises_when_tesseract_has_no_language_data() -> None:
    no_eng = subprocess.CompletedProcess(
        args=[], returncode=0, stdout=b"List of available languages (0):\n", stderr=b""
    )
    with (
        mock.patch.object(extract_documents.importlib.util, "find_spec", return_value=None),
        mock.patch.object(extract_documents.shutil, "which", return_value="/bin/tesseract"),
        mock.patch.object(
            extract_documents.subprocess, "run", side_effect=_fake_tesseract_run(no_eng)
        ),
        pytest.raises(extract_documents.OcrError, match="eng"),
    ):
        extract_documents.resolve_ocr_backend("auto")


def test_doctor_reports_tesseract_without_language_data_as_not_ready() -> None:
    no_eng = subprocess.CompletedProcess(
        args=[], returncode=0, stdout=b"List of available languages (1):\nosd\n", stderr=b""
    )
    check = _doctor_ocr_check(
        Config(ocr_mode="tesseract"), {"rapidocr": None, "tesseract": "/usr/bin/tesseract"},
        langs=no_eng,
    )

    assert not check.ok
    assert "tesseract is installed but failed to load" in check.detail
    assert "eng" in check.detail


def test_doctor_reports_tesseract_that_cannot_run_as_not_ready() -> None:
    check = _doctor_ocr_check(
        Config(ocr_mode="auto"), {"rapidocr": None, "tesseract": "/usr/bin/tesseract"},
        langs=OSError("permission denied"),
    )

    assert not check.ok
    assert "permission denied" in check.detail


# -- pdf_ocr_mode bookkeeping -----------------------------------------------


def test_partial_single_path_sync_does_not_record_ocr_state(tmp_path: Path) -> None:
    indexer, store, root = _indexer(tmp_path, ocr_mode="auto")
    pdf = _make_pdf(root / "scan.pdf", [None, _words("alpha", 25)])

    with mock.patch.object(
        extract_documents, "resolve_ocr_backend", return_value=FakeOcr()
    ):
        report = indexer.sync([pdf])

    assert report.added == 1
    assert store.meta.get("pdf_ocr_mode") is None


def test_full_sync_with_working_backend_records_ocr_state(tmp_path: Path) -> None:
    indexer, store, root = _indexer(tmp_path, ocr_mode="auto")
    _make_pdf(root / "scan.pdf", [None, _words("alpha", 25)])

    with mock.patch.object(
        extract_documents, "resolve_ocr_backend", return_value=FakeOcr()
    ):
        indexer.sync([root])

    assert store.meta.get("pdf_ocr_mode") == "auto"


def test_sync_without_ocr_backend_keeps_reindex_hint_accurate(tmp_path: Path) -> None:
    indexer, store, root = _indexer(tmp_path, ocr_mode="auto")
    _make_pdf(root / "scan.pdf", [None, _words("alpha", 25)])

    with mock.patch.object(
        extract_documents, "resolve_ocr_backend", side_effect=_no_backend
    ):
        first = indexer.sync([root])
    assert _ocr_summaries(first)
    assert store.meta.get("pdf_ocr_mode") is None

    # The user installs a backend; the PDF indexed without OCR is unchanged.
    installed = Indexer(store, RecordingEmbedder(), indexer.cfg)
    with mock.patch.object(
        extract_documents, "resolve_ocr_backend", return_value=FakeOcr()
    ):
        later = installed.sync([root])

    assert later.unchanged == 1
    assert len(_reindex_hints(later)) == 1
    assert store.meta.get("pdf_ocr_mode") is None
