"""Static checks for packaged web UI assets and user documentation."""

from __future__ import annotations

import importlib.resources
import re
import shutil
import subprocess
import unittest
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = importlib.resources.files("seekr") / "web_assets"
INDEX_HTML = Path(str(ASSETS / "index.html"))
APP_JS = Path(str(ASSETS / "app.js"))
STYLES_CSS = Path(str(ASSETS / "styles.css"))
DOCS_WEB = ROOT / "docs" / "web.md"

EXPECTED_DOWNLOAD_LABEL = (
    "Download search model (about 130 MB) — the only time seekr uses the internet"
)

REQUIRED_IDS = (
    # Existing core UI elements
    "query",
    "search-form",
    "search-submit",
    "pin-topic",
    "pinned-topics",
    "pin-list",
    "filters",
    "filter-path",
    "filter-kind",
    "filter-since",
    "filter-k",
    "filter-per-file",
    "filters-clear",
    "hit-list",
    "results-meta",
    "results-state",
    "root-list",
    "add-folder-form",
    "folder-path",
    "update-index",
    "check-model",
    "job",
    "job-body",
    # Course, preview, and first-run UI elements
    "module-filter",
    "week-from",
    "week-to",
    "spread-strip",
    "results",
    "preview-panel",
    "preview-text",
    "preview-image",
    "open-button",
    "copy-location",
    "posix-toggle",
    "first-run-panel",
    "download-model-button",
    "wizard", "wizard-step-1", "wizard-step-2", "wizard-step-3",
    "settings", "settings-shortcut", "settings-start-at-login",
    "settings-update-check", "rebuild-index", "copy-diagnostics",
    # Weekly topic map, spelling suggestions and material filter
    "topics-panel", "topics-body", "did-you-mean", "filter-material",
)


class _AssetHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ids: set[str] = set()
        self.button_texts: dict[str, list[str]] = {}
        self.inline_script_bodies: list[str] = []
        self.inline_event_attrs: list[str] = []
        self.style_attrs: list[str] = []
        self._active_id_stack: list[tuple[str, str | None]] = []
        self._in_script = False
        self._script_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        elem_id = attr_map.get("id")
        if elem_id:
            self.ids.add(elem_id)
        for key, _val in attrs:
            lower = key.lower()
            if lower.startswith("on"):
                self.inline_event_attrs.append(f"<{tag} {key}=...>")
            if lower == "style":
                self.style_attrs.append(f"<{tag} style=...>")
        if tag.lower() == "script":
            self._in_script = True
            self._script_buf = []
        if tag.lower() not in {"input", "img", "br", "hr", "meta", "link"}:
            self._active_id_stack.append((tag.lower(), elem_id))

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower == "script":
            body = "".join(self._script_buf).strip()
            if body:
                self.inline_script_bodies.append(body)
            self._in_script = False
            self._script_buf = []
        while self._active_id_stack:
            popped_tag, _ = self._active_id_stack.pop()
            if popped_tag == lower:
                break

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._script_buf.append(data)
        for _tag, elem_id in self._active_id_stack:
            if elem_id:
                self.button_texts.setdefault(elem_id, []).append(data)


def _find_node() -> str | None:
    found = shutil.which("node")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / "node"
    if candidate.is_file():
        return str(candidate)
    return None


class WebAssetsStaticTests(unittest.TestCase):
    def test_required_ids_present(self) -> None:
        html_text = INDEX_HTML.read_text(encoding="utf-8")
        parser = _AssetHTMLParser()
        parser.feed(html_text)
        parser.close()

        missing = [elem_id for elem_id in REQUIRED_IDS if elem_id not in parser.ids]
        self.assertEqual(missing, [], f"missing required DOM IDs in index.html: {missing}")

        button_label = " ".join(
            "".join(parser.button_texts.get("download-model-button", [])).split()
        )
        self.assertEqual(button_label, EXPECTED_DOWNLOAD_LABEL)

    def test_no_html_injection_sinks(self) -> None:
        html_text = INDEX_HTML.read_text(encoding="utf-8")
        js_text = APP_JS.read_text(encoding="utf-8")

        parser = _AssetHTMLParser()
        parser.feed(html_text)
        parser.close()
        self.assertEqual(parser.inline_script_bodies, [])
        self.assertEqual(parser.inline_event_attrs, [])
        self.assertEqual(parser.style_attrs, [])

        sinks = (
            "innerHTML",
            "outerHTML",
            "insertAdjacentHTML",
            "document.write",
            "eval(",
            "new Function",
        )
        flows = (ASSETS / "flows.js").read_text(encoding="utf-8")
        for filename, content in (
            ("index.html", html_text), ("app.js", js_text), ("flows.js", flows),
        ):
            for sink in sinks:
                self.assertNotIn(sink, content, f"forbidden sink {sink!r} found in {filename}")

        self.assertIsNone(
            re.search(r"\?[^\n\"']*X-Seekr-Token", js_text, re.IGNORECASE),
            "session token must never appear in a URL query string",
        )

    def test_object_urls_are_revoked(self) -> None:
        js_text = APP_JS.read_text(encoding="utf-8")
        self.assertIn("URL.createObjectURL", js_text)
        self.assertIn("URL.revokeObjectURL", js_text)

        for needle in (
            "remove-root",
            "/api/roots/remove",
            "/api/course",
            "/api/preview",
            "/api/preview/page",
            "/api/open",
            "/api/setup/download",
        ):
            self.assertIn(needle, js_text)

    def test_app_js_parses(self) -> None:
        node = _find_node()
        if node is None:
            self.skipTest("node is not installed")
        result = subprocess.run(
            [node, "--check", str(APP_JS)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    def test_docs_web_md_updated(self) -> None:
        doc = DOCS_WEB.read_text(encoding="utf-8")
        for outdated in (
            "There is no **Open file** or preview button",
            "There is no **Remove folder** button",
            "The web page never downloads a model",
        ):
            self.assertNotIn(outdated, doc)

        for expected in (
            "Appears in",
            "Module",
            "Week",
            "Open",
            "POSIX",
            "Remove",
            EXPECTED_DOWNLOAD_LABEL,
        ):
            self.assertIn(expected, doc)


if __name__ == "__main__":
    unittest.main()


class ServiceStatusCopyTests(unittest.TestCase):
    """The status panel knows when the seekr service serves the page."""

    def setUp(self) -> None:
        self.source = APP_JS.read_text(encoding="utf-8")

    def test_status_panel_reads_the_service_object(self) -> None:
        self.assertIn("st.service", self.source)
        self.assertIn("seekr service start", self.source)
        self.assertIn("seekr web", self.source)

    def test_no_advice_to_restart_or_run_seekr_daemon(self) -> None:
        for advice in (
            'Restart ", codeText("seekr daemon")',
            "Restart seekr daemon",
            "Restart it so it sees the new folder",
        ):
            self.assertNotIn(advice, self.source)


class _AttrCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.by_id: dict[str, dict[str, str | None]] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        elem_id = attr_map.get("id")
        if elem_id:
            self.by_id[elem_id] = {"tag": tag, **attr_map}


def _css_block(css: str, selector: str) -> str:
    """Return the declarations of the first rule whose selector list is ``selector``."""
    match = re.search(re.escape(selector) + r"\s*\{([^}]*)\}", css)
    return match.group(1) if match else ""


class SearchLayoutStaticTests(unittest.TestCase):
    """The search view keeps preview, status and filters usable at small sizes."""

    def setUp(self) -> None:
        parser = _AttrCollector()
        parser.feed(INDEX_HTML.read_text(encoding="utf-8"))
        parser.close()
        self.ids = parser.by_id
        self.css = STYLES_CSS.read_text(encoding="utf-8")
        self.js = APP_JS.read_text(encoding="utf-8")

    def test_status_is_an_on_demand_popover_behind_a_masthead_badge(self) -> None:
        badge = self.ids.get("status-badge")
        self.assertIsNotNone(badge, "masthead needs a status badge button")
        assert badge is not None
        self.assertEqual(badge["tag"], "button")
        self.assertEqual(badge.get("aria-controls"), "status-panel")
        self.assertEqual(badge.get("aria-expanded"), "false")
        self.assertIn("hidden", self.ids["status-panel"], "status panel starts closed")
        self.assertIn("status-close", self.ids)

    def test_preview_is_focusable_and_docks_as_a_drawer_on_narrow_screens(self) -> None:
        self.assertEqual(self.ids["preview-title"].get("tabindex"), "-1")
        self.assertIn("preview-backdrop", self.ids)
        narrow = self.css.split("@media (max-width: 860px)", 1)
        self.assertEqual(len(narrow), 2, "missing the 860px breakpoint")
        drawer = narrow[1].split("@media", 1)[0]
        self.assertRegex(drawer, r"\.preview-panel\s*\{[^}]*position:\s*fixed")
        self.assertRegex(drawer, r"\.preview-backdrop\s*\{[^}]*position:\s*fixed")

    def test_result_cards_drop_the_narrow_locator_gutter(self) -> None:
        self.assertNotIn("--gutter", self.css)
        self.assertNotIn("hit-locator", self.css)
        self.assertIn(".hit-meta", self.css)
        self.assertIn(".hit-pill", self.css)

    def test_filters_summary_has_a_rotating_chevron(self) -> None:
        self.assertIn("list-style: none", _css_block(self.css, ".filters-summary"))
        self.assertIn("content:", _css_block(self.css, ".filters-summary::before"))
        self.assertIn(
            "rotate", _css_block(self.css, ".filters[open] > .filters-summary::before")
        )

    def test_quick_mode_hides_redundant_chrome_and_truncates_snippets(self) -> None:
        self.assertRegex(
            self.css,
            r"\.quick-mode \.view-heading,\s*\.quick-mode #search-submit[^{]*\{\s*display:\s*none",
        )
        self.assertIn("position: sticky", _css_block(self.css, ".quick-mode .search-form"))
        self.assertIn("overflow-y: auto", _css_block(self.css, ".quick-mode .results"))
        snippet = _css_block(self.css, ".quick-mode .hit-snippet")
        self.assertIn("text-overflow: ellipsis", snippet)
        self.assertIn("white-space: nowrap", snippet)

    def test_quick_mode_uses_a_combobox_with_active_descendant(self) -> None:
        for needle in (
            '"role", "combobox"',
            '"aria-activedescendant"',
            '"role", "listbox"',
            '"role", "option"',
            "quickPending",
        ):
            self.assertIn(needle, self.js)

    def test_low_confidence_cue_and_spread_chip_labels(self) -> None:
        self.assertIn("No exact word matches — showing closest semantic passages", self.js)
        self.assertIn("Try Exact words", self.js)
        self.assertRegex(self.js, r'chip\.setAttribute\("aria-label"')

    def test_match_mode_change_reruns_the_shown_search(self) -> None:
        listener = re.search(
            r'querySelectorAll\(\'input\[name="mode"\]\'\)\.forEach\(function \(radio\) \{'
            r"(.*?)\n    \}\);",
            self.js,
            re.DOTALL,
        )
        self.assertIsNotNone(listener)
        assert listener is not None
        self.assertIn("rerunCourseSearch()", listener.group(1))


class SearchRobustnessStaticTests(unittest.TestCase):
    """Searches can be superseded and narrow-screen checks stay feature-detected."""

    def setUp(self) -> None:
        self.js = APP_JS.read_text(encoding="utf-8")

    def test_search_requests_are_abortable(self) -> None:
        self.assertRegex(self.js, r'api\("POST", "/api/search", [^)]*signal')
        self.assertIn("state.searchAbort.abort()", self.js)

    def test_match_media_is_feature_detected(self) -> None:
        for call in re.finditer(r"window\.matchMedia\(", self.js):
            preceding = self.js[max(0, call.start() - 120):call.start()]
            self.assertIn('typeof window.matchMedia === "function"', preceding)
        self.assertIn("window.matchMedia(", self.js)


class StudyWiringStaticTests(unittest.TestCase):
    """Topic map, did-you-mean and material type are wired without unsafe sinks."""

    def setUp(self) -> None:
        self.html = INDEX_HTML.read_text(encoding="utf-8")
        parser = _AttrCollector()
        parser.feed(self.html)
        parser.close()
        self.ids = parser.by_id
        self.css = STYLES_CSS.read_text(encoding="utf-8")
        self.js = APP_JS.read_text(encoding="utf-8")

    def test_material_select_lives_in_filters_with_canonical_values(self) -> None:
        self.assertEqual(self.ids["filter-material"]["tag"], "select")
        filters = re.search(
            r'<details class="filters" id="filters">(.*?)</details>', self.html, re.DOTALL
        )
        assert filters is not None
        options = re.search(
            r'<select id="filter-material"[^>]*>(.*?)</select>', filters.group(1), re.DOTALL
        )
        self.assertIsNotNone(options, "the material select belongs inside #filters")
        assert options is not None
        pairs = re.findall(r'<option value="([^"]*)">([^<]*)</option>', options.group(1))
        self.assertEqual(
            pairs,
            [
                ("", "All"),
                ("lecture", "Lecture"),
                ("notes", "Notes"),
                ("past_paper", "Past paper"),
                ("coursework", "Coursework"),
                ("lab", "Lab"),
            ],
        )

    def test_topics_panel_is_a_collapsed_disclosure_hidden_in_quick_mode(self) -> None:
        panel = self.ids["topics-panel"]
        self.assertEqual(panel["tag"], "details")
        self.assertNotIn("open", panel)
        self.assertIn("Topics by week", self.html)
        self.assertRegex(self.css, r"\.quick-mode #topics-panel[^{]*\{\s*display:\s*none")
        self.assertIn("/api/topics", self.js)

    def test_did_you_mean_bar_and_material_badges_use_safe_text(self) -> None:
        self.assertIn("hidden", self.ids["did-you-mean"])
        for needle in ("did_you_mean", "material_type", "hit-material", "Did you mean"):
            self.assertIn(needle, self.js)
        self.assertIn(".hit-material", self.css)
        self.assertIn(".topic-chip", self.css)
        self.assertIn(".did-you-mean", self.css)
        self.assertNotRegex(self.js, r"\.innerHTML|insertAdjacentHTML|outerHTML")

    def test_quick_spelling_bar_is_one_compact_line(self) -> None:
        # The real-browser check lives in test_web_wiring (slow); this keeps
        # the rules that make five rows fit 640x420 with the bar shown.
        bar = _css_block(self.css, ".quick-mode .did-you-mean")
        self.assertIn("white-space: nowrap", bar)
        self.assertIn("overflow: hidden", bar)
        links = _css_block(self.css, ".quick-mode .did-you-mean .button")
        self.assertIn("min-height: 0", links)
        self.assertIn("padding: 0", links)

    def test_quick_exact_words_cue_is_one_compact_line(self) -> None:
        cue = _css_block(self.css, ".quick-mode .results-state .low-confidence-notice")
        self.assertIn("white-space: nowrap", cue)
        self.assertIn("display: flex", cue)
        self.assertIn("min-height: 0", _css_block(self.css, ".quick-mode .low-confidence-notice .button"))
        self.assertIn("!(quickMode && spellingShown)", self.js)
