"""Tests for HTML, LaTeX and Org extraction and .gitignore-aware walking."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from seekr.chunking import chunk
from seekr.config import Config
from seekr.extract import extract, kind_for
from seekr.indexer import Indexer
from test_indexer import FakeStore, RecordingEmbedder


class _TempDirTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)

    def write_text(self, name: str, text: str) -> Path:
        path = self.directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="")
        return path


class HtmlExtractionTests(_TempDirTestCase):
    def test_html_strips_scripts_styles_and_preserves_headings(self) -> None:
        path = self.write_text(
            "page.html",
            """<!doctype html>
<html>
  <head>
    <title>Ignored document title</title>
    <style>.hidden { color: red; }</style>
    <script>window.alert('hidden script');</script>
  </head>
  <body>
    <h1>Guide</h1>
    <p>Visible intro &amp; more.</p>
    <h2>Details</h2>
    <p>Second paragraph.</p>
    <noscript>noscript fallback</noscript>
  </body>
</html>
""",
        )

        kind = kind_for(path)
        self.assertIsNotNone(kind)
        result = extract(path, kind)
        text = "\n".join(unit.text for unit in result.units)

        self.assertNotIn("hidden script", text)
        self.assertNotIn("color: red", text)
        self.assertNotIn("noscript fallback", text)
        self.assertNotIn("Ignored document title", text)
        self.assertIn("Visible intro & more.", text)
        self.assertIn("Second paragraph.", text)

        specs = chunk(kind, result.units, Config())
        self.assertEqual(
            [spec.locator for spec in specs],
            ["\u00a7Guide", "\u00a7Guide > Details"],
        )
        self.assertIn("Visible intro", specs[0].text)
        self.assertIn("Second paragraph", specs[1].text)

    def test_html_handles_broken_markup_without_crashing(self) -> None:
        path = self.write_text(
            "broken.html",
            "<html><body><h1>Broken heading<p>Still readable text"
            "<div><script>window.alert('bad')</script>",
        )

        kind = kind_for(path)
        self.assertIsNotNone(kind)
        result = extract(path, kind)
        text = "\n".join(unit.text for unit in result.units)

        self.assertIn("Broken heading", text)
        self.assertIn("Still readable text", text)
        self.assertNotIn("window.alert", text)


class LatexExtractionTests(_TempDirTestCase):
    def test_latex_strips_preamble_comments_and_keeps_section_locators(self) -> None:
        path = self.write_text(
            "paper.tex",
            r"""\documentclass{article}
\usepackage{amsmath}
\title{A Paper}
\begin{document}
\section{Introduction}
This is prose with 50\% effort.
% this comment must disappear
\subsection{Details}
More text with \textbf{bold words}.
\subsubsection{Deep dive}
Final paragraph.
\end{document}
""",
        )

        kind = kind_for(path)
        self.assertIsNotNone(kind)
        result = extract(path, kind)
        text = "\n".join(unit.text for unit in result.units)

        self.assertNotIn("documentclass", text)
        self.assertNotIn("usepackage", text)
        self.assertNotIn("this comment must disappear", text)
        self.assertIn("This is prose with 50% effort.", text)
        self.assertIn("More text with bold words.", text)
        self.assertIn("Final paragraph.", text)
        self.assertEqual(text.count("Introduction"), 1)
        self.assertEqual(text.count("Details"), 1)

        specs = chunk(kind, result.units, Config())
        self.assertEqual(
            [spec.locator for spec in specs],
            [
                "\u00a7Introduction",
                "\u00a7Introduction > Details",
                "\u00a7Introduction > Details > Deep dive",
            ],
        )


class OrgExtractionTests(_TempDirTestCase):
    def test_org_captures_headings_and_skips_property_noise(self) -> None:
        path = self.write_text(
            "notes.org",
            """#+TITLE: Notes
#+PROPERTY: header-args :tangle no

* First topic
Body one.

** Nested topic
Body two.

:PROPERTIES:
:ID: abc123
:END:

*** Deep topic
More body.
""",
        )

        kind = kind_for(path)
        self.assertIsNotNone(kind)
        result = extract(path, kind)
        text = "\n".join(unit.text for unit in result.units)

        self.assertNotIn("#+PROPERTY", text)
        self.assertNotIn(":PROPERTIES:", text)
        self.assertNotIn(":ID:", text)
        self.assertIn("Body one.", text)
        self.assertIn("Body two.", text)
        self.assertIn("More body.", text)

        specs = chunk(kind, result.units, Config())
        self.assertEqual(
            [spec.locator for spec in specs],
            [
                "\u00a7First topic",
                "\u00a7First topic > Nested topic",
                "\u00a7First topic > Nested topic > Deep topic",
            ],
        )


class GitIgnoreSyncTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.root = self.tmp / "root"
        self.root.mkdir()
        self.store = FakeStore()
        self.embedder = RecordingEmbedder()
        self.indexer = Indexer(
            self.store,
            self.embedder,
            Config(
                roots=(self.root,),
                db_path=self.tmp / "index.db",
                chunk_target_words=10,
                chunk_max_words=10,
                chunk_overlap_words=0,
            ),
        )

    def write(self, relative: str, text: str) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def test_gitignore_skips_build_and_generated_files_in_git_root(self) -> None:
        (self.root / ".git").mkdir()
        self.write(".gitignore", "build/\n*.generated.py\n\n# a comment\n")
        keep = self.write("notes.md", "# Keep\n\nkept body")
        real = self.write("src/real.py", "def real():\n    return 1\n")
        generated = self.write("src/model.generated.py", "generated body")
        built = self.write("build/artifact.md", "build body")

        report = self.indexer.sync([self.root])

        self.assertEqual((report.added, report.errors), (2, []))
        self.assertEqual(
            set(self.store.documents),
            {str(keep.resolve()), str(real.resolve())},
        )
        self.assertNotIn(str(generated.resolve()), self.store.documents)
        self.assertNotIn(str(built.resolve()), self.store.documents)

    def test_gitignore_negation_can_keep_a_file(self) -> None:
        (self.root / ".git").mkdir()
        self.write(".gitignore", "*.draft.md\n!keep.md\n")
        kept = self.write("keep.md", "kept notes")
        self.write("noise.draft.md", "noise notes")

        report = self.indexer.sync([self.root])

        self.assertEqual((report.added, report.errors), (1, []))
        self.assertEqual(set(self.store.documents), {str(kept.resolve())})

    def test_root_without_gitignore_indexes_build_artifacts(self) -> None:
        self.write("build/artifact.md", "build body")
        self.write("src/model.generated.py", "generated body")

        report = self.indexer.sync([self.root])

        self.assertEqual((report.added, report.errors), (2, []))

    def test_gitignore_without_git_marker_is_not_applied(self) -> None:
        self.write(".gitignore", "build/\n")
        self.write("build/artifact.md", "build body")

        report = self.indexer.sync([self.root])

        self.assertEqual((report.added, report.errors), (1, []))
