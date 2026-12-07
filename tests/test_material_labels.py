"""Tests for material type label inference and filter validation."""

from __future__ import annotations

import unittest
from pathlib import Path

from seekr.course import MATERIAL_TYPES, infer_material_type
from seekr.filters import normalize_material_type

ROOT = Path("/c/ai-course")


class InferMaterialTypeTests(unittest.TestCase):
    def infer(self, name: str, *, root: Path | None = ROOT) -> str | None:
        path = Path(name) if root is None else root / name
        return infer_material_type(path, root)

    def test_canonical_types(self) -> None:
        self.assertEqual(
            MATERIAL_TYPES, ("lecture", "notes", "past_paper", "coursework", "lab")
        )

    def test_past_paper(self) -> None:
        for rel in (
            "Past Papers/2023.pdf",
            "past-paper/economics-2023.docx",
            "past_paper/maths-2021.vtt",
            "exams/summer.pdf",
            "year1/midterm2.pdf",
            "week4/final.pptx",
            "mock-exam/maths.pdf",
        ):
            self.assertEqual(self.infer(rel), "past_paper", rel)
        for name in ("CS101_Midterm.pdf", "final.vtt", "mock2023.docx", "exam2023.pdf"):
            self.assertEqual(self.infer(name, root=None), "past_paper", name)

    def test_coursework(self) -> None:
        for rel in (
            "coursework/week2.pdf",
            "cw/task3.md",
            "assignments/quiz2.pdf",
            "homework/hw1.pdf",
            "problem-set-3.pdf",
            "problem set/solutions.md",
            "pset1.pptx",
            "sheet4.pdf",
        ):
            self.assertEqual(self.infer(rel), "coursework", rel)
        for name in ("assignment2.pdf", "hw3.md", "cw2.pdf"):
            self.assertEqual(self.infer(name, root=None), "coursework", name)

    def test_lab(self) -> None:
        for rel in (
            "lab1/safety.pdf",
            "labs/week2.pdf",
            "tutorials/week3.md",
            "tut2.pdf",
            "practical-3.docx",
            "workshops/intro.pdf",
            "seminars/ethics.pdf",
            "exercises/warmup.md",
        ):
            self.assertEqual(self.infer(rel), "lab", rel)

    def test_lecture(self) -> None:
        for rel in (
            "lectures/week1.pdf",
            "lecture4.pdf",
            "lec02.pptx",
            "slides/week3.pptx",
            "recordings/week2.vtt",
            "transcript-week4.vtt",
            "handouts/week1.pdf",
            "handout1.docx",
        ):
            self.assertEqual(self.infer(rel), "lecture", rel)

    def test_notes(self) -> None:
        for rel in (
            "notes/summary.md",
            "note3.md",
            "summary/week2.pdf",
            "revision/cheatsheet.docx",
            "cheatsheet.pdf",
            "study-guide.md",
        ):
            self.assertEqual(self.infer(rel), "notes", rel)

    def test_precedence(self) -> None:
        cases = {
            "week4/lecture-notes-past-paper.pdf": "past_paper",
            "exam-homework.pdf": "past_paper",
            "assignment-lab.md": "coursework",
            "hw-tut.md": "coursework",
            "lab-lecture.pdf": "lab",
            "lecture-notes.md": "lecture",
            "notes-slides.pdf": "lecture",
            "lecture-summary.pdf": "lecture",
        }
        for rel, expected in cases.items():
            self.assertEqual(self.infer(rel), expected, rel)

    def test_compound_keywords_match_atomically(self) -> None:
        cases = {
            "cheat-sheet.pdf": "notes",
            "revision/cheat sheet.md": "notes",
            "cheat-sheets.pdf": "notes",
            "cheat sheet revision.pdf": "notes",
            # a keyword outside the consumed compound span still follows precedence
            "cheat-sheet-coursework.pdf": "coursework",
            "problem-set-notes.pdf": "coursework",
            "past-paper-notes.pdf": "past_paper",
        }
        for rel, expected in cases.items():
            self.assertEqual(self.infer(rel), expected, rel)

    def test_phrases_never_join_across_segments(self) -> None:
        self.assertEqual(self.infer("past/paper/lecture.pdf"), "lecture")
        self.assertIsNone(self.infer("past/papers/2023.pdf"))
        self.assertIsNone(self.infer("problem/set/answers.pdf"))
        # a compound inside a single segment still matches
        self.assertEqual(self.infer("Past Papers/2023.pdf"), "past_paper")
        self.assertEqual(self.infer("problem-set/week1.pdf"), "coursework")

    def test_word_boundary_safety(self) -> None:
        for name in (
            "collaborate.md",
            "annotations.md",
            "reflect.py",
            "notepad.md",
            "finally.md",
            "example.pdf",
            "mockingbird.md",
            "spreadsheet.xlsx",
            "worksheet2.pdf",
            "laboratory-safety.md",
        ):
            self.assertIsNone(self.infer(name, root=None), name)
        self.assertIsNone(self.infer("ml/collaborate/report.md"))

    def test_case_insensitive(self) -> None:
        self.assertEqual(self.infer("LECTURES/Week1.PDF"), "lecture")
        self.assertEqual(self.infer("Finals/Mock_Exam.PPTX"), "past_paper")
        self.assertEqual(self.infer("STUDY-Guide/Notes.MD"), "notes")

    def test_plural_and_numbered_forms(self) -> None:
        cases = {
            "labs/safety.md": "lab",
            "lecture4.pdf": "lecture",
            "lec02.pptx": "lecture",
            "exams/2023.pdf": "past_paper",
            "tutorials/week3.docx": "lab",
            "handouts/week1.pdf": "lecture",
            "sheets/quiz2.pdf": "coursework",
            "assignments/hw1.pdf": "coursework",
        }
        for rel, expected in cases.items():
            self.assertEqual(self.infer(rel), expected, rel)

    def test_root_scopes_the_searched_segments(self) -> None:
        paper = ROOT / "Past Papers" / "2023.pdf"
        self.assertEqual(infer_material_type(paper, ROOT), "past_paper")
        self.assertIsNone(infer_material_type(paper))

    def test_path_outside_root_uses_filename_only(self) -> None:
        outside = Path("/elsewhere/labs")
        self.assertIsNone(infer_material_type(outside / "report.md", ROOT))
        self.assertEqual(infer_material_type(outside / "exam.md", ROOT), "past_paper")
        self.assertIsNone(infer_material_type(ROOT, ROOT))


class NormalizeMaterialTypeTests(unittest.TestCase):
    def test_canonical_values_round_trip(self) -> None:
        for material in MATERIAL_TYPES:
            self.assertEqual(normalize_material_type(material), material)

    def test_separator_and_case_variants(self) -> None:
        for value in (
            "past-paper",
            "past paper",
            "past_paper",
            "Past Paper",
            "PAST_PAPER",
            "  past-paper  ",
            "past--paper",
        ):
            self.assertEqual(normalize_material_type(value), "past_paper", value)

    def test_none_passes_through(self) -> None:
        self.assertIsNone(normalize_material_type(None))

    def test_blank_raises_with_choices(self) -> None:
        for value in ("", "   "):
            with self.assertRaises(ValueError) as ctx:
                normalize_material_type(value)
            message = str(ctx.exception)
            for material in MATERIAL_TYPES:
                self.assertIn(material, message)

    def test_invalid_raises_with_choices(self) -> None:
        for value in ("quiz", "pastpaper", "lecture-notes", "past papers!"):
            with self.assertRaises(ValueError) as ctx:
                normalize_material_type(value)
            message = str(ctx.exception)
            self.assertIn(value, message)
            for material in MATERIAL_TYPES:
                self.assertIn(material, message)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            normalize_material_type(123)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
