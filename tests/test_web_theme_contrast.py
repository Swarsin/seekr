"""WCAG contrast checks for the light and dark web themes."""

from __future__ import annotations

import re
from pathlib import Path

STYLES = Path(__file__).resolve().parents[1] / "src" / "seekr" / "web_assets" / "styles.css"

_ROOT_RE = re.compile(r":root\s*\{([^}]*)\}", re.DOTALL)
_VAR_RE = re.compile(r"--([a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{6})\s*;")

# foreground variable, background variable, minimum WCAG contrast ratio.
CONTRAST_PAIRS = (
    ("ink", "paper", 7.0),
    ("ink-faint", "paper", 4.5),
    ("ink-faint", "paper-shade", 4.5),
    ("on-blue", "blue", 4.5),
    ("on-blue", "blue-deep", 4.5),
    ("alert", "alert-wash", 4.5),
)


def _rgb(hex_colour: str) -> tuple[float, float, float]:
    value = hex_colour.lstrip("#")
    return tuple(int(value[index:index + 2], 16) / 255 for index in (0, 2, 4))


def _relative_luminance(hex_colour: str) -> float:
    def linear(channel: float) -> float:
        return channel / 12.92 if channel <= 0.03928 else ((channel + 0.055) / 1.055) ** 2.4

    red, green, blue = (linear(channel) for channel in _rgb(hex_colour))
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _contrast(foreground: str, background: str) -> float:
    first = _relative_luminance(foreground)
    second = _relative_luminance(background)
    lighter, darker = max(first, second), min(first, second)
    return (lighter + 0.05) / (darker + 0.05)


def _variables(block: str) -> dict[str, str]:
    return {name: value for name, value in _VAR_RE.findall(block)}


def _dark_root(css: str) -> str:
    marker = re.search(r"@media\s*\(prefers-color-scheme:\s*dark\)\s*\{", css)
    assert marker is not None, "the dark prefers-color-scheme media block is missing"
    depth = 1
    for index in range(marker.end(), len(css)):
        if css[index] == "{":
            depth += 1
        elif css[index] == "}":
            depth -= 1
            if depth == 0:
                roots = _ROOT_RE.findall(css[marker.end():index])
                assert len(roots) == 1, "the dark media block must contain one :root"
                return roots[0]
    raise AssertionError("the dark prefers-color-scheme media block is unterminated")


def test_light_and_dark_theme_contrast() -> None:
    css = STYLES.read_text(encoding="utf-8")
    roots = _ROOT_RE.findall(css)
    assert roots, f"no :root block found in {STYLES}"

    light = _variables(roots[0])
    dark = dict(light)
    dark.update(_variables(_dark_root(css)))
    schemes = {"light": light, "dark": dark}

    for scheme, variables in schemes.items():
        for foreground, background, minimum in CONTRAST_PAIRS:
            for name in (foreground, background):
                assert name in variables, f"{scheme} theme is missing --{name}"
            ratio = _contrast(variables[foreground], variables[background])
            assert ratio >= minimum, (
                f"{scheme} theme: --{foreground} ({variables[foreground]}) on "
                f"--{background} ({variables[background]}) has contrast "
                f"{ratio:.2f}:1, below the required {minimum:.1f}:1"
            )
