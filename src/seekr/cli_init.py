"""The ``seekr init`` command for one-command setup and demo mode."""

from __future__ import annotations

import os
import re
import shlex
import shutil
import stat as stat_module
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import NoReturn

import typer

import seekr

from . import cli_index, config, provision, setup_flow, web_config
from .config import Config, ConfigError
from .indexer import Indexer, SyncReport
from .lifecycle import LifecycleError, lifecycle_lock
from .web_contract import ApiError

__all__ = ["init", "register"]


def _fatal(message: str) -> NoReturn:
    typer.echo(f"seekr init: {message}", err=True)
    raise typer.Exit(code=1)


def _validate_model_dir(raw_path: Path | str | None) -> Path | None:
    if raw_path is None:
        return None
    candidate = Path(raw_path).expanduser()
    if not candidate.exists():
        _fatal(f"model directory does not exist: {candidate}")
    if not candidate.is_dir():
        _fatal(f"model path is not a directory: {candidate}")
    return candidate.resolve()


def _embedding_model_cached() -> bool:
    assets = provision.assets_for(Config())
    return all(
        provision.is_cached(asset)
        for asset in assets
        if asset.purpose == "embedding"
    )


def _render_config(
    roots: list[Path] | tuple[Path, ...],
    *,
    db_path: Path | None = None,
    embed_model: Path | None = None,
) -> str:
    text = setup_flow.render_config(roots, db_path=db_path)
    if embed_model is not None:
        text += f"embed_model = {web_config.toml_string(os.fspath(embed_model))}\n"
    return text


_EMBED_MODEL_LINE = re.compile(
    r"(?m)^(?P<indent>[ \t]*)embed_model[ \t]*=[ \t]*"
    r"(?P<value>\"(?:[^\"\\]|\\.)*\"|'[^']*'|[^#\r\n]*)"
    r"(?P<trailing>[ \t]*(?:#[^\r\n]*)?)(?P<eol>\r?)$"
)


def _set_embed_model(config_path: Path, embed_model: Path) -> None:
    """Update ``embed_model`` in an existing config, preserving other bytes."""
    encoded = web_config.toml_string(os.fspath(embed_model))
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read config file {config_path}: {exc}") from exc

    def replace_line(match: re.Match[str]) -> str:
        return (
            f"{match.group('indent')}embed_model = {encoded}"
            f"{match.group('trailing')}{match.group('eol')}"
        )

    updated, count = _EMBED_MODEL_LINE.subn(replace_line, text, count=1)
    if count == 0:
        if updated and not updated.endswith("\n"):
            updated += "\n"
        updated += f"embed_model = {encoded}\n"

    try:
        parsed = tomllib.loads(updated)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(
            f"cannot update embed_model in {config_path}: {exc}"
        ) from exc
    if parsed.get("embed_model") != os.fspath(embed_model):
        raise ConfigError(
            f"cannot update embed_model in {config_path}; remove any duplicate "
            "or multiline embed_model entry and retry"
        )

    try:
        mode = stat_module.S_IMODE(config_path.stat().st_mode)
    except OSError:
        mode = None
    setup_flow.write_config(config_path, updated, force=True)
    if mode is not None:
        try:
            os.chmod(config_path, mode)
        except OSError:
            pass


def _validate_directory(raw_path: Path | str) -> Path:
    candidate = Path(raw_path).expanduser()
    if not candidate.exists():
        _fatal(f"folder does not exist: {candidate}")
    if not candidate.is_dir():
        _fatal(f"path is not a directory: {candidate}")
    return candidate.resolve()


def _resolve_user_roots(raw_paths: list[Path] | None, *, yes: bool) -> list[Path]:
    if raw_paths:
        selected = raw_paths
    elif yes:
        _fatal("pass the folder to index, e.g. seekr init ~/Documents/ai-course")
    else:
        default_dir = str(
            setup_flow.suggest_windows_documents() or (Path.home() / "Documents")
        )
        entered = typer.prompt("Folder with your notes", default=default_dir)
        stripped = entered.strip()
        if not stripped:
            _fatal("folder path must not be empty")
        selected = [Path(stripped)]

    resolved: list[Path] = []
    seen: set[Path] = set()
    for item in selected:
        validated = _validate_directory(item)
        if validated not in seen:
            seen.add(validated)
            resolved.append(validated)
    return resolved


def _format_weeks(weeks: tuple[int, ...]) -> str:
    if len(weeks) == 1:
        return f"week {weeks[0]}"
    if weeks == tuple(range(weeks[0], weeks[-1] + 1)):
        return f"weeks {weeks[0]}-{weeks[-1]}"
    return f"weeks {', '.join(str(week) for week in weeks)}"


def _print_scan_summary(summary: setup_flow.ScanSummary) -> None:
    if summary.files_by_kind:
        breakdown = ", ".join(
            f"{count} {kind}" for kind, count in sorted(summary.files_by_kind.items())
        )
        typer.echo(f"Found {summary.total} files: {breakdown}")
    else:
        typer.echo(f"Found {summary.total} files.")

    if summary.modules:
        parts = []
        for mod, weeks in sorted(summary.modules.items()):
            if weeks:
                parts.append(f"{mod} ({_format_weeks(weeks)})")
            else:
                parts.append(mod)
        typer.echo(f"Modules: {', '.join(parts)}")


def _pull_models(*, yes: bool, config_path: Path | None = None) -> None:
    cmd = [sys.executable, "-m", "seekr", "models", "pull", "--grammars"]
    if yes:
        cmd.append("--yes")

    had_prev = "SEEKR_CONFIG" in os.environ
    prev_val = os.environ.get("SEEKR_CONFIG")
    try:
        if config_path is not None:
            os.environ["SEEKR_CONFIG"] = str(config_path)
        proc = subprocess.run(cmd, check=False)
    finally:
        if config_path is not None:
            if had_prev and prev_val is not None:
                os.environ["SEEKR_CONFIG"] = prev_val
            else:
                os.environ.pop("SEEKR_CONFIG", None)

    if proc.returncode != 0:
        _fatal("model download failed or was aborted")


def _print_index_report(report: SyncReport) -> None:
    indexed_count = report.added + report.updated
    parts = [
        f"{report.added} added",
        f"{report.updated} updated",
        f"{report.unchanged} unchanged",
    ]
    if report.skipped:
        parts.append(f"{report.skipped} skipped")
    if report.errors:
        parts.append(f"{len(report.errors)} errors")
    typer.echo(f"Indexed {indexed_count} file(s) ({', '.join(parts)})")
    for path, message in report.errors:
        typer.echo(f"error: {path}: {message}", err=True)
    for path, message in report.warnings:
        typer.echo(f"warning: {path}: {message}", err=True)


def _index_roots(cfg: Config, roots: list[Path], total_files: int) -> None:
    try:
        embedder = cli_index._build_embedder(cfg)
        with lifecycle_lock(cfg.db_path, shared=True):
            store = cli_index._open_store(cfg, embedder.dim)
            try:
                with typer.progressbar(length=total_files, label="Indexing") as bar:
                    report = Indexer(store, embedder, cfg).sync(
                        roots,
                        on_file=lambda _path: bar.update(1),
                    )
                store.set_last_error_count(len(report.errors))
            finally:
                store.close()
    except typer.Exit:
        raise
    except (LifecycleError, Exception) as exc:  # noqa: BLE001 - CLI boundary
        _fatal(str(exc))
    _print_index_report(report)


def config_env_prefix(config_path: Path | str, *, platform: str = sys.platform) -> str:
    """Return the shell prefix that sets ``SEEKR_CONFIG`` before a command.

    POSIX shells get ``SEEKR_CONFIG=<path> cmd`` (shell-quoted, for that one
    command).  Windows gets PowerShell, ``$env:SEEKR_CONFIG = '<path>'; cmd``
    (set for the rest of the session), single-quoted with embedded quotes
    doubled so backslashes stay literal.
    """
    value = str(config_path)
    if platform == "win32":
        quoted = value.replace("'", "''")
        return f"$env:SEEKR_CONFIG = '{quoted}'; "
    return f"SEEKR_CONFIG={shlex.quote(value)} "


def _print_examples(commands: list[str], *, env_prefix: str = "") -> None:
    typer.echo("Try these commands:")
    for cmd in commands:
        typer.echo(f"  {env_prefix}{cmd}")


def _copy_demo_course(demo_dest: Path) -> None:
    src_course = seekr.demo_course_path()
    if not src_course.is_dir():
        _fatal(f"packaged demo course not found at {src_course}")

    try:
        if demo_dest.is_symlink():
            demo_dest.unlink()
        elif demo_dest.exists():
            if demo_dest.is_dir():
                shutil.rmtree(demo_dest)
            else:
                demo_dest.unlink()

        demo_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_course, demo_dest)
    except OSError as exc:
        _fatal(f"cannot copy demo course to {demo_dest}: {exc}")


def _run_demo(
    *, yes: bool, no_download: bool, model_dir: Path | None = None
) -> None:
    if no_download and model_dir is None and not _embedding_model_cached():
        _fatal(
            "the default embedding model is not available locally; run "
            "`seekr models pull` or pass `--model-dir /path/to/model`"
        )

    data_dir = config.default_data_dir()
    demo_dest = data_dir / "demo-course"
    _copy_demo_course(demo_dest)

    cfg_path = config.default_config_path()
    has_existing = cfg_path.exists() or cfg_path.is_symlink()

    if not has_existing:
        summary = setup_flow.scan_roots([demo_dest], Config())
        _print_scan_summary(summary)
        try:
            setup_flow.write_config(
                cfg_path,
                _render_config([demo_dest], embed_model=model_dir),
                force=False,
            )
            typer.echo(f"Config written to {cfg_path}")
            if not no_download and model_dir is None:
                _pull_models(yes=yes)
            active_cfg = config.load_config(cfg_path)
        except (ConfigError, FileExistsError, OSError) as exc:
            _fatal(str(exc))
        _index_roots(active_cfg, [demo_dest], summary.total)
        _print_examples(setup_flow.example_commands(summary))
        return

    demo_toml = cfg_path.parent / "demo.toml"
    demo_db = data_dir / "demo.db"
    summary = setup_flow.scan_roots(
        [demo_dest], Config(roots=(demo_dest,), db_path=demo_db)
    )
    _print_scan_summary(summary)
    try:
        setup_flow.write_config(
            demo_toml,
            _render_config([demo_dest], db_path=demo_db, embed_model=model_dir),
            force=True,
        )
        typer.echo(f"Demo config written to {demo_toml}")
        if not no_download and model_dir is None:
            _pull_models(yes=yes, config_path=demo_toml)
        active_cfg = config.load_config(demo_toml)
    except (ConfigError, FileExistsError, OSError) as exc:
        _fatal(str(exc))
    _index_roots(active_cfg, [demo_dest], summary.total)
    env_prefix = config_env_prefix(demo_toml)
    _print_examples(setup_flow.example_commands(summary), env_prefix=env_prefix)


def init(
    paths: list[Path] = typer.Argument(
        None,
        metavar="PATH",
        help="Folder(s) with your notes or code to index.",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Accept prompts without asking.",
    ),
    no_download: bool = typer.Option(
        False,
        "--no-download",
        help="Skip downloading models and code grammars.",
    ),
    model_dir: Path | None = typer.Option(
        None,
        "--model-dir",
        metavar="PATH",
        help="Use a local model directory instead of downloading the default model.",
    ),
    demo: bool = typer.Option(
        False,
        "--demo",
        help="Copy and index the packaged demo course.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Replace roots in an existing config file.",
    ),
) -> None:
    """Set up seekr, write config.toml, download models, and build the first index."""
    raw_paths = list(paths) if isinstance(paths, (list, tuple)) and paths else None
    yes_flag = yes if isinstance(yes, bool) else False
    no_download_flag = no_download if isinstance(no_download, bool) else False
    demo_flag = demo if isinstance(demo, bool) else False
    force_flag = force if isinstance(force, bool) else False
    model_dir_flag = _validate_model_dir(model_dir)

    if demo_flag:
        if raw_paths:
            _fatal("cannot combine PATH arguments with --demo")
        _run_demo(
            yes=yes_flag, no_download=no_download_flag, model_dir=model_dir_flag
        )
        return

    resolved_roots = _resolve_user_roots(raw_paths, yes=yes_flag)

    cfg_path = config.default_config_path()
    if cfg_path.is_file() and not force_flag:
        _fatal(f"config already exists at {cfg_path}; use --force to replace it")
    if (cfg_path.exists() or cfg_path.is_symlink()) and not cfg_path.is_file():
        _fatal(f"config path exists and is not a regular file: {cfg_path}")

    try:
        base_cfg = (
            config.load_config(cfg_path)
            if (cfg_path.is_file() and force_flag)
            else Config()
        )
    except ConfigError as exc:
        _fatal(str(exc))

    summary = setup_flow.scan_roots(resolved_roots, base_cfg)
    _print_scan_summary(summary)

    try:
        if cfg_path.is_file():
            setup_flow.replace_roots(cfg_path, resolved_roots)
            if model_dir_flag is not None:
                _set_embed_model(cfg_path, model_dir_flag)
        else:
            setup_flow.write_config(
                cfg_path,
                _render_config(resolved_roots, embed_model=model_dir_flag),
                force=False,
            )
    except (ApiError, ConfigError, FileExistsError, OSError) as exc:
        message = exc.message if isinstance(exc, ApiError) else str(exc)
        _fatal(message)

    typer.echo(f"Config written to {cfg_path}")

    if not no_download_flag and model_dir_flag is None:
        _pull_models(yes=yes_flag)

    try:
        active_cfg = config.load_config(cfg_path)
    except ConfigError as exc:
        _fatal(str(exc))

    _index_roots(active_cfg, list(active_cfg.roots), summary.total)
    _print_examples(setup_flow.example_commands(summary))


def register(app: typer.Typer) -> None:
    """Register the ``init`` command on *app*."""
    app.command("init")(init)
