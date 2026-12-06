"""Frozen service entry point (also works without PyInstaller for smoke tests)."""

import multiprocessing

from seekr.cli import app

if __name__ == "__main__":
    multiprocessing.freeze_support()
    app()
