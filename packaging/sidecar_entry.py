"""Frozen service entry point (also works without PyInstaller for smoke tests)."""

import faulthandler
import multiprocessing
import os
import sys

from seekr.cli import app

if __name__ == "__main__":
    multiprocessing.freeze_support()
    # Opt-in hang diagnostics for packaging smoke tests: dump every thread's
    # stack (file, line and function names only) to stderr every N seconds.
    dump_after = os.environ.get("SEEKR_STACK_DUMP_AFTER_S")
    if dump_after and sys.stderr is not None:
        faulthandler.dump_traceback_later(float(dump_after), repeat=True, file=sys.stderr)
    app()
