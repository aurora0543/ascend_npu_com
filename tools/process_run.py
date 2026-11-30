"""Backward-compatible wrapper; use ``python3 tools/plot.py``."""
import warnings

from plot import main

if __name__ == "__main__":
    warnings.warn("tools/process_run.py is deprecated; use tools/plot.py", DeprecationWarning)
    main()
