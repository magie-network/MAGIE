"""Compatibility entry point for :mod:`magie.live_magpy_display`."""

from magie.live_magpy_display import Monitor, corrected_copy, main, make_samples, run_live_display

__all__ = ["Monitor", "corrected_copy", "main", "make_samples", "run_live_display"]

if __name__ == "__main__":
    main()
