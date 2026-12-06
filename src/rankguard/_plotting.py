"""Lazy matplotlib helper so lean serving imports never pull plotting dependencies."""

from __future__ import annotations

from typing import Any


def load_pyplot() -> Any:
    """Configure headless Agg backend and return `matplotlib.pyplot`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt
