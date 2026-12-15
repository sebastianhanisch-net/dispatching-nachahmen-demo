"""Gemeinsame Fixtures: die Mini-Instanz, an der jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dnm_scenario import Instanz  # noqa: E402

HAND_P, HAND_D, HAND_W = [4, 3, 3, 2], [4, 6, 4, 3], [2, 3, 1, 1]


@pytest.fixture
def hand():
    """Das Beispiel von Hand: vier Aufträge, Ziel gewichtete Verspätung. Optimum 17 durch 1, 2, 4, 3 (0-basiert 0, 1, 3, 2), eindeutig."""
    return Instanz(HAND_P, HAND_D, HAND_W, "wT")
