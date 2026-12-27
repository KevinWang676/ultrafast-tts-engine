"""The scheduler on a simulated GPU, see simulation.py: whatever happens in which order, all sound has to be right, and
nothing may hang or be left over"""

import pytest

from .simulation import SETTINGS, Simulation


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("kind", SETTINGS)
def test_any_order_of_events(kind, seed):
    Simulation(seed, SETTINGS[kind]).run()
