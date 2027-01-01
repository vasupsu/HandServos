"""probe_cube helpers: python -m pytest tests/test_cube.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np

from handservos.probes import probe_cube


def test_verdict_separates_seeing_from_not_seeing():
    rng = np.random.default_rng(0)
    true = {n: rng.normal(0, 20, 30) for n in probe_cube.CHECK}
    seeing = {n: probe_cube.cube_stats(v + rng.normal(0, 3, 30), v) for n, v in true.items()}
    blind = {n: probe_cube.cube_stats(rng.normal(0, 20, 30), v) for n, v in true.items()}
    flat = {n: probe_cube.cube_stats(np.full(30, 4.0), v) for n, v in true.items()}
    assert 'follows the cube position in every' in probe_cube.verdict(seeing)
    assert 'does not follow' in probe_cube.verdict(blind)
    assert 'does not react' in probe_cube.verdict(flat)
