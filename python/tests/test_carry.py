"""probe_carry helpers: python -m pytest tests/test_carry.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np

from handservos.probes import probe_carry


def test_carry_start_finds_first_real_move():
    t = np.arange(0, 20, 0.05)
    P = np.tile([100.0, 100, 90, 80, 30, 1], (len(t), 1))
    P[:, 1] += np.clip(t - 8, 0, None) * 5            # turn starts at 8 s, 5 deg/s
    tc = probe_carry.carry_start(t, P, t_grasp=4.0)
    assert 8.5 < tc < 8.8                              # 3 deg after the start
    assert probe_carry.carry_start(t, P[:, :] * 0 + P[0], 4.0) is None
    assert probe_carry.carry_start(t, P, 4.0, joint=2) is None     # only the turn moved


def test_pair_stats_tells_state_from_image_following():
    rng = np.random.default_rng(0)
    ti = rng.normal(0, 20, 60)                          # what the demo owning the angles did
    tj = rng.normal(0, 20, 60)                          # what the demo owning the images did
    by_state = probe_carry.pair_stats(ti + rng.normal(0, 2, 60), ti, tj)
    by_image = probe_carry.pair_stats(tj + rng.normal(0, 2, 60), ti, tj)
    assert 'JOINT ANGLES' in probe_carry.verdict(by_state)
    assert 'IMAGES' in probe_carry.verdict(by_image)
    assert 'does not vary' in probe_carry.verdict(probe_carry.pair_stats(np.zeros(60), ti, tj))
