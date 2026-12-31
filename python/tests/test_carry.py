"""probe_carry helpers: python -m pytest tests/test_carry.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np

import probe_carry


def test_carry_start_finds_first_real_move():
    t = np.arange(0, 20, 0.05)
    P = np.tile([100.0, 100, 90, 80, 30, 1], (len(t), 1))
    P[:, 1] += np.clip(t - 8, 0, None) * 5            # turn starts at 8 s, 5 deg/s
    tc = probe_carry.carry_start(t, P, t_grasp=4.0)
    assert 8.5 < tc < 8.8                              # 3 deg after the start
    assert probe_carry.carry_start(t, P[:, :] * 0 + P[0], 4.0) is None


def test_summarize_tells_following_from_average():
    true = np.array([-20, -10, 10, 20, -15, 15.0])
    good = probe_carry.summarize(true, true * 0.9, true)
    flat = probe_carry.summarize(true, np.full(6, 2.0), true)
    assert 'follows' in probe_carry.verdict(good)
    assert 'does not find the dish' in probe_carry.verdict(flat)
