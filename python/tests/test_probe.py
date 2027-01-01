"""probe_policy.evaluate with fake policies: python -m pytest tests/test_probe.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np

from handservos.probes import probe_policy


class Fake:
    def __init__(self, uses_image):
        self.uses_image = uses_image

    def act(self, state, images):
        img = np.mean([v.mean() for v in images.values()]) / 255.0
        out = []
        for k in range(20):
            delta = 0.1 * (np.array(state) - 90.0)            # moves depend on the pose...
            if self.uses_image:
                delta = delta + 20.0 * img                    # ...and on the picture
            out.append(list(np.array(state) + delta))
        return out


def items():
    rng = np.random.default_rng(1)
    return [([70 + i, 90 + 5 * i, 40 + 3 * i, 80, 30, 1],
             {'csi': np.full((18, 32, 3), 20 + 40 * (i % 4), dtype=np.uint8)})
            for i in range(8)]


def test_pose_only_policy_ignores_images():
    r = probe_policy.evaluate(Fake(False), items())
    assert r['image_swap'] == 0 and r['blank'] == 0 and r['state_swap'] > 0
    assert 'matter little' in probe_policy.verdict(r)


def test_policy_that_looks_at_images_is_detected():
    r = probe_policy.evaluate(Fake(True), items())
    assert r['image_swap'] > 0.5 * r['state_swap']
    assert 'matter little' not in probe_policy.verdict(r)
