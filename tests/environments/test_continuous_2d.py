"""Tests for continuous_2d.py."""

import numpy as np

from lang.environments.continuous_2d import Continuous2DEnv


def test_continuous_2d_env():
    """Tests for Continuous2DEnv()."""
    np.random.seed(123)
    env = Continuous2DEnv()
    env.step(np.array([0.5, -1.0]))
    # Actions are noisy (std 0.1), so the agent lands near, but not on, the target.
    assert np.allclose(env.get_obs(), [0.5, -1.0], atol=0.5)
    assert not np.array_equal(env.get_obs(), [0.5, -1.0])
    env.set_state(np.array([3.0, 4.0]))
    assert np.allclose(env.get_state(), [3.0, 4.0])
    env.reset()
    assert np.allclose(env.get_state(), [0.0, 0.0])
