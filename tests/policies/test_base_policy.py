"""Tests for base_policy.py."""

import numpy as np
import pytest

from lang.environments.continuous_2d import ContA, Continuous2DEnv, ContO
from lang.policies.base_policy import Policy


class _ConstantPolicy(Policy[ContO, ContA]):
    """Always returns the same action."""

    def __init__(self, action: ContA) -> None:
        self._action = action

    def get_action(self, obs: ContO) -> ContA:
        return self._action


def test_policy():
    """Tests for Policy()."""
    with pytest.raises(TypeError):
        Policy()  # type: ignore[abstract]

    np.random.seed(123)
    env = Continuous2DEnv()
    policy = _ConstantPolicy(np.array([1.0, 0.0]))
    for _ in range(3):
        env.step(policy.get_action(env.get_obs()))
    assert np.allclose(env.get_state(), [3.0, 0.0], atol=1.0)
