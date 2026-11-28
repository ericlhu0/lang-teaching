"""2D continuous environment."""

from typing import TypeAlias

import numpy as np

from lang.environments.base_environment import Env

# All are 2D vectors with shape (2,).
State: TypeAlias = np.ndarray
Obs: TypeAlias = np.ndarray
Act: TypeAlias = np.ndarray


class Continuous2DEnv(Env[State, Obs, Act]):
    """A point agent in a 2D plane; actions are added to its (x, y) position.

    Actions are stochastic: each step adds zero-mean Gaussian noise (std 0.1) to the
    action, sampled independently for the x and y components.
    """

    def __init__(self) -> None:
        self._reset_state = np.zeros(2)
        self._state = np.zeros(2)
        self.reset()

    def reset(self) -> None:
        self.set_state(self._reset_state)

    def step(self, act: Act) -> None:
        act = act + np.random.normal(0, 0.1, size=2)
        self._state = self._state + act

    def get_state(self) -> State:
        return self._state

    def set_state(self, state: State) -> None:
        self._state = state

    def get_obs(self) -> Obs:
        return self._state
