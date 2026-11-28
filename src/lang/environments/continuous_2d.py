"""2D continuous environment."""

from pathlib import Path
from typing import TypeAlias

import matplotlib.pyplot as plt
import numpy as np

from lang.environments.base_environment import Env

# All are 2D vectors with shape (2,).
ContS: TypeAlias = np.ndarray
ContO: TypeAlias = np.ndarray
ContA: TypeAlias = np.ndarray

ContT: TypeAlias = list[ContS]  # trajectory


class Continuous2DEnv(Env[ContS, ContO, ContA, ContT]):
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

    def step(self, act: ContA) -> None:
        act = act + np.random.normal(0, 0.1, size=2)
        self._state = self._state + act

    def get_state(self) -> ContS:
        return self._state

    def set_state(self, state: ContS) -> None:
        self._state = state

    def get_obs(self) -> ContO:
        return self._state

    def plot_trajectory(self, trajs: list[ContT], outfile: Path) -> None:
        fig, ax = plt.subplots()
        for traj in trajs:
            xy = np.array(traj)
            ax.plot(xy[:, 0], xy[:, 1], "-o", markersize=3)
        starts = np.array([traj[0] for traj in trajs])
        ends = np.array([traj[-1] for traj in trajs])
        ax.plot(starts[:, 0], starts[:, 1], "go", label="start")
        ax.plot(ends[:, 0], ends[:, 1], "rx", label="end")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")
        ax.legend()
        fig.savefig(outfile)
        plt.close(fig)


if __name__ == "__main__":
    np.random.seed(0)
    env = Continuous2DEnv()
    trajectory = [env.get_state()]
    for _ in range(4):
        env.step(np.array([1.0, 1.0]))
        trajectory.append(env.get_state())
    env.plot_trajectory([trajectory], Path("continuous_2d_trajectory.png"))
