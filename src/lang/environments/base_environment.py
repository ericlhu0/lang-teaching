"""Environment Base Class."""

import abc
from pathlib import Path


class Env[S, O, A, T](abc.ABC):
    """Base class for environments."""

    @abc.abstractmethod
    def reset(self) -> None:
        """Reset Environment."""

    @abc.abstractmethod
    def step(self, act: A) -> None:
        """Step with action."""

    @abc.abstractmethod
    def get_state(self) -> S:
        """Get the full environment state."""

    @abc.abstractmethod
    def set_state(self, state: S) -> None:
        """Set the full environment state."""

    @abc.abstractmethod
    def get_obs(self) -> O:
        """Get observation."""

    @abc.abstractmethod
    def plot_trajectory(self, trajs: list[T], outfile: Path) -> None:
        """Save a plot of the trajectories to outfile."""
