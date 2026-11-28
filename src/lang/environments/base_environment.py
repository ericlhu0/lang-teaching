"""Environment Base Class."""

import abc


class Env[StateType, ObsType, ActType](abc.ABC):
    """Base class for environments."""

    @abc.abstractmethod
    def reset(self) -> None:
        """Reset Environment."""

    @abc.abstractmethod
    def step(self, act: ActType) -> None:
        """Step with action."""

    @abc.abstractmethod
    def get_state(self) -> StateType:
        """Get the full environment state."""

    @abc.abstractmethod
    def set_state(self, state: StateType) -> None:
        """Set the full environment state."""

    @abc.abstractmethod
    def get_obs(self) -> ObsType:
        """Get observation."""
