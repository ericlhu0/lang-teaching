"""Policy Base Class."""

import abc


class Policy[O, A](abc.ABC):
    """Base class for policies that map observations to actions."""

    @abc.abstractmethod
    def get_action(self, obs: O) -> A:
        """Return the action to take given an observation."""
