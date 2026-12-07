"""Adaptors that let ``run_ladder`` train a library's agents.

Each loads its library on first use, so ``import probing_environments``
needs none of them: ``from probing_environments.adaptors import SB3`` needs
the ``[sb3]`` extra.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from probing_environments.adaptors.sb3 import SB3


def __getattr__(name: str):
    if name == "SB3":
        # pylint: disable-next=import-outside-toplevel,redefined-outer-name
        from probing_environments.adaptors.sb3 import SB3

        return SB3
    raise AttributeError(name)


__all__ = ["SB3"]
