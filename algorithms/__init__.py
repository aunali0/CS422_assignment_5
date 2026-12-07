"""Algorithm registry and the shared preallocated-buffer interface.

AllGather outputs have shape (ranks, input elements). Broadcast outputs have
shape (input elements,) and receive rank zero's input. Inputs stay unchanged.
Every implementation must complete all send/receive requests before returning.
Functions accept (local_input, output, *, trace=None).
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from .ring_allgather import ring_allgather
from .recursive_allgather import recursive_allgather
from .swing_allgather import swing_allgather
from .binary_tree_broadcast import binary_tree_broadcast
from .binomial_broadcast import binomial_broadcast

Collective = Literal["allgather", "broadcast"]
COLLECTIVES = ("allgather", "broadcast")
COLLECTIVE_NAMES = {"allgather": "AllGather", "broadcast": "Broadcast"}


def output_shape(collective: Collective, ranks: int, count: int) -> tuple[int, ...]:
    if collective == "allgather":
        return (ranks, count)
    if collective == "broadcast":
        return (count,)
    raise ValueError(f"Unknown collective: {collective}.")


@dataclass(frozen=True)
class Algorithm:
    name: str
    run: Callable[..., None]
    collective: Collective = "allgather"
    power_of_two_only: bool = False

    def supports_ranks(self, ranks: int) -> bool:
        return ranks > 0 and (not self.power_of_two_only or ranks & (ranks - 1) == 0)


ALGORITHMS: dict[str, Algorithm] = {
    "ring": Algorithm("Ring AllGather", ring_allgather),
    "recursive": Algorithm(
        "Recursive Doubling AllGather", recursive_allgather, power_of_two_only=True
    ),
    "swing": Algorithm("Swing AllGather", swing_allgather, power_of_two_only=True),
    "binary_tree": Algorithm("Binary Tree Broadcast", binary_tree_broadcast, "broadcast"),
    "binomial": Algorithm("Binomial Tree Broadcast", binomial_broadcast, "broadcast"),
}
