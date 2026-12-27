"""The catalogue's configuration types: catalogues, references and catalogue changes (docs/catalogue.md)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union


@dataclass(frozen=True)
class CatalogueObject:
    """An object with no events of its own (a customer, a product), in an organization's catalogue."""

    id: str
    attributes: Tuple[Tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class CataloguePool:
    """A generated catalogue: size objects, <name>-1 to <name>-<size>, their attributes drawn at the start."""

    size: int
    attributes: Tuple[Dict[str, Any], ...] = ()


@dataclass(frozen=True)
class Computed:
    """A 'with' value: function over the attribute source of the objects, and initial, as aggregate does."""

    function: str
    source: str
    initial: Optional[float] = None


@dataclass(frozen=True)
class QuantityFrom:
    """A pick's quantity read from a case attribute when the case is created."""

    case_attribute: str


@dataclass(frozen=True)
class Between:
    """A change's amount drawn uniformly from [low, high], for each object at each moment of the change."""

    low: float
    high: float


@dataclass(frozen=True)
class CatalogueChange:
    """A change of a catalogue attribute on the clock, from catalogue_changes (docs/catalogue.md, "Changes");
    objects None changes every object of the catalogue."""

    catalogue: str
    attribute: str
    operation: str
    value: Any  # a fixed amount, or Between
    every: Optional[timedelta] = None
    at: Optional[datetime] = None
    round: Optional[int] = None
    objects: Optional[Tuple[str, ...]] = None

    def applied(self, value, amount):
        """The attribute's value after this change by amount, its own or drawn from its range, value before it."""
        if self.operation == "multiply":
            value = value * amount
        elif self.operation == "add":
            value = value + amount
        else:
            value = amount
        return value if self.round is None else round(value, self.round)


@dataclass(frozen=True)
class Reference:
    """Picks objects of one of its organization's catalogues for each case, which join the case's objects of the
    catalogue's type (docs/catalogue.md, "References"); as_name keeps a copy of them under a name of its own."""

    catalogue: str
    pick: Union[str, Tuple[Tuple[str, float], ...]]
    with_attributes: Tuple[Tuple[str, Union[str, Computed]], ...] = ()  # JSON "with"
    quantity: Union[None, int, QuantityFrom] = None
    as_name: Optional[str] = None  # JSON "as"
    process: str = ""  # set by its ProcessSpec
    number: int = 0  # its place in its process's references, set by its ProcessSpec

    @property
    def picked_into(self) -> str:
        """The slot it picks into, whose ids its 'with' reads: no log column shows it, and the engine empties it into
        the case's objects at the case's start."""
        return f"references[{self.number}]"


def outside_id(organization: str, catalogue: str, object_id: str) -> str:
    """A catalogue object's id outside its organization: in its engines' logs, messages and final reports, and in the
    combined OCEL file. Inside the organization's settings, its id stays the short one."""
    return f"{organization}-{catalogue}-{object_id}"


def catalogue_ids(name, entry) -> List[str]:
    """The ids known when the run starts: a pool's are its numbers, from 1; outside the organization they carry the
    organization and the catalogue (see outside_id)."""
    if isinstance(entry, CataloguePool):
        return [str(number) for number in range(1, entry.size + 1)] if isinstance(entry.size, int) else []
    return [obj.id for obj in entry]
