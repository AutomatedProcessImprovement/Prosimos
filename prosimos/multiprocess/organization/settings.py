"""One organization's settings: its processes and catalogues, as its setup receives them."""
import dataclasses
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

from prosimos.multiprocess.organization.catalogue.model import (CatalogueChange, CatalogueObject, CataloguePool,
                                                                Reference)


@dataclass(frozen=True)
class ProcessSpec:
    """One process of a configuration: its model, its settings and how it is written to the OCEL file."""

    name: str
    bpmn_path: str
    json_path: str
    arrivals: Optional[int] = None  # how many cases arrive; None for a process started by messages
    references: Tuple["Reference", ...] = ()

    def __post_init__(self):
        # each reference knows the process whose entry lists it
        object.__setattr__(self, "references", tuple(dataclasses.replace(reference, process=self.name, number=number)
                                                     for number, reference in enumerate(self.references)))


@dataclass(frozen=True)
class Organization:
    """A business: a box around its processes and catalogues. Engines never learn their organization."""

    name: str
    processes: List[ProcessSpec] = field(default_factory=list)
    # name -> objects with no events of their own, shared by its processes
    catalogues: Dict[str, Union[List[CatalogueObject], CataloguePool]] = field(default_factory=dict)
    # how its catalogues' attributes change over the run, in order (see Timetable)
    catalogue_changes: Tuple[CatalogueChange, ...] = ()
    # catalogue name -> the only processes whose references may name it; a catalogue not listed is open to all
    catalogue_access: Dict[str, List[str]] = field(default_factory=dict)
    # the names of its catalogues whose objects and changes are left out, as one process sees it (see seen_by)
    hidden_catalogues: Tuple[str, ...] = ()

    @property
    def catalogue_names(self):
        """The names of all its catalogues, also those whose contents are hidden."""
        return (*self.catalogues, *self.hidden_catalogues)

    def may_use(self, process: str, catalogue: str) -> bool:
        return catalogue not in self.catalogue_access or process in self.catalogue_access[catalogue]

    def seen_by(self, process: str) -> "Organization":
        """The organization as the engine of one of its processes gets it: the objects and changes of the catalogues
        the process may use, and only the names of the others, so that it recognizes their ids."""
        hidden = tuple(name for name in self.catalogues if not self.may_use(process, name))
        return dataclasses.replace(
            self, catalogues={name: entry for name, entry in self.catalogues.items() if name not in hidden},
            catalogue_changes=tuple(change for change in self.catalogue_changes if change.catalogue not in hidden),
            hidden_catalogues=(*self.hidden_catalogues, *hidden))
