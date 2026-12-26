"""One organization's setup: its engines, built from its own settings only (docs/orchestrator.md)."""
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

from prosimos.multiprocess.organization.catalogue.model import CatalogueObject
from prosimos.multiprocess.organization.catalogue.picks import drawn_catalogues, picks_of
from prosimos.multiprocess.organization.catalogue.timetable import Timetable
from prosimos.multiprocess.organization.prosimos_engine import ProsimosEngine
from prosimos.multiprocess.organization.settings import Organization


@dataclass(frozen=True)
class OrganizationSetup:
    """What an organization's setup builds: an engine per process, keyed by process name, and its catalogues as the
    run starts with the timetable that changes them, which the combined OCEL output writes."""

    engines: Dict[str, ProsimosEngine]
    catalogues: Dict[str, List[CatalogueObject]]
    timetable: Timetable


def set_up(organization: Organization, start_datetime: datetime, seed: Optional[int] = None,
           log_writers: Optional[Dict[str, Any]] = None) -> OrganizationSetup:
    """Builds the organization's engines, in process name order, from its settings alone: its processes see its
    catalogues and no other organization's. log_writers: process name -> what its engine writes its log rows to; a
    process without one writes no log. Without a seed, the catalogues, then the picks, then the engines are seeded
    from the global generators, in that order."""
    log_writers = log_writers or {}
    catalogues = drawn_catalogues(organization, seed)
    timetable = Timetable(organization.catalogue_changes, start_datetime, seed)
    picks = {spec.name: picks_of(spec, seed, catalogues, timetable) for spec in organization.processes}
    engines = {spec.name: ProsimosEngine(spec, start_datetime, log_writers.get(spec.name), seed,
                                         tuple(picks[spec.name]), organization=organization, catalogues=catalogues,
                                         timetable=timetable)
               for spec in sorted(organization.processes, key=lambda spec: spec.name)}
    return OrganizationSetup(engines, catalogues, timetable)
