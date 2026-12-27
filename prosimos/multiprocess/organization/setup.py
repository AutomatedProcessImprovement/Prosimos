"""One organization's setup: its engines, built from its own settings only (docs/orchestrator.md)."""
from datetime import datetime
from typing import Any, Callable, Dict, Optional, Union

from prosimos.multiprocess.organization.catalogue.checks import checked_catalogue
from prosimos.multiprocess.organization.catalogue.picks import drawn_catalogues, picks_of
from prosimos.multiprocess.organization.catalogue.timetable import Timetable
from prosimos.multiprocess.organization.prosimos_engine import ProsimosEngine
from prosimos.multiprocess.organization.settings import Organization
from prosimos.multiprocess.organization.settings_file import (InlineOrganization, OrganizationFile, place_of,
                                                              read_settings)


def set_up(source: Union[OrganizationFile, InlineOrganization, Organization], start_datetime: datetime,
           seed: Optional[int] = None, log_writer_for: Optional[Callable[[str], Any]] = None
           ) -> Dict[str, ProsimosEngine]:
    """Reads and checks the organization's settings from where source says they are, and builds its engines from
    them alone: its processes see its catalogues and no other organization's. Returns its engines, keyed by process
    name, in the order its settings list the processes; they are built in process name order. log_writer_for: what a
    process's engine writes its log rows to, asked once per process; None: no logs. Without a seed, the catalogues,
    then the picks, then the engines are seeded from the global generators, in that order."""
    organization = read_settings(source)
    names = [spec.name for spec in organization.processes]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"Process names must be unique, repeated: {repeated}")
    checked_catalogue(organization, **place_of(source))
    catalogues = drawn_catalogues(organization, seed)
    timetable = Timetable(organization.catalogue_changes, start_datetime, seed)
    picks = {spec.name: picks_of(spec, seed, catalogues, timetable, organization.name)
             for spec in organization.processes}
    engines = {spec.name: ProsimosEngine(spec, start_datetime, log_writer_for and log_writer_for(spec.name), seed,
                                         tuple(picks[spec.name]), organization=organization, catalogues=catalogues,
                                         timetable=timetable)
               for spec in sorted(organization.processes, key=lambda spec: spec.name)}
    return {name: engines[name] for name in names}
