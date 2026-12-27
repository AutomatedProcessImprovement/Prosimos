"""One organization's setup: its engines, built from its own settings only (docs/orchestrator.md)."""
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Union

from prosimos.multiprocess.organization.catalogue.checks import checked_catalogue
from prosimos.multiprocess.organization.catalogue.picks import drawn_catalogues, picks_of
from prosimos.multiprocess.organization.catalogue.timetable import Timetable
from prosimos.multiprocess.organization.prosimos_engine import ProsimosEngine
from prosimos.multiprocess.organization.settings import Organization
from prosimos.multiprocess.organization.settings_file import OrganizationFile, read_settings


def set_up(source: Union[OrganizationFile, Organization], start_datetime: datetime,
           seed: Optional[int] = None, process_log_folder: Optional[Union[str, Path]] = None
           ) -> Dict[str, ProsimosEngine]:
    """Reads and checks the organization's settings from where source says they are, and builds its engines from
    them alone: its processes see its catalogues and no other organization's. Returns its engines, keyed by process
    name, in the order its settings list the processes; they are built in process name order. Each engine keeps its
    own log and hands it over in its final report; with process_log_folder, each engine also writes its own log to
    <process>.csv in that folder, created if missing, and its own OCEL file to <process>.ocel.json once it finishes.
    Without a seed, the catalogues, then the picks, then the engines are seeded from the global generators, in that
    order."""
    organization = read_settings(source)
    names = [spec.name for spec in organization.processes]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"Process names must be unique, repeated: {repeated}")
    checked_catalogue(organization, source.path if isinstance(source, OrganizationFile) else None)
    catalogues = drawn_catalogues(organization, seed)
    timetable = Timetable(organization.catalogue_changes, start_datetime, seed)
    # each process gets the objects and changes of only the catalogues it may use, and the names of the others
    seen = {spec.name: organization.seen_by(spec.name) for spec in organization.processes}
    usable = {name: {catalogue: catalogues[catalogue] for catalogue in seen[name].catalogues} for name in seen}
    usable_timetables = {name: timetable.only(seen[name].catalogues) for name in seen}
    picks = {spec.name: picks_of(spec, seed, usable[spec.name], usable_timetables[spec.name], organization.name)
             for spec in organization.processes}
    if process_log_folder is not None:
        Path(process_log_folder).mkdir(parents=True, exist_ok=True)
    engines = {spec.name: ProsimosEngine(spec, start_datetime, seed, tuple(picks[spec.name]),
                                         organization=seen[spec.name], catalogues=usable[spec.name],
                                         timetable=usable_timetables[spec.name],
                                         log_path=None if process_log_folder is None
                                         else Path(process_log_folder) / f"{spec.name}.csv",
                                         ocel_path=None if process_log_folder is None
                                         else Path(process_log_folder) / f"{spec.name}.ocel.json")
               for spec in sorted(organization.processes, key=lambda spec: spec.name)}
    return {name: engines[name] for name in names}
