"""Reads and checks the simulation configuration (docs/orchestrator.md, "Configuration")."""
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from prosimos.multiprocess.messaging.parser.common import unknown_keys
from prosimos.multiprocess.orchestrator.consumer_groups import check_no_orchestrator, checked_consumer_groups
from prosimos.multiprocess.orchestrator.load_balancing import checked_load_balancing
from prosimos.multiprocess.organization.catalogue.checks import checked_catalogue
from prosimos.multiprocess.organization.catalogue.model import CatalogueObject, CataloguePool
from prosimos.multiprocess.organization.settings import Organization, ProcessSpec
from prosimos.multiprocess.organization.settings_file import (ORGANIZATION_FILE_KEYS, organization_from,
                                                              read_organization, utc_if_naive)
from prosimos.simulation_properties_parser import parse_datetime


CONFIG_KEYS = {"organizations", "start_time", "seed", "consumer_groups", "load_balancing"}
# an organization listed by its own file, which holds its settings
ORGANIZATION_FILE_ENTRY_KEYS = {"name", "file"}
# an organization written inline, its settings in its entry
ORGANIZATION_KEYS = {"name", *ORGANIZATION_FILE_KEYS}


@dataclass(frozen=True)
class SimulationConfig:
    """Everything one multi-process run needs, checked when it is built (docs/orchestrator.md, "Configuration").
    extra_processes names ready-made engines, e.g. scripted test engines, so that consumer groups can name them."""

    organizations: List[Organization]
    start_datetime: datetime
    seed: Optional[int] = None
    consumer_groups: Optional[Dict[str, List[str]]] = None
    extra_processes: Tuple[str, ...] = ()
    # group -> its policy, {"weighted": {member: weight}} or {"preferred": [members]}; random without one
    load_balancing: Optional[Dict[str, Dict[str, Union[Dict[str, float], List[str]]]]] = None

    @property
    def processes(self) -> List[ProcessSpec]:
        """Every organization's processes, in the order of the organizations."""
        return [spec for organization in self.organizations for spec in organization.processes]

    @property
    def catalogue(self) -> Dict[str, Union[List[CatalogueObject], CataloguePool]]:
        """Every organization's catalogues, name -> objects, for the OCEL output; a process uses its organization's."""
        return {name: entry for organization in self.organizations for name, entry in organization.catalogues.items()}

    def __post_init__(self):
        object.__setattr__(self, "extra_processes", tuple(self.extra_processes))
        organizations = [organization.name for organization in self.organizations]
        repeated = sorted({name for name in organizations if organizations.count(name) > 1})
        if repeated:
            raise ValueError(f"Organization names must be unique, repeated: {repeated}")
        names = [spec.name for spec in self.processes] + list(self.extra_processes)
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"Process names must be unique, repeated: {duplicates}")
        check_no_orchestrator(names)

        object.__setattr__(self, "consumer_groups", checked_consumer_groups(names, self.consumer_groups))
        object.__setattr__(self, "load_balancing", checked_load_balancing(self.consumer_groups, self.load_balancing))
        checked_catalogue(self.organizations)

    @classmethod
    def from_json(cls, path) -> "SimulationConfig":
        """Loads a configuration file (docs/orchestrator.md, "Configuration"), with each organization read from its
        own file or written inline. A file's paths are relative to its folder, and a start time without a time zone
        is taken as UTC."""
        path = Path(path)
        with open(path) as f:
            data = json.load(f)

        _check_keys(path, "top level", data, CONFIG_KEYS)
        missing = [key for key in ("organizations", "start_time") if key not in data]
        if missing:
            raise ValueError(f"{path}: missing {missing}")

        organizations = []
        for organization_number, organization in enumerate(data["organizations"]):
            in_organization = f"organizations[{organization_number}]"
            if isinstance(organization, dict) and "file" in organization:
                organizations.append(_organization_in_file(path, in_organization, organization))
                continue
            _check_keys(path, in_organization, organization, ORGANIZATION_KEYS)
            missing = [key for key in ("name", "processes") if key not in organization]
            if missing:
                raise ValueError(f"{path}: {in_organization} is missing {missing}")
            organizations.append(organization_from(path, in_organization, organization["name"], organization))

        start = utc_if_naive(parse_datetime(data["start_time"], True))

        return cls(organizations, start, data.get("seed"), data.get("consumer_groups"),
                   load_balancing=data.get("load_balancing"))


def _organization_in_file(path, where, entry):
    """The organization the entry at where in the configuration file at path lists by its own file."""
    _check_keys(path, where, entry, ORGANIZATION_FILE_ENTRY_KEYS)
    if "name" not in entry:
        raise ValueError(f"{path}: {where} is missing ['name']")
    file = entry["file"]
    if not isinstance(file, str) or not file:
        raise ValueError(f"{path}: {where}: 'file' must be the path of the organization's file, got {file!r}")
    file = path.parent / file
    if not file.is_file():
        raise ValueError(f"{path}: {where}: no organization file {file}")
    return read_organization(entry["name"], file)


def _check_keys(path, where, mapping, allowed):
    problem = unknown_keys(where, mapping, allowed)
    if problem:
        raise ValueError(f"{path}: {problem}")
