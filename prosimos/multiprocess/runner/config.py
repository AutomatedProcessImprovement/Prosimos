"""Reads and checks the simulation configuration (docs/orchestrator.md, "Configuration")."""
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from prosimos.multiprocess.messaging.parser.common import unknown_keys
from prosimos.multiprocess.organization.settings import Organization
from prosimos.multiprocess.organization.settings_file import OrganizationFile, utc_if_naive
from prosimos.simulation_properties_parser import parse_datetime


CONFIG_KEYS = {"organizations", "start_time", "seed", "consumer_groups", "load_balancing"}
# an organization listed by its own file, which holds its settings
ORGANIZATION_FILE_ENTRY_KEYS = {"name", "file"}


@dataclass(frozen=True)
class SimulationConfig:
    """Everything one multi-process run needs (docs/orchestrator.md, "Configuration"). Of each organization, it
    holds only its name and its file, which its setup reads (OrganizationFile);
    settings built in code (Organization) are handed to the setup as they are. Process names, the consumer groups,
    and load_balancing are checked against the engines the setups build, when the run starts. extra_processes names
    ready-made engines, e.g. scripted test engines, so that consumer groups can name them."""

    organizations: List[Union[OrganizationFile, Organization]]
    start_datetime: datetime
    seed: Optional[int] = None
    consumer_groups: Optional[Dict[str, List[str]]] = None
    extra_processes: Tuple[str, ...] = ()
    # group -> its policy, {"weighted": {member: weight}} or {"preferred": [members]}; random without one
    load_balancing: Optional[Dict[str, Dict[str, Union[Dict[str, float], List[str]]]]] = None

    def __post_init__(self):
        object.__setattr__(self, "extra_processes", tuple(self.extra_processes))
        organizations = [organization.name for organization in self.organizations]
        repeated = sorted({name for name in organizations if organizations.count(name) > 1})
        if repeated:
            raise ValueError(f"Organization names must be unique, repeated: {repeated}")

    @classmethod
    def from_json(cls, path) -> "SimulationConfig":
        """Loads a configuration file (docs/orchestrator.md, "Configuration"), which lists each organization by its
        name and its own file. A file's paths are relative to its folder, and a start time without a time zone is
        taken as UTC."""
        path = Path(path)
        with open(path) as f:
            data = json.load(f)

        _check_keys(path, "top level", data, CONFIG_KEYS)
        missing = [key for key in ("organizations", "start_time") if key not in data]
        if missing:
            raise ValueError(f"{path}: missing {missing}")

        organizations = [_organization_in_file(path, f"organizations[{number}]", entry)
                         for number, entry in enumerate(data["organizations"])]

        start = utc_if_naive(parse_datetime(data["start_time"], True))

        return cls(organizations, start, data.get("seed"), data.get("consumer_groups"),
                   load_balancing=data.get("load_balancing"))


def _organization_in_file(path, where, entry):
    """The organization the entry at where in the configuration file at path lists by its own file. An entry
    without a file, e.g. one holding the organization's settings, is rejected: they belong in that file."""
    if not isinstance(entry, dict) or "file" not in entry:
        got = f"keys {sorted(entry)}" if isinstance(entry, dict) else repr(entry)
        raise ValueError(f"{path}: {where}: an organization is listed by its name and its own file, "
                         f'{{"name": ..., "file": ...}}, which holds its settings; got {got}')
    _check_keys(path, where, entry, ORGANIZATION_FILE_ENTRY_KEYS)
    if "name" not in entry:
        raise ValueError(f"{path}: {where} is missing ['name']")
    file = entry["file"]
    if not isinstance(file, str) or not file:
        raise ValueError(f"{path}: {where}: 'file' must be the path of the organization's file, got {file!r}")
    file = path.parent / file
    if not file.is_file():
        raise ValueError(f"{path}: {where}: no organization file {file}")
    return OrganizationFile(entry["name"], file)


def _check_keys(path, where, mapping, allowed):
    problem = unknown_keys(where, mapping, allowed)
    if problem:
        raise ValueError(f"{path}: {problem}")
