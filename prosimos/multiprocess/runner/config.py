"""Reads and checks the simulation configuration (docs/orchestrator.md, "Configuration")."""
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from prosimos.multiprocess.messaging.parser.common import unknown_keys
from prosimos.multiprocess.organization.settings import Organization
from prosimos.multiprocess.organization.settings_file import InlineOrganization, OrganizationFile, utc_if_naive
from prosimos.simulation_properties_parser import parse_datetime


CONFIG_KEYS = {"organizations", "start_time", "seed", "consumer_groups", "load_balancing"}
# an organization listed by its own file, which holds its settings
ORGANIZATION_FILE_ENTRY_KEYS = {"name", "file"}


@dataclass(frozen=True)
class SimulationConfig:
    """Everything one multi-process run needs (docs/orchestrator.md, "Configuration"). Of each organization, it
    holds only its name and where its settings are, which its setup reads (OrganizationFile, InlineOrganization);
    settings built in code (Organization) are handed to the setup as they are. Process names, the consumer groups,
    and load_balancing are checked against the engines the setups build, when the run starts. extra_processes names
    ready-made engines, e.g. scripted test engines, so that consumer groups can name them."""

    organizations: List[Union[OrganizationFile, InlineOrganization, Organization]]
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
            if not isinstance(organization, dict) or "name" not in organization:
                raise ValueError(f"{path}: {in_organization} is missing ['name']")
            # its setup reads and checks the rest
            organizations.append(InlineOrganization(organization["name"], path, in_organization, organization))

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
    return OrganizationFile(entry["name"], file)


def _check_keys(path, where, mapping, allowed):
    problem = unknown_keys(where, mapping, allowed)
    if problem:
        raise ValueError(f"{path}: {problem}")
