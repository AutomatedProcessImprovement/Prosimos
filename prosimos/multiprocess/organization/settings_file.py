"""
Reads one organization's settings, its processes, catalogues, catalogue changes, and catalogue access, from its own
file or from its entry in a configuration that lists it inline (docs/orchestrator.md, "Configuration"). Paths are
relative to the folder of the file they are in. Whoever runs the organization knows only where its settings are
(OrganizationFile, InlineOrganization); its setup reads them.
"""
import json
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, Optional, Union

import pytz

from prosimos.multiprocess.messaging.model import AGGREGATE_FUNCTIONS
from prosimos.multiprocess.messaging.parser.common import PERIODS, is_number, is_whole_number, unknown_keys
from prosimos.multiprocess.organization.catalogue.model import (Between, CatalogueChange, CatalogueObject,
                                                                CataloguePool, Computed, QuantityFrom, Reference)
from prosimos.multiprocess.organization.settings import Organization, ProcessSpec
from prosimos.simulation_properties_parser import parse_datetime


# an organization's file holds these; its name is the configuration's, which lists the file
ORGANIZATION_FILE_KEYS = {"catalogues", "catalogue_access", "catalogue_changes", "processes"}
PROCESS_KEYS = {"name", "bpmn_path", "json_path", "arrivals", "references"}
# a reference's picks join the case's objects of the catalogue's type, which link them themselves
REFERENCE_KEYS = {"catalogue", "pick", "quantity", "with", "as"}
CHANGE_KEYS = {"catalogue", "attribute", "every", "at", "multiply", "add", "set", "round", "objects"}
OPERATIONS = ("multiply", "add", "set")


@dataclass(frozen=True)
class OrganizationFile:
    """Where an organization's settings are: its own file."""

    name: str
    path: Path


@dataclass(frozen=True)
class InlineOrganization:
    """Where an organization's settings are: data, its entry at where in the configuration file at path, as read."""

    name: str
    path: Path
    where: str
    data: Dict[str, Any]


def read_settings(source: Union[OrganizationFile, InlineOrganization, Organization]) -> Organization:
    """The organization's settings, from where source says they are; settings built in code are taken as they are."""
    if isinstance(source, OrganizationFile):
        return read_organization(source.name, source.path)
    if isinstance(source, InlineOrganization):
        _check_keys(source.path, source.where, source.data, {"name", *ORGANIZATION_FILE_KEYS})
        if "processes" not in source.data:
            raise ValueError(f"{source.path}: {source.where} is missing ['processes']")
        return organization_from(source.path, source.where, source.name, source.data)
    return source


def place_of(source) -> Dict[str, Optional[Union[str, Path]]]:
    """Where source's settings are, as checked_catalogue names it: the file, and the place in it."""
    if isinstance(source, OrganizationFile):
        return {"where": None, "path": source.path}
    if isinstance(source, InlineOrganization):
        # an inline organization's problems are named as they always were, by their place in the configuration
        return {"where": source.where, "path": None}
    return {"where": None, "path": None}


def read_organization(name, path) -> Organization:
    """The organization called name, from its own file at path."""
    path = Path(path)
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: an organization's file must hold an object with its processes, got {data!r}")
    _check_keys(path, "top level", data, ORGANIZATION_FILE_KEYS)
    if "processes" not in data:
        raise ValueError(f"{path}: missing ['processes']")
    return organization_from(path, None, name, data)


def organization_from(path, where, name, data) -> Organization:
    """The organization called name from data, its settings as read from the file at path; where is the place of
    data in that file, None for the whole file."""
    folder = path.parent

    def at(key):
        return key if where is None else f"{where}.{key}"

    processes = []
    for number, entry in enumerate(data["processes"]):
        in_process = at(f"processes[{number}]")
        _check_keys(path, in_process, entry, PROCESS_KEYS)
        missing = [key for key in ("name", "bpmn_path", "json_path") if key not in entry]
        if missing:
            raise ValueError(f"{path}: process {entry.get('name', '?')} is missing {missing}")
        references = [_reference(path, f"{in_process}.references[{index}]", reference)
                      for index, reference in enumerate(entry.get("references", []))]
        processes.append(ProcessSpec(entry["name"], str(folder / entry["bpmn_path"]), str(folder / entry["json_path"]),
                                     entry.get("arrivals"), references=tuple(references)))
    catalogues = {catalogue: _catalogue(path, at(f"catalogues.{catalogue}"), entries)
                  for catalogue, entries in data.get("catalogues", {}).items()}
    changes = tuple(_catalogue_change(path, at(f"catalogue_changes[{index}]"), change)
                    for index, change in enumerate(data.get("catalogue_changes", [])))
    access = data.get("catalogue_access", {})
    if not isinstance(access, dict):
        place = path if where is None else f"{path}: {where}"
        raise ValueError(f"{place}: 'catalogue_access' must be an object, catalogue name -> process names, got "
                         f"{access!r}")
    return Organization(name, processes, catalogues, changes, access)


def utc_if_naive(moment):
    """A time without a time zone, taken as UTC."""
    return pytz.utc.localize(moment) if moment.tzinfo is None else moment


def _catalogue(path, where, entries):
    if isinstance(entries, dict):  # a pool
        _check_keys(path, where, entries, {"size", "attributes"})
        return CataloguePool(entries.get("size"), tuple(entries.get("attributes", [])))
    return [_catalogue_object(path, f"{where}[{number}]", entry) for number, entry in enumerate(entries)]


def _catalogue_object(path, where, entry):
    _check_keys(path, where, entry, {"id", "attributes"})
    if not isinstance(entry.get("id"), str) or not entry["id"]:
        raise ValueError(f"{path}: {where}: 'id' must be a non-empty string")
    return CatalogueObject(entry["id"], tuple(entry.get("attributes", {}).items()))


def _catalogue_change(path, where, entry):
    """A catalogue change as JSON gives it, checked for everything but what it names (see checked_catalogue)."""
    _check_keys(path, where, entry, CHANGE_KEYS)
    missing = [key for key in ("catalogue", "attribute") if key not in entry]
    if missing:
        raise ValueError(f"{path}: {where} is missing {missing}")
    for key in ("catalogue", "attribute"):
        if not isinstance(entry[key], str) or not entry[key]:
            raise ValueError(f"{path}: {where}: '{key}' must be a non-empty string, got {entry[key]!r}")
    when = [key for key in ("every", "at") if key in entry]
    if len(when) != 1:
        raise ValueError(f"{path}: {where} needs exactly one of every (repeated) and at (once), got "
                         f"{' and '.join(when) or 'neither'}")
    operations = [key for key in OPERATIONS if key in entry]
    if len(operations) != 1:
        raise ValueError(f"{path}: {where} needs exactly one of multiply, add and set, got "
                         f"{', '.join(operations) or 'none'}")
    [operation] = operations
    value = entry[operation]
    if isinstance(value, dict):
        _check_keys(path, f"{where}.{operation}", value, {"between"})
        bounds = value.get("between")
        if not (isinstance(bounds, list) and len(bounds) == 2 and all(is_number(bound) for bound in bounds)):
            raise ValueError(f"{path}: {where}: {operation} between must be two numbers, [low, high], got {bounds!r}")
        if bounds[0] > bounds[1]:
            raise ValueError(f"{path}: {where}: {operation} between has its low, {bounds[0]}, above its high, "
                             f"{bounds[1]}")
        value = Between(*bounds)
    elif operation != "set" and not is_number(value):
        raise ValueError(f"{path}: {where}: {operation} must be a number, got {value!r}")
    rounding = entry.get("round")
    if "round" in entry and not is_whole_number(rounding, minimum=0):
        raise ValueError(f"{path}: {where}: round must be a whole number of at least 0 (decimal places), got "
                         f"{rounding!r}")
    if "round" in entry and not (is_number(value) or isinstance(value, Between)):
        raise ValueError(f"{path}: {where}: round needs a number to round, and set gives {value!r}")
    objects = entry.get("objects")
    if "objects" in entry and not (isinstance(objects, list) and objects
                                   and all(isinstance(object_id, str) and object_id for object_id in objects)):
        raise ValueError(f"{path}: {where}: objects must be a non-empty list of object ids, got {objects!r}")
    every, at = None, None
    if "every" in entry:
        every = _period(path, f"{where}.every", entry["every"])
    else:
        try:
            at = utc_if_naive(parse_datetime(entry["at"], True))
        except (ValueError, TypeError, OverflowError):
            raise ValueError(f"{path}: {where}: at must be a date and time, e.g. \"2024-12-01T00:00:00+00:00\", got "
                             f"{entry['at']!r}") from None
    return CatalogueChange(entry["catalogue"], entry["attribute"], operation, value, every, at,
                           None if rounding is None else int(rounding), None if objects is None else tuple(objects))


def _period(path, where, period):
    if isinstance(period, dict):
        _check_keys(path, where, period, set(PERIODS))
    if not (isinstance(period, dict) and len(period) == 1 and is_number(next(iter(period.values())))
            and next(iter(period.values())) > 0):
        raise ValueError(f'{path}: {where} must be {{"weeks" | "days" | "hours": n}}, n a number above 0, got '
                         f"{period!r}")
    [(unit, amount)] = period.items()
    return timedelta(**{unit: amount})


def _reference(path, where, entry):
    _check_keys(path, where, entry, REFERENCE_KEYS)
    missing = [key for key in ("catalogue", "pick") if key not in entry]
    if missing:
        raise ValueError(f"{path}: {where} is missing {missing}")
    as_name = entry.get("as")
    if "as" in entry and (not isinstance(as_name, str) or not as_name):
        raise ValueError(f"{path}: {where}: 'as' must be a non-empty string, got {as_name!r}")
    pick = entry["pick"]
    if isinstance(pick, dict):
        _check_keys(path, f"{where}.pick", pick, {"weights"})
    # anything else but "uniform" is rejected when the configuration is checked
    if isinstance(pick, dict) and list(pick) == ["weights"] and isinstance(pick["weights"], dict):
        pick = tuple(pick["weights"].items())
    quantity = entry.get("quantity")
    if isinstance(quantity, dict):
        _check_keys(path, f"{where}.quantity", quantity, {"case_attribute"})
        if isinstance(quantity.get("case_attribute"), str):
            quantity = QuantityFrom(quantity["case_attribute"])
    with_attributes = entry.get("with", ())
    if isinstance(with_attributes, dict):  # anything else is rejected when the configuration is checked
        with_attributes = tuple((name, _computed(source)) for name, source in with_attributes.items())
    return Reference(entry["catalogue"], pick, with_attributes, quantity, as_name)


def _computed(source):
    """A 'with' source as JSON gives it: {function: attribute} as Computed, anything else as it is."""
    if not isinstance(source, dict):
        return source
    functions = [key for key in source if key != "initial"]
    if len(functions) != 1 or functions[0] not in AGGREGATE_FUNCTIONS or "initial" in source and not is_number(
            source["initial"]):
        return source
    return Computed(functions[0], source[functions[0]], source.get("initial"))


def _check_keys(path, where, mapping, allowed):
    problem = unknown_keys(where, mapping, allowed)
    if problem:
        raise ValueError(f"{path}: {problem}")
