"""
Models moved from single-process Prosimos to the orchestrator in tests: Prosimos's JSON settings may carry keys
Prosimos ignores, while the orchestrator rejects keys it doesn't know. Configurations built in Python, whose
processes all go in one organization. And, for tests, what each organization's side reads from a configuration's
organizations, which the runner itself never reads.
"""
import json
import tempfile
from pathlib import Path

from prosimos.multiprocess.organization.prosimos_engine import PROCESS_SETTINGS_KEYS
from prosimos.multiprocess.organization.settings import Organization
from prosimos.multiprocess.organization.settings_file import read_settings
from prosimos.multiprocess.organization.setup import set_up

_FOLDER = Path(tempfile.mkdtemp(prefix="orchestrator_settings_"))


def orchestrator_settings(json_path, name=None):
    """The path of a copy of a single-process model's JSON settings without the keys Prosimos ignores."""
    with open(json_path) as file:
        settings = json.load(file)
    path = _FOLDER / (name or Path(json_path).name)
    path.write_text(json.dumps({key: value for key, value in settings.items() if key in PROCESS_SETTINGS_KEYS}))
    return str(path)


def one_organization(processes, catalogues=None):
    """The organizations of a configuration built in Python: one, holding all its processes and the catalogues."""
    return [Organization("Organization", list(processes), dict(catalogues or {}))]


def settings_of(config):
    """Each organization's settings, as its setup reads them."""
    return [read_settings(organization) for organization in config.organizations]


def processes_of(config):
    """Every organization's processes, in the order of the organizations."""
    return [spec for organization in settings_of(config) for spec in organization.processes]


def catalogues_of(config):
    """Every organization's catalogues, name -> objects."""
    return {name: entry for organization in settings_of(config) for name, entry in organization.catalogues.items()}


def set_up_organizations(config):
    """Sets up every organization of config, as a run does before it starts: each reads and checks its settings."""
    return [set_up(organization, config.start_datetime, config.seed) for organization in config.organizations]


def short(object_id):
    """A catalogue object's short id, as its organization's settings name it, from its id outside the organization;
    fails if the id doesn't carry an organization and a catalogue."""
    organization, catalogue, short_id = object_id.split("-", 2)
    return short_id



def read_configuration(path):
    """The configuration at path as tests change it: its top-level keys but organizations, and each organization's
    settings, read from its file, by organization name, in the configuration's order, with the model paths
    absolute, so the configuration can be written anywhere (see write_configuration)."""
    path = Path(path).resolve()
    top = json.loads(path.read_text())
    organizations = {}
    for entry in top.pop("organizations"):
        file = path.parent / entry["file"]
        settings = json.loads(file.read_text())
        for process in settings.get("processes", []):
            for key in ("bpmn_path", "json_path"):
                process[key] = str(file.parent / process[key])
        organizations[entry["name"]] = settings
    return top, organizations


def organization_file_name(name):
    """The file write_configuration writes an organization's settings to: its name in lower case, words joined by
    underscores, e.g. tallinn_partner.json."""
    return name.lower().replace(" ", "_") + ".json"


def write_configuration(folder, organizations, **top):
    """Writes each organization's settings, organization name -> settings, to its own file in folder (see
    organization_file_name), and simulation.json listing the organizations by name and file, in order, with the
    top-level keys top. Model paths in the settings are relative to folder, or absolute. Returns simulation.json."""
    folder = Path(folder)
    for name, settings in organizations.items():
        (folder / organization_file_name(name)).write_text(json.dumps(settings))
    path = folder / "simulation.json"
    path.write_text(json.dumps({"organizations": [{"name": name, "file": organization_file_name(name)}
                                                  for name in organizations], **top}))
    return path
