"""
simulation.json may list each organization by its own file, {"name": ..., "file": ...}, which holds its catalogues,
catalogue changes, catalogue access, and processes, with paths relative to that file's folder. The organization's
setup gets what its own file gives and nothing else. The inline form still loads, and reads the same.
"""
import json
import shutil
from pathlib import Path

import pytest

from prosimos.multiprocess.organization.settings_file import read_organization
from prosimos.multiprocess.organization.setup import set_up
from prosimos.multiprocess.runner import config as config_module
from prosimos.multiprocess.runner import run
from prosimos.multiprocess.runner.config import SimulationConfig

ASSETS = Path("testing_scripts/assets")


def _file_name(organization):
    return organization.lower().replace(" ", "_") + ".json"


def _split(example, folder, changes=None):
    """The example's assets copied into folder, with each organization moved from simulation.json into a file of
    its own next to it; changes: organization name -> keys to set in its file. Returns the new simulation.json."""
    shutil.copytree(ASSETS / example, folder, dirs_exist_ok=True)
    path = folder / "simulation.json"
    data = json.loads(path.read_text())
    entries = []
    for organization in data["organizations"]:
        name = organization.pop("name")
        organization.update((changes or {}).get(name, {}))
        (folder / _file_name(name)).write_text(json.dumps(organization))
        entries.append({"name": name, "file": _file_name(name)})
    data["organizations"] = entries
    path.write_text(json.dumps(data))
    return path


def _config(tmp_path, organizations):
    """A simulation.json in tmp_path listing organizations, with the start time every configuration needs."""
    path = tmp_path / "simulation.json"
    path.write_text(json.dumps({"organizations": organizations, "start_time": "2024-01-01T09:00:00+00:00"}))
    return path


@pytest.mark.parametrize("example", ["order_management", "order_routing", "stock_reservation"])
def test_organizations_read_from_their_files_are_those_written_inline(tmp_path, example):
    # both from the same folder, so that their paths are the same
    shutil.copytree(ASSETS / example, tmp_path, dirs_exist_ok=True)
    inline = SimulationConfig.from_json(tmp_path / "simulation.json")
    assert SimulationConfig.from_json(_split(example, tmp_path)) == inline


def test_a_run_with_organizations_in_files_writes_what_the_inline_form_writes(tmp_path):
    inline, from_files = tmp_path / "inline", tmp_path / "files"
    for folder, path in ((inline, ASSETS / "order_routing" / "simulation.json"),
                         (from_files, _split("order_routing", tmp_path / "split"))):
        folder.mkdir()
        run.run_multiprocess_simulation(SimulationConfig.from_json(path), str(folder / "log.csv"),
                                        ocel_out_path=str(folder / "ocel.json"))
    for name in ("log.csv", "ocel.json"):
        assert (from_files / name).read_bytes() == (inline / name).read_bytes()


def test_an_organizations_file_gives_its_catalogues_their_changes_and_their_access(tmp_path):
    access = {"customer": ["Sales"], "product": ["Sales"]}
    path = _split("order_management", tmp_path, {"Shop": {"catalogue_access": access}})
    [shop] = SimulationConfig.from_json(path).organizations
    inline = json.loads((ASSETS / "order_management" / "simulation.json").read_text())["organizations"][0]

    assert shop.name == "Shop"
    assert sorted(shop.catalogues) == ["customer", "product"]
    assert len(shop.catalogue_changes) == len(inline["catalogue_changes"])
    assert shop.catalogue_access == access
    assert [spec.name for spec in shop.processes] == ["Sales", "Warehouse", "Packaging"]


def test_each_organizations_setup_gets_only_what_its_own_file_gives(monkeypatch, tmp_path):
    # a catalogue in each organization's file, which the other's setup must not get
    path = _split("order_routing", tmp_path, {"Shop": {"catalogues": {"customer": [{"id": "c1"}]}},
                                              "Tallinn partner": {"catalogues": {"shelf": [{"id": "s1"}]}}})
    reads, setups = [], []

    def recording_read(name, file):
        reads.append((name, file))
        return read_organization(name, file)

    def recording_set_up(organization, *args, **kwargs):
        setups.append(organization)
        return set_up(organization, *args, **kwargs)

    monkeypatch.setattr(config_module, "read_organization", recording_read)
    monkeypatch.setattr(run, "set_up", recording_set_up)
    run.run_multiprocess_simulation(SimulationConfig.from_json(path))

    assert reads == [("Shop", tmp_path / "shop.json"), ("Tallinn partner", tmp_path / "tallinn_partner.json")]
    assert setups == [read_organization("Shop", tmp_path / "shop.json"),
                      read_organization("Tallinn partner", tmp_path / "tallinn_partner.json")]
    assert [sorted(organization.catalogues) for organization in setups] == [["customer"], ["shelf"]]


def test_paths_are_relative_to_the_file_they_are_in(monkeypatch, tmp_path):
    # simulation.json names the organization's file from its own folder; the organization's file names the models
    # from its folder
    models = tmp_path / "models"
    shutil.copytree(ASSETS / "order_routing", models)
    inline = json.loads((models / "simulation.json").read_text())
    shop = next(organization for organization in inline["organizations"] if organization["name"] == "Shop")
    for process in shop["processes"]:
        process["bpmn_path"], process["json_path"] = f"../models/{process['bpmn_path']}", \
            f"../models/{process['json_path']}"
    (tmp_path / "organizations").mkdir()
    (tmp_path / "organizations" / "shop.json").write_text(json.dumps({"processes": shop["processes"]}))
    path = _config(tmp_path, [{"name": "Shop", "file": "organizations/shop.json"}])
    # the working folder plays no part
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    [read] = SimulationConfig.from_json(path).organizations

    assert [(Path(spec.bpmn_path).resolve(), Path(spec.json_path).resolve()) for spec in read.processes] == [
        ((models / process["bpmn_path"][len("../models/"):]).resolve(),
         (models / process["json_path"][len("../models/"):]).resolve()) for process in shop["processes"]]
    assert sorted(set_up(read, SimulationConfig.from_json(path).start_datetime, 1).engines) == [
        "Billing", "Sales", "TartuWarehouse"]


def test_organizations_in_files_and_inline_load_side_by_side(tmp_path):
    shutil.copytree(ASSETS / "order_routing", tmp_path, dirs_exist_ok=True)
    inline = SimulationConfig.from_json(tmp_path / "simulation.json")
    path = _split("order_routing", tmp_path)
    data = json.loads(path.read_text())
    partner = json.loads((tmp_path / "tallinn_partner.json").read_text())
    data["organizations"][1] = {"name": "Tallinn partner", **partner}
    path.write_text(json.dumps(data))

    assert SimulationConfig.from_json(path) == inline


@pytest.mark.parametrize("entry, message", [
    ({"name": "Shop", "file": "shop.json", "processes": []},
     "organizations[0]: unknown key 'processes'; allowed: file, name"),
    ({"file": "shop.json"}, "organizations[0] is missing ['name']"),
    ({"name": "Shop", "file": ""}, "organizations[0]: 'file' must be the path of the organization's file, got ''"),
    ({"name": "Shop", "file": "missing.json"}, "organizations[0]: no organization file "),
])
def test_an_organization_entry_naming_a_file_is_checked(tmp_path, entry, message):
    (tmp_path / "shop.json").write_text(json.dumps({"processes": []}))
    path = _config(tmp_path, [entry])
    with pytest.raises(ValueError) as error:
        SimulationConfig.from_json(path)
    assert str(error.value).startswith(f"{path}: {message}")


@pytest.mark.parametrize("settings, message", [
    ({"name": "Shop", "processes": []}, "top level: unknown key 'name'; allowed: catalogue_access, catalogue_changes, "
                                        "catalogues, processes"),
    ({"catalogues": {}}, "missing ['processes']"),
    ([], "an organization's file must hold an object with its processes, got []"),
    ({"processes": [{"name": "Sales", "bpmn_path": "s.bpmn", "json_path": "s.json", "arival": 5}]},
     "processes[0]: unknown key 'arival'"),
    ({"processes": [], "catalogue_access": []},
     "'catalogue_access' must be an object, catalogue name -> process names, got []"),
])
def test_a_problem_in_an_organizations_file_names_that_file_and_where_in_it(tmp_path, settings, message):
    (tmp_path / "shop.json").write_text(json.dumps(settings))
    path = _config(tmp_path, [{"name": "Shop", "file": "shop.json"}])
    with pytest.raises(ValueError) as error:
        SimulationConfig.from_json(path)
    assert str(error.value).startswith(f"{tmp_path / 'shop.json'}: {message}")
