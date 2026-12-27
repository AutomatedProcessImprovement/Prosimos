"""
simulation.json lists each organization by its own file, {"name": ..., "file": ...}, which holds its catalogues,
catalogue changes, catalogue access, and processes, with paths relative to that file's folder. The organization's
setup reads that file and nothing else. The runner holds only each organization's name and file, and gets back only
engines. An organization's settings written in simulation.json itself are a load error.
"""
import dataclasses
import json
import shutil
from pathlib import Path

import pytest

from prosimos.multiprocess.organization import settings_file
from prosimos.multiprocess.organization.prosimos_engine import ProsimosEngine
from prosimos.multiprocess.organization.settings_file import OrganizationFile, read_organization
from prosimos.multiprocess.organization.setup import set_up
from prosimos.multiprocess.runner import run
from prosimos.multiprocess.runner.config import SimulationConfig
from prosimos.multiprocess.runner.output import MergedLog
from testing_scripts.multiprocess.orchestrator_settings import set_up_organizations, settings_of

ASSETS = Path("testing_scripts/assets")


def _copy(example, folder, changes=None):
    """The example's assets, each organization in its own file, copied into folder; changes: organization name ->
    keys to set in its file. Returns the copy's simulation.json."""
    shutil.copytree(ASSETS / example, folder, dirs_exist_ok=True)
    path = folder / "simulation.json"
    for entry in json.loads(path.read_text())["organizations"]:
        file = folder / entry["file"]
        file.write_text(json.dumps({**json.loads(file.read_text()), **(changes or {}).get(entry["name"], {})}))
    return path


def _config(tmp_path, organizations):
    """A simulation.json in tmp_path listing organizations, with the start time every configuration needs."""
    path = tmp_path / "simulation.json"
    path.write_text(json.dumps({"organizations": organizations, "start_time": "2024-01-01T09:00:00+00:00"}))
    return path


def test_an_organizations_file_gives_its_catalogues_their_changes_and_their_access(tmp_path):
    access = {"customer": ["Sales"], "product": ["Sales"]}
    path = _copy("order_management", tmp_path, {"Shop": {"catalogue_access": access}})
    [shop] = settings_of(SimulationConfig.from_json(path))
    written = json.loads((ASSETS / "order_management" / "shop.json").read_text())

    assert shop.name == "Shop"
    assert sorted(shop.catalogues) == ["customer", "product"]
    assert len(shop.catalogue_changes) == len(written["catalogue_changes"])
    assert shop.catalogue_access == access
    assert [spec.name for spec in shop.processes] == ["Sales", "Warehouse", "Packaging"]


def test_the_runner_holds_only_each_organizations_name_and_file(tmp_path):
    config = SimulationConfig.from_json(_copy("order_management", tmp_path))

    assert config.organizations == [OrganizationFile("Shop", tmp_path / "shop.json")]
    assert [field.name for field in dataclasses.fields(OrganizationFile)] == ["name", "path"]


def test_each_organizations_setup_gets_only_its_file_and_the_runner_gets_back_only_engines(monkeypatch, tmp_path):
    # a catalogue in each organization's file, which the other's setup must not get
    path = _copy("order_routing", tmp_path, {"Shop": {"catalogues": {"customer": [{"id": "c1"}]}},
                                              "Tallinn partner": {"catalogues": {"shelf": [{"id": "s1"}]}}})
    reads, setups = [], []

    def recording_read(name, file):
        reads.append((name, file))
        return read_organization(name, file)

    def recording_set_up(organization, *args, **kwargs):
        engines = set_up(organization, *args, **kwargs)
        setups.append((organization, engines))
        return engines

    monkeypatch.setattr(settings_file, "read_organization", recording_read)
    monkeypatch.setattr(run, "set_up", recording_set_up)
    run.run_multiprocess_simulation(SimulationConfig.from_json(path))

    # read once each, in the setup, from its own file only
    assert reads == [("Shop", tmp_path / "shop.json"), ("Tallinn partner", tmp_path / "tallinn_partner.json")]
    assert [organization for organization, _ in setups] == [OrganizationFile("Shop", tmp_path / "shop.json"),
                                                            OrganizationFile("Tallinn partner",
                                                                             tmp_path / "tallinn_partner.json")]
    assert [list(engines) for _, engines in setups] == [["Sales", "Billing", "TartuWarehouse"], ["TallinnWarehouse"]]
    assert [{name: sorted(engine._catalogues) for name, engine in engines.items()} for _, engines in setups] == [
        {"Sales": ["customer"], "Billing": ["customer"], "TartuWarehouse": ["customer"]},
        {"TallinnWarehouse": ["shelf"]}]


def test_the_runner_receives_no_log_rows_before_the_engines_finish(monkeypatch, tmp_path):
    path = _copy("order_routing", tmp_path)
    engines, finished, added = [], [], []
    original_set_up, original_finish = set_up, ProsimosEngine.finish

    def recording_set_up(*args, **kwargs):
        built = original_set_up(*args, **kwargs)
        engines.extend(built.values())
        return built

    def recording_finish(engine):
        finished.append(engine)
        return original_finish(engine)

    class RecordingLog(MergedLog):
        def add(self, process_name, columns, rows):
            added.append((process_name, len(finished), len(rows)))
            super().add(process_name, columns, rows)

    monkeypatch.setattr(run, "set_up", recording_set_up)
    monkeypatch.setattr(ProsimosEngine, "finish", recording_finish)
    monkeypatch.setattr(run, "MergedLog", RecordingLog)
    run.run_multiprocess_simulation(SimulationConfig.from_json(path), str(tmp_path / "log.csv"))

    # no engine writes its rows anywhere outside it during the run
    assert len(engines) == 4 and all(engine._log.writer is None for engine in engines)
    # each process's rows reach the runner once, after all four engines finished, and they are the whole log
    assert [(name, after) for name, after, _ in added] == [("Sales", 4), ("Billing", 4), ("TartuWarehouse", 4),
                                                           ("TallinnWarehouse", 4)]
    with open(tmp_path / "log.csv", encoding="utf-8") as log:
        assert sum(rows for _, _, rows in added) == len(log.readlines()) - 1 > 0


def test_consumer_groups_are_checked_against_the_engines_the_setups_return(tmp_path):
    # the runner can't know the processes before the setups have built them, so the configuration loads
    path = _copy("order_routing", tmp_path)
    data = json.loads(path.read_text())
    data["consumer_groups"]["Warehouses"].append("NarvaWarehouse")
    path.write_text(json.dumps(data))
    config = SimulationConfig.from_json(path)

    with pytest.raises(ValueError, match=r"^Invalid consumer_groups: groups name unknown processes "
                                         r"\['NarvaWarehouse'\]$"):
        run.run_multiprocess_simulation(config)


def test_paths_are_relative_to_the_file_they_are_in(monkeypatch, tmp_path):
    # simulation.json names the organization's file from its own folder; the organization's file names the models
    # from its folder
    models = tmp_path / "models"
    shutil.copytree(ASSETS / "order_routing", models)
    shop = json.loads((models / "shop.json").read_text())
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

    config = SimulationConfig.from_json(path)
    [read] = settings_of(config)

    assert [(Path(spec.bpmn_path).resolve(), Path(spec.json_path).resolve()) for spec in read.processes] == [
        ((models / process["bpmn_path"][len("../models/"):]).resolve(),
         (models / process["json_path"][len("../models/"):]).resolve()) for process in shop["processes"]]
    assert list(set_up(config.organizations[0], config.start_datetime, 1)) == ["Sales", "Billing", "TartuWarehouse"]


def test_an_organization_written_in_simulation_json_is_a_load_error_naming_the_file_form(tmp_path):
    # its settings in its entry, as configurations used to hold them
    shop = json.loads((ASSETS / "order_routing" / "shop.json").read_text())
    path = _config(tmp_path, [{"name": "Shop", **shop}])

    with pytest.raises(ValueError) as error:
        SimulationConfig.from_json(path)
    assert str(error.value) == (f"{path}: organizations[0]: an organization is listed by its name and its own file, "
                                '{"name": ..., "file": ...}, which holds its settings; got keys [\'name\', '
                                "'processes']")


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
        set_up_organizations(SimulationConfig.from_json(path))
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
        set_up_organizations(SimulationConfig.from_json(path))
    assert str(error.value).startswith(f"{tmp_path / 'shop.json'}: {message}")
