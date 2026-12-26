"""
Each organization sets up its own engines from its own settings (set_up): the runner hands each setup only its
organization, and a process sees its organization's catalogues and no other organization's.
"""
import csv
import dataclasses
import json

import pytest

from prosimos.exceptions import InvalidSimScenarioException
from prosimos.multiprocess.orchestrator.protocol import SimulationEngine
from prosimos.multiprocess.organization.catalogue.model import CatalogueObject
from prosimos.multiprocess.organization.settings import Organization
from prosimos.multiprocess.organization.setup import set_up
from prosimos.multiprocess.runner import run
from prosimos.multiprocess.runner.config import SimulationConfig
from testing_scripts.multiprocess.orchestrator_settings import settings_of

ROUTING = "testing_scripts/assets/order_routing/simulation.json"
MANAGEMENT = "testing_scripts/assets/order_management/simulation.json"


def test_a_setup_builds_the_engines_of_its_own_processes_only_and_returns_only_them():
    config = SimulationConfig.from_json(ROUTING)
    shop, partner = config.organizations

    # in the order the organization lists its processes
    assert list(set_up(shop, config.start_datetime, 1)) == ["Sales", "Billing", "TartuWarehouse"]
    assert list(set_up(partner, config.start_datetime, 1)) == ["TallinnWarehouse"]
    assert all(isinstance(engine, SimulationEngine) for engine in set_up(shop, config.start_datetime, 1).values())


def test_the_runner_hands_each_setup_only_its_own_organization(monkeypatch, tmp_path):
    config = SimulationConfig.from_json(ROUTING)
    shop, partner = settings_of(config)
    # a catalogue of each organization's own, which the other's setup must not get
    config = dataclasses.replace(config, seed=1, organizations=[
        dataclasses.replace(shop, catalogues={"customer": [CatalogueObject("c1")]}),
        dataclasses.replace(partner, catalogues={"shelf": [CatalogueObject("s1")]})])
    calls = []

    def recording_set_up(*args, **kwargs):
        engines = set_up(*args, **kwargs)
        calls.append((args, kwargs, list(engines)))
        return engines

    monkeypatch.setattr(run, "set_up", recording_set_up)
    run.run_multiprocess_simulation(config, str(tmp_path / "log.csv"))

    assert [(args[0], engines) for args, _, engines in calls] == [
        (config.organizations[0], ["Sales", "Billing", "TartuWarehouse"]),
        (config.organizations[1], ["TallinnWarehouse"])]
    # besides its organization, a setup gets the start, the seed, and what its processes write their logs to:
    # nothing that holds another organization
    assert all(not isinstance(value, (SimulationConfig, Organization)) for args, kwargs, _ in calls
               for value in [*args[1:], *kwargs.values()])


def test_a_process_cannot_use_another_organizations_catalogue():
    # the warehouse looks its items' weights up in the product catalogue, which the shop holds
    config = SimulationConfig.from_json(MANAGEMENT)
    [shop] = settings_of(config)
    sales = [spec for spec in shop.processes if spec.name == "Sales"]
    logistics = Organization("Logistics", [spec for spec in shop.processes if spec.name != "Sales"])

    assert list(set_up(dataclasses.replace(shop, processes=sales), config.start_datetime, 1)) == ["Sales"]
    with pytest.raises(InvalidSimScenarioException, match="Warehouse.*names unknown catalogue 'product'"):
        set_up(logistics, config.start_datetime, 1)


def test_the_merged_log_lists_the_processes_columns_in_process_name_order_whichever_organization_comes_first(
        tmp_path):
    # the shop is set up first, with TartuWarehouse, but the partner's TallinnWarehouse comes first by name
    config = SimulationConfig.from_json(ROUTING)
    shop, partner = settings_of(config)

    def with_column(spec, column):
        with open(spec.json_path) as file:
            settings = json.load(file)
        settings["case_attributes"] = [{"name": column, "type": "discrete", "values": [{"key": "a", "value": 1}]}]
        json_path = tmp_path / f"{spec.name}.json"
        json_path.write_text(json.dumps(settings))
        return dataclasses.replace(spec, json_path=str(json_path))

    shop = dataclasses.replace(shop, processes=[with_column(spec, "dock") if spec.name == "TartuWarehouse" else spec
                                                for spec in shop.processes])
    partner = dataclasses.replace(partner, processes=[with_column(spec, "shelf") for spec in partner.processes])
    log = tmp_path / "log.csv"
    run.run_multiprocess_simulation(dataclasses.replace(config, seed=1, organizations=[shop, partner]), str(log))

    with open(log, newline="") as file:
        header = next(csv.reader(file))
    assert header[-3:] == ["city", "shelf", "dock"]
