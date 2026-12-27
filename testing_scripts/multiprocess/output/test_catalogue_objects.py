"""
The catalogue objects of the combined OCEL file come from the engines' final reports: each engine reports the objects
of its organization's catalogues that its cases held, with their values over time, and the runner writes those. A
catalogue object no case held isn't written, and the runner never reads a catalogue. Outside its organization, a
catalogue object's id carries the organization and the catalogue, so two organizations' objects never share one.
"""
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytz

from prosimos.multiprocess.orchestrator.protocol import CreatedObject, EngineReport
from prosimos.multiprocess.organization.catalogue.model import CatalogueObject, Reference
from prosimos.multiprocess.organization.settings import Organization, ProcessSpec
from prosimos.multiprocess.runner.config import SimulationConfig
from prosimos.multiprocess.runner.output import held_catalogue_objects
from prosimos.multiprocess.runner.run import run_multiprocess_simulation

START = pytz.utc.localize(datetime(2024, 1, 1, 9))
MESSAGING = Path("testing_scripts/assets/messaging")


def _picking_shop(tmp_path, weights, organization="Shop", process="Sales"):
    """Shop, whose Sales picks each order's customer from three, by weights, and which also holds a region no
    reference names."""
    settings = json.loads((MESSAGING / "sales.json").read_text())
    settings["objects"] = {"order": {"created_by": "Start", "single": True,
                                     "o2o": {"customer": {"qualifier": "placed by"}}},
                           "customer": {"single": True}}
    path = tmp_path / f"{process}.json"
    path.write_text(json.dumps(settings))
    sales = ProcessSpec(process, str(MESSAGING / "sales.bpmn"), str(path), 10,
                        references=(Reference("customer", tuple(weights.items())),))
    return Organization(organization, [sales], {"customer": [CatalogueObject(customer) for customer in weights],
                                                "region": [CatalogueObject("north")]})


def test_a_catalogue_object_no_case_held_is_not_written(tmp_path):
    ocel_path = tmp_path / "log.json"
    report = run_multiprocess_simulation(SimulationConfig([_picking_shop(tmp_path, {"c1": 1, "c2": 1, "c3": 0})],
                                                          START, 1), ocel_out_path=ocel_path)
    ocel = json.loads(ocel_path.read_text())

    held = {join.object_id for join in report.object_links["Sales"][0] if join.object_type == "customer"}
    written = sorted(obj["id"] for obj in ocel["objects"] if obj["type"] in ("customer", "region"))
    assert held == {"Shop-customer-c1", "Shop-customer-c2"}
    assert written == ["Shop-customer-c1", "Shop-customer-c2"]
    assert [obj.id for obj in report.engine_reports["Sales"].catalogue_objects] == ["Shop-customer-c1",
                                                                                    "Shop-customer-c2"]


def test_two_organizations_each_with_a_customer_c1_give_two_objects(tmp_path):
    ocel_path = tmp_path / "log.json"
    organizations = [_picking_shop(tmp_path, {"c1": 1}, "Restaurant", "Booking"),
                     _picking_shop(tmp_path, {"c1": 1}, "Wolt", "Delivery")]
    report = run_multiprocess_simulation(SimulationConfig(organizations, START, 1), ocel_out_path=ocel_path)
    ocel = json.loads(ocel_path.read_text())

    # each organization's weights name its own c1; outside, each c1 carries its organization, the type stays customer
    assert sorted((obj["type"], obj["id"]) for obj in ocel["objects"] if obj["type"] == "customer") == [
        ("customer", "Restaurant-customer-c1"), ("customer", "Wolt-customer-c1")]
    assert {process: {join.object_id for join in report.object_links[process][0] if join.object_type == "customer"}
            for process in ("Booking", "Delivery")} == {"Booking": {"Restaurant-customer-c1"},
                                                        "Delivery": {"Wolt-customer-c1"}}
    linked = {link["objectId"] for event in ocel["events"] for link in event["relationships"]}
    assert {"Restaurant-customer-c1", "Wolt-customer-c1"} <= linked


def _reported(*objects):
    return EngineReport(catalogue_objects=list(objects))


def test_catalogue_objects_are_written_once_in_the_order_they_are_first_reported_with_the_longest_values():
    later = START + timedelta(days=30)
    kindle = [("price", 100, START)]
    kindle_changed = [("price", 100, START), ("price", 103, later)]

    written = held_catalogue_objects([
        [_reported(CreatedObject("product", "Kindle", kindle)),
         _reported(CreatedObject("product", "Kindle", kindle_changed), CreatedObject("product", "iPhone", []))],
        [_reported(CreatedObject("shelf", "s1", [("aisle", 4, START)]))]])

    # an engine whose last event came after the change reports it; one that ended before doesn't
    assert written == [("product", "Kindle", kindle_changed), ("product", "iPhone", []),
                       ("shelf", "s1", [("aisle", 4, START)])]
