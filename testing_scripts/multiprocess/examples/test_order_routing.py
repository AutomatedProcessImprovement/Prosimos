"""
The Order Routing example (docs/order-routing.md): Sales, Billing and the two warehouses, all real Prosimos models
loaded from one configuration file and run with run_multiprocess_simulation.
"""
import csv
import json
from collections import Counter
from datetime import datetime

import pytest

from prosimos.multiprocess.runner.config import SimulationConfig
from prosimos.multiprocess.runner.run import run_multiprocess_simulation

CONFIG = "testing_scripts/assets/order_routing/simulation.json"  # seed 1, 20 orders
SERVES = {"TartuWarehouse": {"Tartu", "Tapa"}, "TallinnWarehouse": {"Tallinn", "Tapa"}}


def _run(log_path):
    report = run_multiprocess_simulation(SimulationConfig.from_json(CONFIG), log_path)
    with open(log_path, encoding="utf-8") as file:
        return report, list(csv.DictReader(file))


@pytest.fixture
def run(tmp_path):
    """The report, the merged log's rows, and each order's city."""
    report, rows = _run(tmp_path / "merged_log.csv")
    case_of = _case_of(report, "Sales")
    city = {case_of[int(row["case_id"])]: row["city"] for row in rows if row["process"] == "Sales"}
    return report, rows, city


def _case_of(report, process):
    """Case id -> the order its case created or received."""
    return {join.case_id: join.object_id for join in report.object_links[process][0] if join.object_type == "order"}


def _order_ids(report, process):
    return list(_case_of(report, process).values())


def test_the_merged_log_has_rows_from_all_four_processes(run):
    _, rows, city = run

    assert {row["process"] for row in rows} == {"Sales", "Billing", "TartuWarehouse", "TallinnWarehouse"}
    assert len(city) == 20 and set(city.values()) == {"Tartu", "Tallinn", "Tapa", "Pärnu"}


def test_billing_has_one_case_per_order_parnu_included(run):
    report, _, city = run

    assert sorted(_order_ids(report, "Billing")) == sorted(city)


def test_each_order_from_a_served_city_has_one_warehouse_case_and_is_closed_after_its_shipment(run):
    report, rows, city = run
    packed_by = {order_id: warehouse for warehouse in SERVES for order_id in _order_ids(report, warehouse)}
    shipments = {m.attributes["order"]: m for m in report.published if m.type == "Shipment"}
    order_of = _case_of(report, "Sales")
    closed = {order_of[int(row["case_id"])]: datetime.fromisoformat(row["start_time"])
              for row in rows if row["process"] == "Sales" and row["activity"] == "Close order"}

    served = sorted(order for order, order_city in city.items() if order_city != "Pärnu")
    assert {city[order] for order in served} == {"Tartu", "Tallinn", "Tapa"}
    assert sorted(closed) == served and sorted(shipments) == served  # only these are shipped and closed
    warehouse_cases = _order_ids(report, "TartuWarehouse") + _order_ids(report, "TallinnWarehouse")
    assert sorted(warehouse_cases) == served  # exactly one warehouse case per served order
    for order in served:
        assert city[order] in SERVES[packed_by[order]]
        assert shipments[order].source == packed_by[order]
        assert closed[order] >= shipments[order].time
    assert {packed_by[order] for order in served if city[order] == "Tapa"} == set(SERVES)  # Tapa goes to either


def test_parnu_orders_are_the_only_stalled_cases(run):
    report, _, city = run

    case_of = {order: case for case, order in _case_of(report, "Sales").items()}
    parnu = sorted(case_of[order] for order, order_city in city.items() if order_city == "Pärnu")
    assert len(parnu) == 3
    # each still waiting for its shipment
    assert [(process, case.case_id, case.event_id, case.message_types) for process, case in report.stalled] == [
        ("Sales", case, "Catch_Shipment", ["Shipment"]) for case in parnu]
    assert report.warnings == [] and report.engine_warnings == [] and report.unclaimed == []


def test_the_same_seed_gives_the_same_run(tmp_path):
    first = _run(tmp_path / "first.csv")
    second = _run(tmp_path / "second.csv")

    assert first == second


def test_the_ocel_output_writes_each_created_object_once_with_an_id_of_its_type(tmp_path):
    report = run_multiprocess_simulation(SimulationConfig.from_json(CONFIG), None, ocel_out_path=tmp_path / "log.json")
    with open(tmp_path / "log.json", encoding="utf-8") as file:
        objects = json.load(file)["objects"]

    assert Counter(obj["type"] for obj in objects) == {"order": 20, "invoice": 20, "shipment": 17}
    assert len({obj["id"] for obj in objects}) == len(objects)
    assert {obj["id"] for obj in objects} == {
        join.object_id for joins, *_ in report.object_links.values() for join in joins
    }
    # 12 shipments from Tartu, 5 from Tallinn
    created = {process: sum(join.object_type == "shipment" for join in report.object_links[process][0])
               for process in SERVES}
    assert created == {"TartuWarehouse": 12, "TallinnWarehouse": 5}


def test_the_ocel_output_links_each_invoice_and_shipment_to_its_order(tmp_path):
    run_multiprocess_simulation(SimulationConfig.from_json(CONFIG), None, ocel_out_path=tmp_path / "log.json")
    with open(tmp_path / "log.json", encoding="utf-8") as file:
        ocel = json.load(file)

    # every invoice bills one order and every shipment ships one; each order is billed once and shipped at most once
    order_of = {obj["id"]: [(link["objectId"], link["qualifier"]) for link in obj["relationships"]]
                for obj in ocel["objects"] if obj["type"] in ("invoice", "shipment")}
    assert all(len(links) == 1 for links in order_of.values())
    billed = [order for (order, qualifier), in order_of.values() if qualifier == "bills"]
    shipped = [order for (order, qualifier), in order_of.values() if qualifier == "ships"]
    orders = [obj["id"] for obj in ocel["objects"] if obj["type"] == "order"]
    assert sorted(billed) == sorted(orders)
    assert len(set(shipped)) == len(shipped) == 17
    # each event links the objects its case holds from the event at which they joined: an invoice's or shipment's
    # events the order it received, and an order's the shipment that ships it once Shipment received took it
    linked = Counter()
    for event in ocel["events"]:
        links = {link["qualifier"]: link["objectId"] for link in event["relationships"]}
        linked[event["type"], tuple(sorted(links))] += 1
        if "invoice" in links:
            assert order_of[links["invoice"]] == [(links["billed order"], "bills")]
        elif "shipment" in links:
            assert order_of[links["shipment"]] == [(links["packed order"], "ships")]
        elif "received shipment" in links:
            assert order_of[links["received shipment"]] == [(links["order"], "ships")]
    # a task's start and complete events both count; Place order creates the order, so its start links nothing
    assert linked == {
        ("Place order", ()): 20, ("Place order", ("order",)): 20,  # Sales, before its shipment
        ("Order placed", ("order",)): 20,
        ("Order placed", ("billed order", "invoice")): 20, ("Create invoice", ("billed order", "invoice")): 40,
        ("Order placed", ("packed order", "shipment")): 17, ("Pack order", ("packed order", "shipment")): 34,
        ("Shipped", ("packed order", "shipment")): 17,
        ("Shipment received", ("order", "received shipment")): 17, ("Close order", ("order", "received shipment")): 34}
