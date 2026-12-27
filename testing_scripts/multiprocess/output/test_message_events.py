"""
Message events in the OCEL file, including simultaneous messages, races and capacity.
"""
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytz

from prosimos.multiprocess.runner.config import SimulationConfig
from prosimos.multiprocess.organization.settings import ProcessSpec
from prosimos.multiprocess.runner.run import run_multiprocess_simulation
from testing_scripts.multiprocess.messaging.test_item_verdicts import (PICKING, PICKING_JSON, SALES, SALES_JSON,
                                                                     picking_in)
from testing_scripts.multiprocess.messaging.test_collect import ORDERS, settings_with
from testing_scripts.multiprocess.orchestrator_settings import one_organization
from testing_scripts.multiprocess.scripted_engine import ScriptedEngine

START = pytz.utc.localize(datetime(2024, 1, 1, 9))
HOUR = timedelta(hours=1)
ROUTING = "testing_scripts/assets/order_routing"
ASSETS = "testing_scripts/assets/messaging"


def _ocel(tmp_path, specs, extra=None):
    config = SimulationConfig(one_organization(specs), START, 1, extra_processes=list(extra or {}))
    report = run_multiprocess_simulation(config, None, extra or {}, ocel_out_path=tmp_path / "log.json")
    with open(tmp_path / "log.json") as file:
        return report, json.load(file)["events"]


def _of(events, activity, owner=None):
    """(own object, time, linked objects) of each event of the activity, a message event."""
    result = []
    for event in events:
        if event["type"] != activity:
            continue
        assert [attribute["name"] for attribute in event["attributes"]] == ["message", "message_type", "message_id"]
        links = event["relationships"]
        own = links[0] if owner is None else next(link for link in links if link["qualifier"] == owner)
        result.append((own["objectId"], event["time"], [link["objectId"] for link in links if link is not own]))
    return result


def _marks(events, activity):
    """(message, message_type, message_id) of each event of the activity."""
    return [tuple(attribute["value"] for attribute in event["attributes"]) for event in events
            if event["type"] == activity]


def _at(moment):
    return moment.astimezone(pytz.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def test_a_fan_out_of_3_writes_one_event_with_3_links_and_each_message_start_its_own(tmp_path):
    # Sales creates the items at its throw. Each Picking case receives its item and the order.
    sales = json.loads(Path(SALES_JSON).read_text())
    sales["objects"]["item"] = {"created_by": "Throw_Items", "quantity": {"case_attribute": "items"}}
    sales["messages"]["publish"][0]["fan_out"] = {"list": "item", "as": "item"}
    picking = json.loads(Path(PICKING_JSON).read_text())
    picking["objects"]["item"] = {"single": True}
    picking["messages"]["consume"][0]["objects"] = ["item", "order"]
    (tmp_path / "sales.json").write_text(json.dumps(sales))
    (tmp_path / "picking.json").write_text(json.dumps(picking))
    report, events = _ocel(tmp_path, [ProcessSpec("Sales", SALES, str(tmp_path / "sales.json"), 1),
                                       ProcessSpec("Picking", PICKING, str(tmp_path / "picking.json"))])

    placed = _at(START + timedelta(minutes=10))
    [order] = [join.object_id for join in report.object_links["Sales"][0] if join.object_type == "order"]
    items = [message.attributes["item"] for message in report.published if message.type == "ItemOrdered"]
    assert len(set(items)) == len(items) == 3
    assert _of(events, "Items ordered", "order") == [(order, placed, items)]
    assert _of(events, "Item ordered", "item") == [(item, placed, [order]) for item in items]
    # the throw's one event lists the 3 ids in the order they were published; each start has its own
    ids = [message.id for message in report.published if message.type == "ItemOrdered"]
    assert _marks(events, "Items ordered") == [("sent", "ItemOrdered", ",".join(ids))]
    assert sorted(_marks(events, "Item ordered")) == sorted(("received", "ItemOrdered", id_) for id_ in ids)


def _verdicts(tmp_path, picking_json=None):
    """Sales places one order (10 minutes) and sends an ItemOrdered per item, each starting an item in Picking; one
    picker picks each in turn (an hour, or picking_json's time) and sends ItemReady; Sales collects them in a race
    against 2 days, then sends each item Shipped, or Canceled. The report, the order's id, and the OCEL events."""
    report, events = _ocel(tmp_path, [
        ProcessSpec("Sales", SALES, SALES_JSON, 1),
        ProcessSpec("Picking", PICKING, picking_json or PICKING_JSON)])
    [order] = [join.object_id for join in report.object_links["Sales"][0] if join.object_type == "order"]
    return report, order, events


def test_a_collect_taking_messages_at_different_moments_writes_one_event_each(tmp_path):
    # the order waits for its 3 items from 09:10; they are picked one after the other, by 10:10, 11:10 and 12:10
    _, order, events = _verdicts(tmp_path)

    assert _of(events, "All items ready") == [
        (order, _at(START + timedelta(minutes=10) + number * HOUR), []) for number in (1, 2, 3)]


def test_a_message_taken_on_a_race_branch_that_lost_is_still_written(tmp_path):
    # picking takes 20 hours each: two items are ready within the 2 days, then the deadline wins and cancels
    picking_json = picking_in(tmp_path, 20)
    report, order, events = _verdicts(tmp_path, picking_json)

    ready = [message.time for message in report.published if message.type == "ItemReady"]
    deadline = START + timedelta(days=2, minutes=10)
    assert len(ready) == 3 and ready[1] < deadline < ready[2]
    assert [(own, time) for own, time, _ in _of(events, "All items ready")] == [
        (order, _at(time)) for time in ready[:2]]
    # a race timer's branch goes on 1 µs late
    assert [(own, time) for own, time, _ in _of(events, "Items cancelled")] == [
        (order, _at(deadline + timedelta(microseconds=1)))]
    assert not _of(events, "Items shipped")


def collected_events(tmp_path, minutes):
    """The only order collects ItemReady messages from Picking at the given minutes."""
    def collecting(settings):
        entry = settings["messages"]["consume"][0]
        del entry["condition"]
        entry["append"] = {"item_ids": "item_id"}

    picking = ScriptedEngine("Picking")
    for number, minute in enumerate(minutes):
        picking.publish_at(START.replace(minute=minute), "ItemReady", item_id=picking.create("item", number))
    orders = ProcessSpec("Orders", ORDERS, settings_with(tmp_path, collecting), 1)
    return _ocel(tmp_path, [orders], {"Picking": picking})


def test_a_collect_taking_2_waiting_messages_at_once_writes_one_event(tmp_path):
    # Two items arrive before the order waits at 09:10 and a third at 09:30.
    report, events = collected_events(tmp_path, (5, 5, 30))
    [order] = [join.object_id for join in report.object_links["Orders"][0] if join.object_type == "order"]
    assert _of(events, "All items ready") == [(order, _at(START.replace(minute=10)), []),
                                              (order, _at(START.replace(minute=30)), [])]
    first, second, third = [message.id for message in report.published]
    assert _marks(events, "All items ready") == [("received", "ItemReady", f"{first},{second}"),
                                                 ("received", "ItemReady", third)]


def test_a_message_end_event_writes_an_event_when_the_case_ends(tmp_path):
    # Order Routing's Sales and TartuWarehouse; the warehouse's end event Shipped sends each Shipment
    report, events = _ocel(tmp_path, [
        ProcessSpec("Sales", f"{ROUTING}/sales.bpmn", f"{ROUTING}/sales.json", 20),
        ProcessSpec("TartuWarehouse", f"{ROUTING}/tartu_warehouse.bpmn",
                    f"{ROUTING}/tartu_warehouse.json")])

    shipments = [message for message in report.published if message.type == "Shipment"]
    shipped = _of(events, "Shipped", "shipment")
    assert len(shipped) == len(shipments) > 0
    assert sorted((time, shipment, order) for shipment, time, [order] in shipped) == sorted(
        (_at(message.time), message.attributes["shipment"], message.attributes["order"]) for message in shipments)


def test_with_capacity_each_resumed_case_writes_its_own_event(tmp_path):
    # two orders wait at the dock from 09:00 and 09:10 (orders_and_trucks); the Carrier's truck at 09:30 takes both
    carrier = ScriptedEngine("Carrier")
    carrier.publish_at(START.replace(minute=30), "Truck", dock="Tartu", truck=carrier.create("truck", 0))
    settings = json.loads(Path(f"{ASSETS}/orders_and_trucks.json").read_text())
    settings["objects"]["truck"]["link_events"] = []
    path = tmp_path / "orders.json"
    path.write_text(json.dumps(settings))

    report, events = _ocel(tmp_path, [ProcessSpec("Orders", f"{ASSETS}/orders_and_trucks.bpmn",
                                                  str(path), 3)],
                           {"Carrier": carrier})

    [truck] = [record for record in report.message_records if record.type == "Truck"]
    orders = {join.case_id: join.object_id for join in report.object_links["Orders"][0] if join.object_type == "order"}
    assert _of(events, "Truck at the dock") == [
        (orders[claimer.case_id], _at(START.replace(minute=30)), []) for claimer in truck.claimers]
    assert len(truck.claimers) == 2


def test_both_ends_of_a_message_carry_its_id(tmp_path):
    # Order Routing's Sales and TartuWarehouse: OrderPlaced goes from Sales to the warehouse, Shipment back
    report, events = _ocel(tmp_path, [
        ProcessSpec("Sales", f"{ROUTING}/sales.bpmn", f"{ROUTING}/sales.json", 20),
        ProcessSpec("TartuWarehouse", f"{ROUTING}/tartu_warehouse.bpmn",
                    f"{ROUTING}/tartu_warehouse.json")])

    ends = {}
    for event in events:
        attributes = {attribute["name"]: attribute["value"] for attribute in event["attributes"]}
        if "message" in attributes:
            ends.setdefault(attributes["message_id"], []).append((event["type"], attributes["message"],
                                                                  attributes["message_type"]))
    for message_type, sent_at, received_at in (("OrderPlaced", "Order placed", "Order placed"),
                                               ("Shipment", "Shipped", "Shipment received")):
        taken = [record.message_id for record in report.message_records
                 if record.type == message_type and record.claimers]
        # at the same time, the file lists events by process name: a receipt may come before its sending
        assert taken and all(sorted(ends[message_id], key=lambda end: end[1] != "sent") == [
            (sent_at, "sent", message_type), (received_at, "received", message_type)] for message_id in taken)
