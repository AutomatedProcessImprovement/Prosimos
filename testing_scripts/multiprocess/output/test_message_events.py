"""
Message events in the OCEL file, including simultaneous messages, races and capacity.
"""
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytz

from prosimos.orchestration.config import ProcessSpec, SimulationConfig
from prosimos.orchestration.simulation import run_multiprocess_simulation
from testing_scripts.multiprocess.messaging.test_item_verdicts import PICKING, SALES, picking_in
from testing_scripts.multiprocess.messaging.test_collect import ORDERS, collecting_settings
from testing_scripts.multiprocess.orchestrator_settings import messaging_settings, one_organization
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
    """(own object, time, enable_time, linked objects) of each event of the activity."""
    def attribute(event, name):
        return next(attribute["value"] for attribute in event["attributes"] if attribute["name"] == name)

    result = []
    for event in events:
        if event["type"] != activity:
            continue
        links = event["relationships"]
        own = links[0] if owner is None else next(link for link in links if link["qualifier"] == owner)
        result.append((own["objectId"], event["time"], attribute(event, "enable_time"),
                       [link["objectId"] for link in links if link is not own]))
    return result


def _at(moment):
    return moment.astimezone(pytz.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def test_a_fan_out_of_3_writes_one_event_with_3_links_and_each_message_start_its_own(tmp_path):
    # Sales creates the items at its throw. Each Picking case receives its item and the order.
    sales = json.loads(Path(messaging_settings("orders_with_verdicts")).read_text())
    sales["objects"]["item"] = {"created_by": "Throw_Items", "quantity": {"case_attribute": "items"}}
    sales["messages"]["publish"][0]["fan_out"] = {"list": "item", "as": "item"}
    picking = json.loads(Path(messaging_settings("items_awaiting_verdict")).read_text())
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
    assert _of(events, "Items ordered", "order") == [(order, placed, placed, items)]
    assert _of(events, "Item ordered", "item") == [(item, placed, placed, [order]) for item in items]


def _verdicts(tmp_path, picking_json=None):
    """Sales places one order (10 minutes) and sends an ItemOrdered per item, each starting an item in Picking; one
    picker picks each in turn (an hour, or picking_json's time) and sends ItemReady; Sales collects them in a race
    against 2 days, then sends each item Shipped, or Canceled. The report, the order's id, and the OCEL events."""
    report, events = _ocel(tmp_path, [
        ProcessSpec("Sales", SALES, messaging_settings("orders_with_verdicts"), 1),
        ProcessSpec("Picking", PICKING, picking_json or messaging_settings("items_awaiting_verdict"))])
    [order] = [join.object_id for join in report.object_links["Sales"][0] if join.object_type == "order"]
    return report, order, events


def test_a_collect_taking_messages_at_different_moments_writes_one_event_each_enabled_when_the_case_began_waiting(
        tmp_path):
    # the order waits for its 3 items from 09:10; they are picked one after the other, by 10:10, 11:10 and 12:10
    _, order, events = _verdicts(tmp_path)

    waiting = _at(START + timedelta(minutes=10))
    assert _of(events, "All items ready") == [
        (order, _at(START + timedelta(minutes=10) + number * HOUR), waiting, []) for number in (1, 2, 3)]


def test_a_message_taken_on_a_race_branch_that_lost_is_still_written(tmp_path):
    # picking takes 20 hours each: two items are ready within the 2 days, then the deadline wins and cancels
    picking_json = picking_in(tmp_path, 20, base=messaging_settings("items_awaiting_verdict"))
    report, order, events = _verdicts(tmp_path, picking_json)

    ready = [message.time for message in report.published if message.type == "ItemReady"]
    deadline = START + timedelta(days=2, minutes=10)
    assert len(ready) == 3 and ready[1] < deadline < ready[2]
    assert [(own, time) for own, time, _, _ in _of(events, "All items ready")] == [
        (order, _at(time)) for time in ready[:2]]
    # a race timer's branch goes on 1 µs late
    assert [(own, time) for own, time, _, _ in _of(events, "Items cancelled")] == [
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
    orders = ProcessSpec("Orders", ORDERS, collecting_settings(tmp_path, collecting), 1)
    return _ocel(tmp_path, [orders], {"Picking": picking})


def test_a_collect_taking_2_waiting_messages_at_once_writes_one_event(tmp_path):
    # Two items arrive before the order waits at 09:10 and a third at 09:30.
    report, events = collected_events(tmp_path, (5, 5, 30))
    [order] = [join.object_id for join in report.object_links["Orders"][0] if join.object_type == "order"]
    waiting = _at(START.replace(minute=10))
    assert _of(events, "All items ready") == [(order, waiting, waiting, []),
                                              (order, _at(START.replace(minute=30)), waiting, [])]


def test_a_message_end_event_writes_an_event_when_the_case_ends(tmp_path):
    # Order Routing's Sales and TartuWarehouse; the warehouse's end event Shipped sends each Shipment
    report, events = _ocel(tmp_path, [
        ProcessSpec("Sales", f"{ROUTING}/sales.bpmn", f"{ROUTING}/sales.json", 20),
        ProcessSpec("TartuWarehouse", f"{ROUTING}/tartu_warehouse.bpmn",
                    f"{ROUTING}/tartu_warehouse.json")])

    shipments = [message for message in report.published if message.type == "Shipment"]
    shipped = _of(events, "Shipped", "shipment")
    assert len(shipped) == len(shipments) > 0
    assert sorted((time, shipment, order) for shipment, time, _, [order] in shipped) == sorted(
        (_at(message.time), message.attributes["shipment"], message.attributes["order"]) for message in shipments)
    assert all(time == enabled for _, time, enabled, _ in shipped)


def test_with_capacity_each_resumed_case_writes_its_own_event(tmp_path):
    # two orders wait at the dock from 09:00 and 09:10 (orders_and_trucks); the Carrier's truck at 09:30 takes both
    carrier = ScriptedEngine("Carrier")
    carrier.publish_at(START.replace(minute=30), "Truck", dock="Tartu", truck=carrier.create("truck", 0))
    settings = json.loads(Path(messaging_settings("orders_and_trucks")).read_text())
    settings["objects"]["truck"]["link_events"] = []
    path = tmp_path / "orders.json"
    path.write_text(json.dumps(settings))

    report, events = _ocel(tmp_path, [ProcessSpec("Orders", f"{ASSETS}/orders_and_trucks.bpmn",
                                                  str(path), 3)],
                           {"Carrier": carrier})

    [truck] = [record for record in report.message_records if record.type == "Truck"]
    orders = {join.case_id: join.object_id for join in report.object_links["Orders"][0] if join.object_type == "order"}
    assert [(own, time, links) for own, time, _, links in _of(events, "Truck at the dock")] == [
        (orders[claimer.case_id], _at(START.replace(minute=30)), []) for claimer in truck.claimers]
    assert len(truck.claimers) == 2
