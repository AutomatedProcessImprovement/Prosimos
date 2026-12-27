"""
A task's two OCEL events, start and complete, written from records: their instance ids, their order in the file, and
the objects each links at its own time.
"""
import json
from datetime import datetime, timedelta

import pytz

from prosimos.multiprocess.ocel.writer import MessageEvent, OcelProcess, write_ocel
from prosimos.multiprocess.orchestrator.protocol import JoinedObject

NINE = pytz.utc.localize(datetime(2024, 1, 1, 9))
MINUTE = timedelta(minutes=1)


def _row(case_id, activity, start, end):
    return {"case_id": str(case_id), "activity": activity, "resource": f"{activity} clerk", "start_time": start,
            "enable_time": start, "end_time": end}


def _shop():
    """Shop's case 0 holds an order from 09:00. Pack (09:00-10:00) creates a package at its completion. Check, logged
    at 09:05, waits for a resource and runs 09:20-09:40; a parallel branch receives an item at 09:30. Note, logged
    after Check, runs 09:10-09:12. Stamp, enabled when Pack completes, takes no time and creates a receipt; the
    message end Packed follows at 10:00. Case 1's Pack runs 09:00-09:15. Orders are the engine's pass orders: a row's
    start order is taken when it is logged, its completion's at its pass (the same order at an element the engine
    doesn't watch)."""
    joins = (JoinedObject(0, "order", "Shop-order-1", "Start", NINE, 0),
             JoinedObject(0, "item", "Shop-item-1", "Catch_Item", NINE + 30 * MINUTE, 6),
             JoinedObject(0, "package", "Shop-package-1", "Pack", NINE + 60 * MINUTE, 9),
             JoinedObject(0, "receipt", "Shop-receipt-1", "Stamp", NINE + 60 * MINUTE, 11))
    rows = [("Shop", _row(0, "Pack", NINE, NINE + 60 * MINUTE)),
            ("Shop", _row(1, "Pack", NINE, NINE + 15 * MINUTE)),
            ("Shop", _row(0, "Check", NINE + 20 * MINUTE, NINE + 40 * MINUTE)),
            ("Shop", _row(0, "Note", NINE + 10 * MINUTE, NINE + 12 * MINUTE)),
            ("Shop", _row(0, "Stamp", NINE + 60 * MINUTE, NINE + 60 * MINUTE))]
    process = OcelProcess(joins=joins, row_orders=(9, 5, 7, 4, 11), row_start_orders=(1, 2, 3, 4, 10))
    elements = {"Shop": ["Pack", "Pack", "Check", "Note", "Stamp"]}
    packed = MessageEvent("Shop", 0, "Packed", "Packed", NINE + 60 * MINUTE, 12, "sent", ["Packed"], ["m2"])
    return {"Shop": process}, rows, elements, [packed]


def _events(tmp_path, processes, rows, elements, message_events):
    path = tmp_path / "ocel.json"
    write_ocel(path, processes, rows, elements, message_events)
    return json.loads(path.read_text())["events"]


def _summary(event):
    """(type, minutes after 09:00, lifecycle, instance id, linked objects) of an event."""
    attributes = {attribute["name"]: attribute["value"] for attribute in event["attributes"]}
    minutes = (datetime.fromisoformat(event["time"]) - NINE) // MINUTE
    return (event["type"], minutes, attributes.get("lifecycle"), attributes.get("instance_id"),
            [link["objectId"] for link in event["relationships"]])


def test_each_task_writes_a_start_and_a_complete_event_each_linking_what_the_case_holds_at_its_time(tmp_path):
    events = _events(tmp_path, *_shop())

    order, item, package, receipt = "Shop-order-1", "Shop-item-1", "Shop-package-1", "Shop-receipt-1"
    assert [_summary(event) for event in events] == [
        ("Pack", 0, "start", "Shop-0-1", [order]),
        ("Pack", 0, "start", "Shop-1-1", []),
        # Note starts before Check: its run in the case comes first, though its row was logged after Check's
        ("Note", 10, "start", "Shop-0-2", [order]),
        ("Note", 12, "complete", "Shop-0-2", [order]),
        ("Pack", 15, "complete", "Shop-1-1", []),
        # the item joined while Check ran: only its completion links it
        ("Check", 20, "start", "Shop-0-3", [order]),
        ("Check", 40, "complete", "Shop-0-3", [order, item]),
        # the package Pack creates is linked by its completion only
        ("Pack", 60, "complete", "Shop-0-1", [order, item, package]),
        # Stamp takes no time: its start comes first and doesn't link the receipt it creates
        ("Stamp", 60, "start", "Shop-0-4", [order, item, package]),
        ("Stamp", 60, "complete", "Shop-0-4", [order, item, package, receipt]),
        ("Packed", 60, None, None, [order, item, package, receipt])]


def test_a_task_s_events_have_its_lifecycle_instance_id_and_resource_and_a_message_event_its_message(tmp_path):
    events = _events(tmp_path, *_shop())

    assert events[0]["attributes"] == [{"name": "lifecycle", "value": "start"},
                                       {"name": "instance_id", "value": "Shop-0-1"},
                                       {"name": "resource", "value": "Pack clerk"}]
    assert events[7]["attributes"] == [{"name": "lifecycle", "value": "complete"},
                                       {"name": "instance_id", "value": "Shop-0-1"},
                                       {"name": "resource", "value": "Pack clerk"}]
    assert events[-1]["attributes"] == [{"name": "message", "value": "sent"},
                                        {"name": "message_type", "value": "Packed"},
                                        {"name": "message_id", "value": "m2"}]


def test_the_event_types_list_a_task_s_attributes_and_a_message_end_s(tmp_path):
    path = tmp_path / "ocel.json"
    write_ocel(path, *_shop())

    task = [{"name": name, "type": "string"} for name in ("lifecycle", "instance_id", "resource")]
    message = [{"name": name, "type": "string"} for name in ("message", "message_type", "message_id")]
    assert json.loads(path.read_text())["eventTypes"] == [
        {"name": "Check", "attributes": task}, {"name": "Note", "attributes": task},
        {"name": "Pack", "attributes": task}, {"name": "Packed", "attributes": message},
        {"name": "Stamp", "attributes": task}]


def test_a_start_and_its_completion_with_the_same_time_and_order_are_written_start_first(tmp_path):
    # a task that takes no time at an element its engine doesn't watch: both events have the row's one order
    rows = [("Shop", _row(0, "Note", NINE, NINE)), ("Shop", _row(0, "Sign", NINE, NINE))]
    processes = {"Shop": OcelProcess(row_orders=(0, 1), row_start_orders=(0, 1))}

    events = _events(tmp_path, processes, rows, {"Shop": ["Note", "Sign"]}, [])

    assert [_summary(event)[:4] for event in events] == [
        ("Note", 0, "start", "Shop-0-1"), ("Note", 0, "complete", "Shop-0-1"),
        ("Sign", 0, "start", "Shop-0-2"), ("Sign", 0, "complete", "Shop-0-2")]


def test_instance_ids_count_each_process_s_cases_on_their_own(tmp_path):
    rows = [("Shop", _row(0, "Pack", NINE, NINE + MINUTE)), ("Bank", _row(0, "Pay", NINE, NINE + MINUTE)),
            ("Shop", _row(0, "Pack", NINE + MINUTE, NINE + 2 * MINUTE))]
    processes = {"Shop": OcelProcess(row_orders=(1, 3), row_start_orders=(0, 2)),
                 "Bank": OcelProcess(row_orders=(1,), row_start_orders=(0,))}

    events = _events(tmp_path, processes, rows, {"Shop": ["Pack", "Pack"], "Bank": ["Pay"]}, [])

    assert sorted({_summary(event)[3] for event in events}) == ["Bank-0-1", "Shop-0-1", "Shop-0-2"]


def test_each_message_end_writes_one_event_whatever_the_tasks(tmp_path):
    processes, rows, elements, packed = _shop()
    later = [MessageEvent("Shop", 1, "Packed", "Packed", NINE + 15 * MINUTE, 3, "sent", ["Packed"], ["m1"])]

    events = _events(tmp_path, processes, rows, elements, packed + later)

    assert len(events) == 2 * len(rows) + 2
    assert [_summary(event)[:3] for event in events if _summary(event)[2] is None] == [
        ("Packed", 15, None), ("Packed", 60, None)]
