"""
OCEL event links.
"""
import json
from datetime import datetime

import pytz

from prosimos.multiprocess.runner.config import SimulationConfig
from prosimos.multiprocess.organization.settings import ProcessSpec
from prosimos.multiprocess.runner.run import run_multiprocess_simulation
from testing_scripts.multiprocess.bpmn.test_end_events import _model
from testing_scripts.multiprocess.output.test_message_events import collected_events
from testing_scripts.multiprocess.orchestrator_settings import one_organization

START = pytz.utc.localize(datetime(2024, 1, 1, 9))


def _events(ocel, activity):
    return [event for event in ocel["events"] if event["type"] == activity]


def _owner(event):
    """The event's own case's object, and the qualifier of that link: always the first relationship."""
    own = event["relationships"][0]
    return own["objectId"], own["qualifier"]


def _linked(event, qualifier):
    return {link["objectId"] for link in event["relationships"][1:] if link["qualifier"] == qualifier}


def _attribute(event, name):
    return next(attribute["value"] for attribute in event["attributes"] if attribute["name"] == name)


def test_every_create_package_is_linked_to_exactly_the_items_its_package_collected(management_run, packed_items):
    # the package is created at the task's completion: its start links only the items
    _, _, ocel, _ = management_run

    events = _events(ocel, "create package")
    pairs = {}
    for event in events:
        pairs.setdefault(_attribute(event, "instance_id"), {})[_attribute(event, "lifecycle")] = event
    assert pairs and len(events) == 2 * len(pairs)
    for pair in pairs.values():
        [package] = [link["objectId"] for link in pair["complete"]["relationships"] if link["qualifier"] == "creates"]
        items = [link["objectId"] for link in pair["complete"]["relationships"] if link["qualifier"] == "item"]
        assert sorted(items) == sorted(packed_items[package])
        assert len(pair["complete"]["relationships"]) == 1 + len(items)
        assert pair["start"]["relationships"] == [link for link in pair["complete"]["relationships"]
                                                  if link["qualifier"] == "item"]
    assert any(len(event["relationships"]) > 2 for event in events)


def test_an_items_events_link_neither_its_order_nor_its_package(management_run):
    # Warehouse holds the order but excludes it from event links. Packaging receives the item later.
    _, _, ocel, _ = management_run
    item_events = [event for event in ocel["events"] if event["type"] in ("item out of stock", "reorder item", "pick item")]

    object_type = {obj["id"]: obj["type"] for obj in ocel["objects"]}
    assert item_events
    assert {object_type[link["objectId"]] for event in item_events for link in event["relationships"]} == {"item", "product"}


def test_a_case_still_waiting_at_the_end_writes_an_event_for_the_message_it_took(tmp_path):
    # order 0 waits at Catch_Items from 09:10 for 3 items and gets one, at 09:20; it never reaches Pack
    report, events = collected_events(tmp_path, (20,))

    [order] = [join for join in report.object_links["Orders"][0] if join.object_type == "order"]
    assert [case.case_id for _, case in report.stalled] == [order.case_id]
    assert report.engine_warnings == []
    [claimer] = [claimer for record in report.message_records for claimer in record.claimers]
    assert (claimer.at, claimer.enabled) == (START.replace(minute=20), START.replace(minute=10))
    assert [event["type"] for event in events if event["attributes"][0]["name"] == "message"] == [claimer.activity]


# a process without an objects section: its events are written as with an empty section, linking nothing

def _delivery_ocel(tmp_path, objects):
    """The run report and OCEL events of 2 orders, a day apart from 09:00, each delivered (2 hours) and announced
    at a message end event, Delivered; objects: the process's objects section, None for none."""
    bpmn, json_path = _model(tmp_path, {"Start": "startEvent", "Deliver": "task", "Delivered": "endEvent:message"},
                             [("start", "Start", "Deliver"), ("delivered", "Deliver", "Delivered")],
                             hours={"Deliver": 2}, objects=objects,
                             messages={"publish": [{"event_id": "Delivered", "type": "Delivered"}]})
    config = SimulationConfig(one_organization([ProcessSpec("Orders", str(bpmn), str(json_path), 2)]), START, 1)
    report = run_multiprocess_simulation(config, None, ocel_out_path=tmp_path / "log.json")
    return report, json.loads((tmp_path / "log.json").read_text())["events"]


def test_a_process_without_an_objects_section_writes_its_tasks_and_message_events_linking_nothing(tmp_path):
    report, events = _delivery_ocel(tmp_path, None)

    assert [(event["type"], event["time"][5:16], event["relationships"]) for event in events] == [
        ("Deliver", "01-01T09:00", []), ("Deliver", "01-01T11:00", []), ("Delivered", "01-01T11:00", []),
        ("Deliver", "01-02T09:00", []), ("Deliver", "01-02T11:00", []), ("Delivered", "01-02T11:00", [])]
    [publisher] = {publisher for record in report.message_records for publisher in record.publishers
                   if publisher.at == START.replace(hour=11)}
    assert (publisher.activity, publisher.enabled) == ("Delivered", START.replace(hour=11))


def test_the_events_of_a_process_without_an_objects_section_are_those_of_one_with_an_empty_section(tmp_path):
    (tmp_path / "without").mkdir()
    (tmp_path / "empty").mkdir()

    assert _delivery_ocel(tmp_path / "without", None)[1] == _delivery_ocel(tmp_path / "empty", {})[1]


# a task's start and complete events each link what the case holds at their own time

def test_an_object_a_task_creates_is_linked_by_its_completion_only_also_when_the_task_takes_no_time(tmp_path):
    # each case's order is made at its start; Pack (an hour) creates a package, then Stamp (no time) a receipt
    bpmn, json_path = _model(tmp_path, {"Start": "startEvent", "Pack": "task", "Stamp": "task", "End": "endEvent"},
                             [("a", "Start", "Pack"), ("b", "Pack", "Stamp"), ("c", "Stamp", "End")],
                             hours={"Stamp": 0},
                             objects={"order": {"single": True, "created_by": "Start"},
                                      "package": {"single": True, "created_by": "Pack"},
                                      "receipt": {"single": True, "created_by": "Stamp"}})
    config = SimulationConfig(one_organization([ProcessSpec("Shop", str(bpmn), str(json_path), 1)]), START, 1)
    report = run_multiprocess_simulation(config, None, ocel_out_path=tmp_path / "log.json")
    events = json.loads((tmp_path / "log.json").read_text())["events"]

    created = {join.object_type: join.object_id for join in report.object_links["Shop"][0]}
    assert [(event["type"], _attribute(event, "lifecycle"), event["time"][11:16],
             [link["objectId"] for link in event["relationships"]]) for event in events] == [
        ("Pack", "start", "09:00", [created["order"]]),
        ("Pack", "complete", "10:00", [created["order"], created["package"]]),
        ("Stamp", "start", "10:00", [created["order"], created["package"]]),
        ("Stamp", "complete", "10:00", [created["order"], created["package"], created["receipt"]])]
    assert {_attribute(event, "instance_id") for event in events} == {"Shop-0-1", "Shop-0-2"}


def test_an_end_event_sending_several_types_lists_each_type_once_and_every_id(tmp_path):
    # Delivered publishes one message per entry: Delivered, Billed, then Delivered again
    entries = [{"event_id": "Delivered", "type": message_type} for message_type in ("Delivered", "Billed", "Delivered")]
    bpmn, json_path = _model(tmp_path, {"Start": "startEvent", "Deliver": "task", "Delivered": "endEvent:message"},
                             [("start", "Start", "Deliver"), ("delivered", "Deliver", "Delivered")],
                             messages={"publish": entries})
    config = SimulationConfig(one_organization([ProcessSpec("Orders", str(bpmn), str(json_path), 1)]), START, 1)
    report = run_multiprocess_simulation(config, None, ocel_out_path=tmp_path / "log.json")
    events = json.loads((tmp_path / "log.json").read_text())["events"]

    assert [message.type for message in report.published] == ["Delivered", "Billed", "Delivered"]
    [delivered] = _events({"events": events}, "Delivered")
    assert delivered["attributes"] == [
        {"name": "message", "value": "sent"}, {"name": "message_type", "value": "Delivered,Billed"},
        {"name": "message_id", "value": ",".join(message.id for message in report.published)}]
