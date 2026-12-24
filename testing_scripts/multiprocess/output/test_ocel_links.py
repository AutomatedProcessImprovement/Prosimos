"""
OCEL event links.
"""
import json
from datetime import datetime

import pytest
import pytz

from prosimos.exceptions import InvalidSimScenarioException
from prosimos.orchestration.config import ProcessSpec, SimulationConfig
from prosimos.orchestration.prosimos_engine import ProsimosEngine
from prosimos.orchestration.simulation import run_multiprocess_simulation
from testing_scripts.multiprocess.bpmn.test_end_events import _model
from testing_scripts.multiprocess.output.test_message_events import collected_events
from testing_scripts.multiprocess.orchestrator_settings import one_organization

ASSETS = "testing_scripts/assets/messaging"
START = pytz.utc.localize(datetime(2024, 1, 1, 9))


def _events(ocel, activity):
    return [event for event in ocel["events"] if event["type"] == activity]


def _owner(event):
    """The event's own case's object, and the qualifier of that link: always the first relationship."""
    own = event["relationships"][0]
    return own["objectId"], own["qualifier"]


def _linked(event, qualifier):
    return {link["objectId"] for link in event["relationships"][1:] if link["qualifier"] == qualifier}


def test_every_create_package_is_linked_to_exactly_the_items_its_package_collected(management_run, packed_items):
    _, _, ocel, _ = management_run

    events = _events(ocel, "create package")
    assert events
    for event in events:
        [package] = [link["objectId"] for link in event["relationships"] if link["qualifier"] == "creates"]
        items = [link["objectId"] for link in event["relationships"] if link["qualifier"] == "item"]
        assert sorted(items) == sorted(packed_items[package])
        assert len(event["relationships"]) == 1 + len(items)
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
    assert [case.object_id for _, case in report.stalled] == [order.case]
    assert report.engine_warnings == []
    [claimer] = [claimer for record in report.message_records for claimer in record.claimers]
    assert (claimer.at, claimer.enabled) == (START.replace(minute=20), START.replace(minute=10))
    assert [event["type"] for event in events if event["attributes"][0]["name"] != "resource"] == [
        claimer.activity]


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
        ("Deliver", "01-01T11:00", []), ("Delivered", "01-01T11:00", []),
        ("Deliver", "01-02T11:00", []), ("Delivered", "01-02T11:00", [])]
    [publisher] = {publisher for record in report.message_records for publisher in record.publishers
                   if publisher.at == START.replace(hour=11)}
    assert (publisher.activity, publisher.enabled) == ("Delivered", START.replace(hour=11))


def test_the_events_of_a_process_without_an_objects_section_are_those_of_one_with_an_empty_section(tmp_path):
    (tmp_path / "without").mkdir()
    (tmp_path / "empty").mkdir()

    assert _delivery_ocel(tmp_path / "without", None)[1] == _delivery_ocel(tmp_path / "empty", {})[1]


def test_a_message_qualifier_must_be_a_non_empty_string(tmp_path):
    with open(f"{ASSETS}/orders_and_trucks.json") as file:
        settings = json.load(file)
    settings["messages"]["consume"][0]["qualifier"] = ""
    (tmp_path / "orders.json").write_text(json.dumps(settings))
    spec = ProcessSpec("Orders", f"{ASSETS}/orders_and_trucks.bpmn", str(tmp_path / "orders.json"), 1)

    with pytest.raises(InvalidSimScenarioException,
                       match=r"messages.consume\[0\]: 'qualifier' must be a non-empty string"):
        ProsimosEngine(spec, START, None, seed=1)
