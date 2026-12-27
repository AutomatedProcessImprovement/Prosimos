"""
The order of the OCEL file's events at one moment: a message's sent event before its received events, each process's
own events in their order, and otherwise by process name.
"""
import json
from datetime import datetime

import pytest
import pytz

from prosimos.multiprocess.ocel.writer import MessageEvent, OcelProcess, write_ocel
from prosimos.multiprocess.organization.settings import ProcessSpec
from prosimos.multiprocess.runner.config import SimulationConfig
from prosimos.multiprocess.runner.run import run_multiprocess_simulation
from testing_scripts.multiprocess.bpmn.test_end_events import _model
from testing_scripts.multiprocess.orchestrator_settings import one_organization

START = pytz.utc.localize(datetime(2024, 1, 1, 9))


def _attributes(event):
    return {attribute["name"]: attribute["value"] for attribute in event["attributes"]}


def _receipts_after_sends(events):
    """(received events whose messages have a sent event, those listed before one of those sent events)."""
    sends = {}  # message id -> the place of its last sent event
    for number, event in enumerate(events):
        if _attributes(event).get("message") == "sent":
            for message_id in _attributes(event)["message_id"].split(","):
                sends[message_id] = number
    paired = misplaced = 0
    for number, event in enumerate(events):
        if _attributes(event).get("message") == "received":
            ids = [message_id for message_id in _attributes(event)["message_id"].split(",") if message_id in sends]
            paired += bool(ids)
            misplaced += any(sends[message_id] > number for message_id in ids)
    return paired, misplaced


@pytest.mark.parametrize("example", ["order_management", "order_routing", "stock_reservation"])
def test_every_message_of_the_examples_is_listed_as_sent_before_it_is_received(example, tmp_path):
    config = SimulationConfig.from_json(f"testing_scripts/assets/{example}/simulation.json")
    run_multiprocess_simulation(config, None, ocel_out_path=tmp_path / "ocel.json")
    events = json.loads((tmp_path / "ocel.json").read_text())["events"]

    paired, misplaced = _receipts_after_sends(events)
    assert paired > 0 and misplaced == 0
    assert [event["time"] for event in events] == sorted(event["time"] for event in events)


def _relay(tmp_path, name, receives, sends):
    """A process whose only case starts at 09:00 by its message start event, taking receives (or a plain start event
    if None), and ends at once at a message end event sending sends (or a plain end event if None)."""
    folder = tmp_path / name
    folder.mkdir()
    messages = {"consume": [{"event_id": "Start", "type": receives}] if receives else [],
                "publish": [{"event_id": "End", "type": sends}] if sends else []}
    bpmn, json_path = _model(folder, {"Start": "startEvent:message" if receives else "startEvent",
                                      "End": "endEvent:message" if sends else "endEvent"},
                             [("flow", "Start", "End")], messages=messages)
    return ProcessSpec(name, str(bpmn), str(json_path), None if receives else 1)


def test_a_chain_at_one_moment_lists_each_message_as_sent_before_it_is_received(tmp_path):
    # at 09:00 Zeta sends Ask to Mid, which sends Tell to Alpha at once; by name, the file would list Alpha first
    specs = [_relay(tmp_path, "Zeta", None, "Ask"), _relay(tmp_path, "Mid", "Ask", "Tell"),
             _relay(tmp_path, "Alpha", "Tell", None)]
    config = SimulationConfig(one_organization(specs), START, 1)
    report = run_multiprocess_simulation(config, None, ocel_out_path=tmp_path / "ocel.json")
    events = json.loads((tmp_path / "ocel.json").read_text())["events"]

    ask, tell = [message.id for message in report.published]
    assert [(event["type"], event["time"][11:16], _attributes(event)["message"], _attributes(event)["message_id"])
            for event in events] == [("End", "09:00", "sent", ask), ("Start", "09:00", "received", ask),
                                     ("End", "09:00", "sent", tell), ("Start", "09:00", "received", tell)]


def _message(process, element, order, message, *ids):
    return MessageEvent(process, 0, element, element, START, order, message, ["Note"] * len(ids), list(ids))


def _row(activity):
    return {"case_id": "0", "activity": activity, "resource": "Clerk", "start_time": START, "enable_time": START,
            "end_time": START}


def _written(tmp_path, processes, rows, message_events):
    path = tmp_path / "ocel.json"
    write_ocel(path, processes, rows, {name: [row["activity"] for process, row in rows if process == name]
                                       for name in processes}, message_events)
    return [(event["type"], _attributes(event).get("lifecycle") or _attributes(event)["message"])
            for event in json.loads(path.read_text())["events"]]


def test_each_process_keeps_its_own_order_and_the_rest_keeps_the_order_by_name(tmp_path):
    # Alpha's task Tidy comes before its receipt in its own order; Beta's task waits for no message
    processes = {"Alpha": OcelProcess(row_orders=(1,), row_start_orders=(0,)),
                 "Beta": OcelProcess(row_orders=(1,), row_start_orders=(0,)), "Zeta": OcelProcess()}
    rows = [("Alpha", _row("Tidy")), ("Beta", _row("Count"))]
    events = [_message("Alpha", "Get", 2, "received", "m1"), _message("Zeta", "Give", 0, "sent", "m1")]

    assert _written(tmp_path, processes, rows, events) == [
        ("Tidy", "start"), ("Tidy", "complete"), ("Count", "start"), ("Count", "complete"), ("Give", "sent"),
        ("Get", "received")]


def test_a_receipt_comes_after_every_send_of_its_message_at_its_moment(tmp_path):
    # with fan_in, Alpha and Zeta each send a part of m1, which Mid takes
    processes = {"Alpha": OcelProcess(), "Mid": OcelProcess(), "Zeta": OcelProcess()}
    events = [_message("Alpha", "Give", 0, "sent", "m1"), _message("Mid", "Get", 0, "received", "m1"),
              _message("Zeta", "Give", 0, "sent", "m1")]

    assert _written(tmp_path, processes, [], events) == [("Give", "sent"), ("Give", "sent"), ("Get", "received")]


def test_a_receipt_waits_for_a_send_of_its_message_that_waits_itself(tmp_path):
    # Alpha's part of m1 comes after Alpha receives m0 from Zeta; Yank's part of m1 waits for nothing
    processes = {"Alpha": OcelProcess(), "Mid": OcelProcess(), "Yank": OcelProcess(), "Zeta": OcelProcess()}
    events = [_message("Alpha", "Get", 0, "received", "m0"), _message("Alpha", "Give", 1, "sent", "m1"),
              _message("Mid", "Take", 0, "received", "m1"), _message("Yank", "Hand", 0, "sent", "m1"),
              _message("Zeta", "Send", 0, "sent", "m0")]

    assert _written(tmp_path, processes, [], events) == [
        ("Hand", "sent"), ("Send", "sent"), ("Get", "received"), ("Give", "sent"), ("Take", "received")]


def test_a_receipt_before_its_send_in_the_engines_own_orders_stops_the_output(tmp_path):
    # Alpha receives m1 before it sends m2, and Zeta receives m2 before it sends m1
    processes = {"Alpha": OcelProcess(), "Zeta": OcelProcess()}
    events = [_message("Alpha", "Get", 0, "received", "m1"), _message("Alpha", "Give", 1, "sent", "m2"),
              _message("Zeta", "Get", 0, "received", "m2"), _message("Zeta", "Give", 1, "sent", "m1")]

    with pytest.raises(ValueError, match="The events of Alpha, Zeta at 2024-01-01T09:00:00.000000Z can't be ordered"):
        write_ocel(tmp_path / "ocel.json", processes, [], {}, events)
    assert not (tmp_path / "ocel.json").exists()
