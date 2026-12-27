"""
Joining the processes' own OCEL files on message_id (docs/orchestrator.md, "Joining the process OCEL files"): the
files alone are enough to find each message's two ends.
"""
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from prosimos.multiprocess.orchestrator.protocol import ORCHESTRATOR
from prosimos.multiprocess.runner.config import SimulationConfig
from prosimos.multiprocess.runner.run import run_multiprocess_simulation
from testing_scripts.multiprocess.examples.test_order_management import order_management_config

ROUTING, STOCK = (f"testing_scripts/assets/{name}/simulation.json" for name in ("order_routing", "stock_reservation"))


def _joined(folder):
    """The sending and the receiving ends in the process OCEL files in folder, one row per message id each, and the
    pairs they join into, as the docs show it; it reads nothing but those files."""
    ends = pd.DataFrame({"process": path.name.removesuffix(".ocel.json"), "activity": event["type"],
                         "time": event["time"],
                         **{attribute["name"]: attribute["value"] for attribute in event["attributes"]}}
                        for path in Path(folder).glob("*.ocel.json")
                        for event in json.loads(path.read_text())["events"])
    ends = ends[ends["message"].notna()]  # the message events: task events have no message attribute
    ends = ends.assign(message_id=ends["message_id"].str.split(",")).explode("message_id")
    sent, received = ends[ends["message"] == "sent"], ends[ends["message"] == "received"]
    return sent, received, sent.merge(received, on="message_id", suffixes=("_sent", "_received"))


def _pairs_in_the_report(report):
    """(message id, sending process, time, receiving process, time) of each sending and taking end with an event,
    from the run report's message records."""
    return Counter((record.message_id, publisher.process, publisher.at, claimer.process, claimer.at)
                   for record in report.message_records for publisher in record.publishers
                   for claimer in record.claimers if publisher.at is not None and claimer.at is not None)


def _as_counted(pairs):
    return Counter(zip(pairs["message_id"], pairs["process_sent"], pd.to_datetime(pairs["time_sent"]),
                       pairs["process_received"], pd.to_datetime(pairs["time_received"])))


@pytest.mark.parametrize("config", [lambda: order_management_config(100), lambda: SimulationConfig.from_json(ROUTING)],
                         ids=["order_management", "order_routing"])
def test_every_sent_message_has_its_receiver_in_the_other_process_s_file(tmp_path, config):
    report = run_multiprocess_simulation(config(), process_log_folder=tmp_path)
    sent, received, pairs = _joined(tmp_path)

    assert len(sent) and set(sent["message_id"]) == set(pairs["message_id"]) == set(received["message_id"])
    assert (pairs["message_type_sent"] == pairs["message_type_received"]).all()
    assert (pairs["process_sent"] != pairs["process_received"]).all()
    assert (pd.to_datetime(pairs["time_sent"]) <= pd.to_datetime(pairs["time_received"])).all()
    assert _as_counted(pairs) == _pairs_in_the_report(report)


def test_in_stock_reservation_only_the_orchestrator_s_replies_and_untaken_messages_have_one_end(tmp_path):
    report = run_multiprocess_simulation(SimulationConfig.from_json(STOCK), process_log_folder=tmp_path)
    sent, received, pairs = _joined(tmp_path)
    records = {record.message_id: record for record in report.message_records}

    both = {message_id for message_id, record in records.items()
            if any(end.at is not None for end in record.publishers)
            and any(end.at is not None for end in record.claimers)}
    assert set(pairs["message_id"]) == both
    assert _as_counted(pairs) == _pairs_in_the_report(report)
    only_received = set(received["message_id"]) - set(sent["message_id"])
    only_sent = set(sent["message_id"]) - set(received["message_id"])
    assert only_received and all([end.process for end in records[message_id].publishers] == [ORCHESTRATOR]
                                 for message_id in only_received)
    assert only_sent and all(not records[message_id].claimers for message_id in only_sent)
    assert both | only_received | only_sent == set(records)
