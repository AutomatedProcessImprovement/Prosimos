"""
An OCEL file per process: each organization's side writes its processes' own OCEL files into the folder of the
process logs, from its engines' own records only.
"""
import json
from collections import Counter

import pytest

from prosimos.multiprocess.organization import prosimos_engine
from prosimos.multiprocess.runner.run import run_multiprocess_simulation
from testing_scripts.multiprocess.examples.test_order_management import order_management_config

PROCESSES = ["Packaging", "Sales", "Warehouse"]


@pytest.fixture(scope="module")
def management_files(tmp_path_factory):
    """Order Management's run, its combined OCEL file, and each process's own."""
    folder = tmp_path_factory.mktemp("management")
    report = run_multiprocess_simulation(order_management_config(100), ocel_out_path=folder / "combined.json",
                                         process_log_folder=folder / "logs")
    files = {name: json.loads((folder / "logs" / f"{name}.ocel.json").read_text()) for name in PROCESSES}
    return report, json.loads((folder / "combined.json").read_text()), files


def _activities(engine_report):
    """The activities of a process's task and message events."""
    return ({row[engine_report.log_columns.index("activity")] for row in engine_report.log_rows}
            | {end.activity for end in [*engine_report.published, *engine_report.claimed]})


def test_packaging_s_file_has_none_of_the_warehouse_s_events(management_files):
    report, _, files = management_files
    packaging = _activities(report.engine_reports["Packaging"])
    warehouse = _activities(report.engine_reports["Warehouse"])

    written = {event["type"] for event in files["Packaging"]["events"]}
    assert written == packaging and not written & warehouse
    assert {attribute["value"].split("-")[0] for event in files["Packaging"]["events"]
            for attribute in event["attributes"] if attribute["name"] == "instance_id"} == {"Packaging"}


def test_an_item_s_weight_is_timed_at_the_claim_in_packaging_s_file_and_at_its_creation_in_the_warehouse_s(
        management_files):
    _, combined, files = management_files
    created = {obj["id"]: obj for obj in files["Warehouse"]["objects"] if obj["type"] == "item"}
    claimed = {}  # item -> the time of the first of Packaging's events linking it: the catch that took it
    for event in files["Packaging"]["events"]:
        for link in event["relationships"]:
            claimed.setdefault(link["objectId"], (event["time"], event["type"]))

    items = [obj for obj in files["Packaging"]["objects"] if obj["type"] == "item"]
    assert items
    for item in items:
        [weight] = [value for value in created[item["id"]]["attributes"] if value["name"] == "weight"]
        assert item["attributes"] == [{"name": "weight", "value": weight["value"], "time": claimed[item["id"]][0]}]
        assert claimed[item["id"]][1] == "items received" and weight["time"] < claimed[item["id"]][0]
    # the combined file has the Warehouse's object, as created
    assert all(obj == created[obj["id"]] for obj in combined["objects"] if obj["type"] == "item")


def test_the_writer_is_handed_only_its_engine_s_records(monkeypatch, tmp_path):
    handed = []
    real = prosimos_engine.write_process_ocel

    def recording(path, process, report, message_types, received_objects):
        handed.append((path, process, report, message_types, received_objects))
        real(path, process, report, message_types, received_objects)

    monkeypatch.setattr(prosimos_engine, "write_process_ocel", recording)
    report = run_multiprocess_simulation(order_management_config(20), process_log_folder=tmp_path)

    assert sorted(process for _, process, *_ in handed) == PROCESSES
    for path, process, engine_report, message_types, received_objects in handed:
        assert path == tmp_path / f"{process}.ocel.json"
        assert engine_report is report.engine_reports[process]
        assert set(message_types) == {end.message_id for end in [*engine_report.published, *engine_report.claimed]}
        assert {obj.id for obj in received_objects} <= {join.object_id for join in engine_report.joined_objects}


def test_every_link_points_to_an_object_in_the_same_file_written_once(management_files):
    _, _, files = management_files
    for name, written in files.items():
        objects = Counter(obj["id"] for obj in written["objects"])
        assert set(objects.values()) == {1}, name
        linked = {link["objectId"] for event in written["events"] for link in event["relationships"]}
        related = {link["objectId"] for obj in written["objects"] for link in obj["relationships"]}
        assert linked and linked | related <= set(objects), name


def test_together_the_files_hold_exactly_the_combined_file_s_events_apart_from_their_ids(management_files):
    _, combined, files = management_files

    def without_id(event):
        return json.dumps({key: value for key, value in event.items() if key != "id"}, sort_keys=True)

    from_files = Counter(without_id(event) for written in files.values() for event in written["events"])
    assert from_files == Counter(without_id(event) for event in combined["events"])
    assert sum(from_files.values()) == len(combined["events"]) > 0
