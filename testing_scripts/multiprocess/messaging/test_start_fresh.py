"""
Starting fresh on a loop back (docs/messaging.md, "append" and "aggregate"): a case that reaches a catch event it
waited at before starts that event's appended lists and aggregated values over, as at its first wait. The tests read
the truck's values in the CSV log, at the task that follows each wait.
"""
import json
from datetime import datetime

import pandas as pd
import pytz

from prosimos.multiprocess.orchestrator.protocol import Message
from prosimos.multiprocess.organization.settings import ProcessSpec
from prosimos.multiprocess.runner.config import SimulationConfig
from prosimos.multiprocess.runner.run import run_multiprocess_simulation
from testing_scripts.multiprocess.orchestrator_settings import one_organization
from testing_scripts.multiprocess.scripted_engine import ScriptedEngine

START = pytz.utc.localize(datetime(2024, 1, 1, 9))
ASSETS = "testing_scripts/assets/messaging"
# truck_rounds: a truck ready at 09:00 waits at Packages loaded, which collects every Package offered then, appends
# its package to package_ids and sums its weight into load; it delivers them (1 hour) and, after a load of 20 kg
# or more, comes back for more
WEIGHTS = {"P1": 10, "P2": 10, "P3": 10, "P4": 6, "P5": 6}
ROUND_1, ROUND_2 = ("P1", "P2", "P3"), ("P4", "P5")


def _run(tmp_path, rounds, settings=None):
    """The truck's rounds after a run in which Packing sends each round's packages, at once, at 09:00 and at 11:00, as
    (when its Deliver starts, its load, its package_ids) from the CSV log, and the report. settings changes the
    truck's JSON settings."""
    json_path = f"{ASSETS}/truck_rounds.json"
    if settings is not None:
        with open(json_path) as file:
            content = json.load(file)
        settings(content)
        json_path = tmp_path / "truck_rounds.json"
        json_path.write_text(json.dumps(content))
    packing = ScriptedEngine("Packing")
    for hour, packages in zip((9, 11), rounds):
        packing.at(START.replace(hour=hour), lambda now, packages=packages: [
            Message("Package", {"package": package, "weight": WEIGHTS[package]}) for package in packages])
    spec = ProcessSpec("Trucks", f"{ASSETS}/truck_rounds.bpmn", str(json_path), 1)
    config = SimulationConfig(one_organization([spec]), START, 1, extra_processes=["Packing"])
    report = run_multiprocess_simulation(config, tmp_path / "log.csv", {"Packing": packing})
    rows = pd.read_csv(tmp_path / "log.csv", parse_dates=["start_time"])
    return [(row.start_time.strftime("%H:%M"), row.load, json.loads(row.package_ids))
            for row in rows.itertuples() if row.activity == "Deliver"], report


def test_a_truck_back_at_its_catch_event_collects_from_zero(tmp_path):
    # round 1 loads 30 kg, so the truck comes back at 10:00; round 2 starts from nothing: 12 kg, and the truck is
    # done (with round 1's 30 kg still counted it would come back again and wait forever)
    rounds, report = _run(tmp_path, [ROUND_1, ROUND_2])

    assert rounds == [("09:00", 30, ["P1", "P2", "P3"]), ("11:00", 12, ["P4", "P5"])]
    assert report.stalled == []


def test_an_aggregate_with_initial_starts_from_its_initial_again(tmp_path):
    # the truck weighs 5 kg empty: 35 kg in round 1, 17 in round 2
    def with_initial(settings):
        settings["messages"]["consume"][0]["aggregate"]["load"]["initial"] = 5

    rounds, report = _run(tmp_path, [ROUND_1, ROUND_2], with_initial)

    assert [(start, load) for start, load, _ in rounds] == [("09:00", 35), ("11:00", 17)]
    assert report.stalled == []


def test_a_case_that_reaches_its_catch_event_once_is_unchanged(tmp_path):
    # round 1 loads 12 kg, and the truck is done after it
    rounds, report = _run(tmp_path, [ROUND_2])

    assert rounds == [("09:00", 12, ["P4", "P5"])]
    assert report.stalled == []
