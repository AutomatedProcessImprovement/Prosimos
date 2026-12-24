"""
Starting fresh on a loop back (docs/messaging.md, "append" and "aggregate"): a case that reaches a catch event it
waited at before starts that event's appended lists and aggregated values over, as at its first wait; each is cleared
at that moment.
"""
import json
from datetime import datetime

import pytz

from prosimos.orchestration.config import ProcessSpec, SimulationConfig
from prosimos.orchestration.protocol import Message
from prosimos.orchestration.simulation import run_multiprocess_simulation
from testing_scripts.multiprocess.orchestrator_settings import one_organization
from testing_scripts.multiprocess.scripted_engine import ScriptedEngine

START = pytz.utc.localize(datetime(2024, 1, 1, 9))
ASSETS = "testing_scripts/assets/messaging"
# truck_rounds: a truck ready at 09:00 waits at Packages loaded, which collects every Package offered then, appends
# its object_id to package_ids and sums its weight into load; it delivers them (1 hour) and, after a load of 20 kg
# or more, comes back for more
WEIGHTS = {"P1": 10, "P2": 10, "P3": 10, "P4": 6, "P5": 6}
ROUND_1, ROUND_2 = ("P1", "P2", "P3"), ("P4", "P5")


def _run(tmp_path, rounds, settings=None, listed=("package_ids", "load")):
    """The listed attributes of the truck after a run in which Packing sends each round's packages, at once, at
    09:00 and at 11:00, as (name, value, time) with each attribute's last value at each moment, and the report.
    settings changes the truck's JSON settings."""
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
            Message("Package", {"object_id": package, "weight": WEIGHTS[package]}) for package in packages])
    spec = ProcessSpec("Trucks", f"{ASSETS}/truck_rounds.bpmn", str(json_path), 1)
    config = SimulationConfig(one_organization([spec]), START, 1, extra_processes=["Packing"])
    report = run_multiprocess_simulation(config, None, {"Packing": packing})
    [truck] = [case for name, case in report.objects if name == "Trucks"]
    last = {}
    for name, value, time in truck.attributes:
        if name in listed:
            last.pop((name, time), None)
            last[(name, time)] = value
    return [(name, value, time.strftime("%H:%M")) for (name, time), value in last.items()], report


def test_a_truck_back_at_its_catch_event_collects_from_zero_with_a_clearing_at_its_arrival(tmp_path):
    # round 1 loads 30 kg, so the truck comes back at 10:00; round 2 starts from nothing: 12 kg, and the truck is
    # done (with round 1's 30 kg still counted it would come back again and wait forever)
    values, report = _run(tmp_path, [ROUND_1, ROUND_2])

    assert values == [("package_ids", ["P1", "P2", "P3"], "09:00"), ("load", 30, "09:00"),
                      ("load", None, "10:00"), ("package_ids", None, "10:00"),
                      ("package_ids", ["P4", "P5"], "11:00"), ("load", 12, "11:00")]
    assert report.stalled == []


def test_an_aggregate_with_initial_starts_from_its_initial_again(tmp_path):
    # the truck weighs 5 kg empty: 35 kg in round 1, 17 in round 2
    def with_initial(settings):
        settings["messages"]["consume"][0]["aggregate"]["load"]["initial"] = 5

    values, report = _run(tmp_path, [ROUND_1, ROUND_2], with_initial, listed=("load",))

    assert values == [("load", 35, "09:00"), ("load", None, "10:00"), ("load", 17, "11:00")]
    assert report.stalled == []


def test_a_case_that_reaches_its_catch_event_once_is_unchanged(tmp_path):
    # round 1 loads 12 kg, and the truck is done after it
    values, report = _run(tmp_path, [ROUND_2])

    assert values == [("package_ids", ["P4", "P5"], "09:00"), ("load", 12, "09:00")]
    assert report.stalled == []
