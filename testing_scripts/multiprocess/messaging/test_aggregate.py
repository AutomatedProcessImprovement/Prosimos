"""
aggregate (docs/messaging.md): a consume entry's aggregate writes a function (sum, count, min or max) over the
messages claimed into the case, updated at every claim.
"""
import json

import pandas as pd
import pytest

from prosimos.exceptions import InvalidSimScenarioException
from prosimos.multiprocess.messaging.parser.reading import declared_attributes
from prosimos.multiprocess.orchestrator.protocol import Message
from prosimos.multiprocess.organization.prosimos_engine import ProsimosEngine
from prosimos.multiprocess.organization.settings import ProcessSpec
from prosimos.multiprocess.runner.config import SimulationConfig
from prosimos.multiprocess.runner.run import run_multiprocess_simulation
from testing_scripts.multiprocess.messaging.claimed_values import claimed_values, history
from testing_scripts.multiprocess.messaging.test_append import collect_order
from testing_scripts.multiprocess.messaging.test_fan_out_over_list import PACKAGES, PACKAGES_JSON, START, at
from testing_scripts.multiprocess.orchestrator_settings import one_organization
from testing_scripts.multiprocess.scripted_engine import ScriptedEngine


def settings_with(tmp_path, aggregate, change=lambda settings: None):
    """Packages (started by an ItemPicked, collecting 2 more) with aggregate on both of its consume entries."""
    with open(PACKAGES_JSON) as file:
        settings = json.load(file)
    for entry in settings["messages"]["consume"]:
        entry["aggregate"] = aggregate
    change(settings)
    path = tmp_path / "packages.json"
    path.write_text(json.dumps(settings))
    return str(path)


def aggregate_items(tmp_path, sent, aggregate):
    """A package sent an ItemPicked with each of sent's attributes by a Picking engine at 09:00, 09:10, ...; the
    report, the CSV log, and the package's values after each claim (see claimed_values)."""
    picking = ScriptedEngine("Picking")
    for minutes, attributes in zip(range(0, 60, 10), sent):
        picking.publish_at(at(f"09:{minutes:02}"), "ItemPicked", **attributes)
    spec = ProcessSpec("Packages", PACKAGES, settings_with(tmp_path, aggregate))
    config = SimulationConfig(one_organization([spec]),
                              START, 1, extra_processes=["Picking"])
    with claimed_values("Packages") as claims:
        report = run_multiprocess_simulation(config, tmp_path / "log.csv", {"Picking": picking},
                                             ocel_out_path=tmp_path / "log.json")
    return report, pd.read_csv(tmp_path / "log.csv"), claims


WEIGHTS = [{"weight": 0.8}, {"weight": 2.1}, {"weight": 1.2}]


def test_a_package_of_items_weighing_1_2_0_8_and_2_1_weighs_4_1(tmp_path):
    _, _, claims = aggregate_items(tmp_path, WEIGHTS, {"weight": {"sum": "weight"}})

    # at every claim, the first at the start event. The sum is rounded once, at the end: added one by one,
    # 0.8 + 2.1 + 1.2 is 4.1000000000000005 (0.8 + 2.1 is 2.9000000000000004 either way)
    assert history(claims, "weight") == [(0.8, "09:00"), (pytest.approx(2.9), "09:10"), (4.1, "09:20")]


@pytest.mark.parametrize("function, values", [
    ("count", [1, 2, 3]),
    ("min", [0.8, 0.8, 0.8]),
    ("max", [0.8, 2.1, 2.1]),
])
def test_count_min_and_max(tmp_path, function, values):
    _, _, claims = aggregate_items(tmp_path, WEIGHTS, {"result": {function: "weight"}})

    assert history(claims, "result") == list(zip(values, ["09:00", "09:10", "09:20"]))


def test_a_sum_of_whole_numbers_is_a_whole_number(tmp_path):
    _, _, claims = aggregate_items(tmp_path, [{"weight": 1}, {"weight": 2}, {"weight": 3}],
                                   {"weight": {"sum": "weight"}})

    assert [type(value) for value, _ in history(claims, "weight")] == [int, int, int]
    assert history(claims, "weight")[-1] == (6, "09:20")


def test_a_sum_or_count_starts_at_0_and_a_min_or_max_has_no_value_before_the_first_message(tmp_path):
    def collecting_only(settings):
        del settings["messages"]["consume"][0]["aggregate"]

    engine = ProsimosEngine(ProcessSpec("Packages", PACKAGES, settings_with(
        tmp_path, {"total": {"sum": "weight"}, "items": {"count": "weight"}, "lightest": {"min": "weight"}},
        collecting_only)), START, seed=1)
    engine.deliver(Message("ItemPicked", {"weight": 0.8}, source="Picking"), START)

    values = engine._env.sim_setup.bpmn_graph.all_attributes[0]
    assert (values["total"], values["items"], "lightest" in values) == (0, 0, False)


def test_a_planned_case_starts_with_a_sum_of_0_too(tmp_path):
    # an order created by its arrival schedule at 09:00, collecting 3 ItemReady at Catch_Items from 09:10
    def aggregating(settings):
        settings["messages"]["consume"][0]["aggregate"] = {"weight": {"sum": "weight"}}

    _, log, claims = collect_order(tmp_path, WEIGHTS, aggregating)

    # 0 at Pick, which ends before the first item comes
    assert log.set_index("activity")["weight"]["Pick"] == 0
    assert history(claims, "weight") == [(0.8, "09:20"), (pytest.approx(2.9), "09:30"), (4.1, "09:40")]


@pytest.mark.parametrize("function", ["sum", "count"])
def test_a_message_without_the_attribute_is_skipped_with_one_warning_per_event_and_attribute(tmp_path, function):
    report, _, claims = aggregate_items(tmp_path, [{"weight": 0.8}, {}, {}], {"result": {function: "weight"}})

    assert [value for value, _ in history(claims, "result")] == [{"sum": 0.8, "count": 1}[function]] * 3
    assert [warning for _, warning in report.engine_warnings if "aggregate" in warning] == [
        "ItemPicked message accepted at Catch_More_Items has no weight to aggregate into result; result is left "
        "unchanged"]


def test_a_value_that_is_not_a_number_is_skipped_with_one_warning_except_for_count(tmp_path):
    sent = [{"weight": 0.8}, {"weight": True}, {"weight": "light"}]

    report, _, claims = aggregate_items(tmp_path, sent, {"total": {"sum": "weight"}, "items": {"count": "weight"}})

    assert (history(claims, "total")[-1][0], history(claims, "items")[-1][0]) == (0.8, 3)
    assert [warning for _, warning in report.engine_warnings if "number" in warning] == [
        "ItemPicked message accepted at Catch_More_Items has weight True, which isn't a number to sum into total; "
        "total is left unchanged"]


# load errors

def rejected(tmp_path, aggregate, message, change=lambda settings: None):
    with pytest.raises(InvalidSimScenarioException, match=message):
        ProsimosEngine(ProcessSpec("Packages", PACKAGES, settings_with(tmp_path, aggregate, change)), START, seed=1)


@pytest.mark.parametrize("aggregate, message", [
    (["weight"], r"'aggregate' must map case attribute names to \{<function>: <message attribute>\}"),
    ({"weight": "weight"}, r"'aggregate' must map case attribute names to"),
    ({"weight": {"avg": "weight"}}, r"\.aggregate\.weight: unknown key 'avg'; allowed: count, initial, max, min, sum"),
    ({"weight": {}}, r"aggregate 'weight' must be one function and a message attribute"),
    ({"weight": {"sum": "weight", "max": "weight"}}, r"aggregate 'weight' must be one function and a message attribute"),
    ({"weight": {"sum": 3}}, r"aggregate 'weight' must be one function and a message attribute"),
])
def test_a_malformed_aggregate_is_rejected(tmp_path, aggregate, message):
    rejected(tmp_path, aggregate, r"messages.consume\[0\](: )?" + message)


@pytest.mark.parametrize("key", ["copy", "append"])
def test_the_same_attribute_in_copy_or_append_and_aggregate_of_one_entry_is_rejected(tmp_path, key):
    def both(settings):
        settings["messages"]["consume"][0].pop("append")
        settings["messages"]["consume"][0][key] = {"weight": "weight"}

    rejected(tmp_path, {"weight": {"sum": "weight"}},
             rf"messages.consume\[0\]: 'weight' is in both {key} and aggregate", both)


def test_aggregating_into_an_attribute_declared_in_object_attributes_is_rejected(tmp_path):
    def drawn(settings):
        settings["case_attributes"] = [{"name": "weight", "type": "continuous",
                                        "values": {"distribution_name": "fix", "distribution_params": [{"value": 1}]}}]

    rejected(tmp_path, {"weight": {"sum": "weight"}},
             r"messages.consume\[0\]: aggregate writes 'weight', which case_attributes declares", drawn)


def test_aggregating_into_an_attribute_another_entry_appends_to_is_rejected(tmp_path):
    def other(settings):
        del settings["messages"]["consume"][0]["aggregate"], settings["messages"]["consume"][1]["append"]

    rejected(tmp_path, {"item_ids": {"count": "item"}},
             r"messages.consume\[1\]: aggregate writes 'item_ids', which messages.consume\[0\] appends to", other)


def test_two_entries_aggregating_into_one_attribute_with_different_functions_are_rejected(tmp_path):
    def different(settings):
        settings["messages"]["consume"][1]["aggregate"] = {"weight": {"max": "weight"}}

    rejected(tmp_path, {"weight": {"sum": "weight"}},
             r"messages.consume\[1\]: aggregate writes 'weight' with max, but messages.consume\[0\] with sum",
             different)


def test_an_aggregated_attribute_counts_as_declared_so_messages_can_publish_it():
    assert "weight" in declared_attributes({"messages": {"consume": [{"aggregate": {"weight": {"sum": "weight"}}}]}})
