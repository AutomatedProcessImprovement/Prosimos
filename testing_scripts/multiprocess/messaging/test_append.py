"""
append (docs/messaging.md): a consume entry's append adds the value of every message it claims to a list in the
case, which starts empty, where copy would overwrite it.
"""
import json
from pathlib import Path

import pandas as pd
import pytest

from prosimos.exceptions import InvalidSimScenarioException
from prosimos.multiprocess.messaging.parser.reading import declared_attributes
from prosimos.multiprocess.runner.config import SimulationConfig
from prosimos.multiprocess.organization.settings import ProcessSpec
from prosimos.multiprocess.organization.prosimos_engine import ProsimosEngine
from prosimos.multiprocess.orchestrator.protocol import Message, Verdict
from prosimos.multiprocess.runner.run import run_multiprocess_simulation
from testing_scripts.multiprocess.examples.test_order_management import package_items
from testing_scripts.multiprocess.messaging.object_helpers import management_settings
from testing_scripts.multiprocess.messaging.test_collect import ORDERS, START, at, settings_with
from testing_scripts.multiprocess.messaging.claimed_values import claimed_values, history
from testing_scripts.multiprocess.messaging.test_fan_out_over_list import PACKAGES, PACKAGES_JSON
from testing_scripts.multiprocess.orchestrator_settings import one_organization, read_configuration, write_configuration
from testing_scripts.multiprocess.scripted_engine import ScriptedEngine


def _appending(settings):
    settings["messages"]["consume"][0]["append"] = {"item_ids": "item_id"}


def collect_order(tmp_path, sent, change=_appending):
    """An order collecting an ItemReady with each of sent's attributes, sent at 09:20, 09:30, ...; the report, the CSV
    log, and the order's values after each claim (see claimed_values)."""
    def collect(settings):
        # Only one order, so every ItemReady is for it.
        del settings["messages"]["consume"][0]["condition"]
        change(settings)

    picking = ScriptedEngine("Picking")
    for minutes, attributes in zip(range(20, 60, 10), sent):
        picking.publish_at(at(f"09:{minutes}"), "ItemReady", **attributes)
    spec = ProcessSpec("Orders", ORDERS, settings_with(tmp_path, collect), 1)
    config = SimulationConfig(one_organization([spec]), START, 1, extra_processes=["Picking"])
    with claimed_values("Orders") as claims:
        report = run_multiprocess_simulation(config, tmp_path / "log.csv", {"Picking": picking})
    return report, pd.read_csv(tmp_path / "log.csv"), claims


def test_a_case_that_collects_3_items_ends_with_exactly_their_ids_in_claim_order(tmp_path):
    _, _, claims = collect_order(tmp_path, [{"item_id": "i17"}, {"item_id": "i23"}, {"item_id": "i12"}])

    # one value per claim; copy, beside it, keeps only the last
    assert history(claims, "item_ids") == [
        (["i17"], "09:20"), (["i17", "i23"], "09:30"), (["i17", "i23", "i12"], "09:40")]
    assert history(claims, "last_item")[-1] == ("i12", "09:40")


def test_the_list_is_a_column_of_the_csv_log(tmp_path):
    _, log, _ = collect_order(tmp_path, [{"item_id": "i17"}, {"item_id": "i23"}, {"item_id": "i12"}])

    rows = log.set_index("activity")["item_ids"]

    # as JSON text; Pick ran before any item came, Pack after the third
    assert rows["Pick"] == "[]" and rows["Pack"] == '["i17", "i23", "i12"]'


def test_a_message_without_the_attribute_adds_nothing_and_warns_once_per_event_and_attribute(tmp_path):
    report, _, claims = collect_order(tmp_path, [{"item_id": "i17"}, {}, {}])

    assert [value for value, _ in history(claims, "item_ids")] == [["i17"]] * 3
    assert [(process, warning) for process, warning in report.engine_warnings if "append" in warning] == [
        ("Orders", "ItemReady message accepted at Catch_Items has no item_id to append to item_ids; nothing is added "
                   "to item_ids")]


def test_a_start_event_appends_the_message_that_starts_the_case():
    # a package, started by its first item, collecting 2 more
    engine = ProsimosEngine(ProcessSpec("Packages", PACKAGES, PACKAGES_JSON), START, seed=1)

    warehouse = ScriptedEngine("Warehouse")
    items = [warehouse.create("item", n) for n in (5, 6, 7)]
    lists = []  # the package's list after each claim
    for minutes, item in zip((0, 20, 30), items):
        now = at(f"09:{minutes:02}")
        while engine.next_event_time() is not None and engine.next_event_time() <= now:
            engine.step()
        assert engine.deliver(Message("ItemPicked", {"item": item}, source="Warehouse"), now) is Verdict.CLAIMED
        lists.append(list(engine._env.sim_setup.bpmn_graph.all_attributes[0]["item_ids"]))

    assert lists == [items[:1], items[:2], items]


def test_every_order_management_package_lists_the_items_it_took_in_claim_order(tmp_path):
    top, organizations = read_configuration(management_settings(tmp_path))
    sales, _, packaging = organizations["Shop"]["processes"]
    sales["arrivals"] = packaging["arrivals"] = 100
    settings = json.loads(Path(packaging["json_path"]).read_text())
    settings["messages"]["consume"][0]["append"] = {"item_ids": "item"}
    (tmp_path / "packaging.json").write_text(json.dumps(settings))
    packaging["json_path"] = str(tmp_path / "packaging.json")
    path = write_configuration(tmp_path, organizations, **top)
    report = run_multiprocess_simulation(SimulationConfig.from_json(path), tmp_path / "log.csv")

    rows = pd.read_csv(tmp_path / "log.csv")
    # each package's list at its last task
    packages = {case: json.loads(items) for case, items in
                rows[rows["process"] == "Packaging"].groupby("case_id")["item_ids"].last().items()}

    took = package_items(report)
    assert len(took) > 30
    assert {package: items for package, items in packages.items() if items} == took


# load errors

def _rejected(tmp_path, change, message):
    with pytest.raises(InvalidSimScenarioException, match=message):
        ProsimosEngine(ProcessSpec("Orders", ORDERS, settings_with(tmp_path, change), 1), START, seed=1)


def test_the_same_attribute_in_copy_and_append_of_one_entry_is_rejected(tmp_path):
    def both(settings):
        settings["messages"]["consume"][0]["append"] = {"last_item": "item_id"}

    _rejected(tmp_path, both, r"messages.consume\[0\]: 'last_item' is in both copy and append")


def test_appending_to_an_attribute_declared_in_object_attributes_is_rejected(tmp_path):
    def drawn(settings):
        settings["messages"]["consume"][0]["append"] = {"items": "item_id"}

    _rejected(tmp_path, drawn, r"messages.consume\[0\]: append adds to 'items', which case_attributes declares")


def test_appending_to_an_attribute_another_entry_copies_into_is_rejected(tmp_path):
    with open(PACKAGES_JSON) as file:
        settings = json.load(file)
    settings["messages"]["consume"][0]["copy"] = {"item_ids": "item"}
    del settings["messages"]["consume"][0]["append"]
    (tmp_path / "packages.json").write_text(json.dumps(settings))

    with pytest.raises(InvalidSimScenarioException, match=r"messages.consume\[1\]: append adds to 'item_ids', which "
                                                          r"messages.consume\[0\] copies into"):
        ProsimosEngine(ProcessSpec("Packages", PACKAGES, str(tmp_path / "packages.json")), START)


@pytest.mark.parametrize("append, message", [
    (["item_ids"], "'append' must map case attribute names to message attribute names"),
    ({"item_ids": 3}, "'append' must map case attribute names to message attribute names"),
])
def test_a_malformed_append_is_rejected(tmp_path, append, message):
    def malformed(settings):
        settings["messages"]["consume"][0]["append"] = append

    _rejected(tmp_path, malformed, message)


def test_an_appended_attribute_counts_as_declared_so_messages_can_publish_it():
    assert "item_ids" in declared_attributes({"messages": {"consume": [{"append": {"item_ids": "item"}}]}})
