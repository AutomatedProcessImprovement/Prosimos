"""
initial (docs/messaging.md, "aggregate", and docs/catalogue.md, "With"): a number already in the pile before any
value, which a sum, count, min or max works over together with the claimed messages (aggregate) or the picked
objects (with).
"""
import json

import pytest

from prosimos.multiprocess.organization.catalogue.picks import Brought
from prosimos.multiprocess.runner.config import SimulationConfig
from prosimos.multiprocess.organization.settings import ProcessSpec
from prosimos.multiprocess.organization.prosimos_engine import ProsimosEngine
from prosimos.multiprocess.orchestrator.protocol import Message
from prosimos.multiprocess.runner.run import run_multiprocess_simulation
from testing_scripts.multiprocess.examples.test_order_management import _products
from testing_scripts.multiprocess.messaging.object_helpers import management_settings
from testing_scripts.multiprocess.messaging.claimed_values import history
from testing_scripts.multiprocess.messaging.test_aggregate import WEIGHTS, aggregate_items, rejected, settings_with
from testing_scripts.multiprocess.messaging.test_fan_out_over_list import PACKAGES, START
from testing_scripts.multiprocess.orchestrator_settings import (read_configuration, set_up_organizations,
                                                                write_configuration)

# the examples of docs/catalogue.md: initial 5, over the values 476 and 99.99, and over none
OVER_TWO = {"sum": 580.99, "count": 7, "min": 5, "max": 476}


class _Picked:
    """A pick that picked these ids for the latest case."""

    def __init__(self, last):
        self.last = last


# with

@pytest.mark.parametrize("function, expected", OVER_TWO.items())
def test_with_works_over_initial_and_the_picked_objects(function, expected):
    brought = Brought("price", _Picked(["iPad", "Echo"]), {"iPad": 476, "Echo": 99.99}, function, 5)

    assert brought.get_next_value() == pytest.approx(expected)


@pytest.mark.parametrize("function", ["sum", "count", "min", "max"])
def test_with_over_no_objects_gives_initial(function):
    assert Brought("price", _Picked([]), {"iPad": 476}, function, 5).get_next_value() == 5


def test_with_works_over_initial_and_a_single_pick():
    brought = Brought("price", _Picked("iPad"), {"iPad": 476}, "sum", 5)

    assert brought.get_next_value() == 481


def test_without_initial_with_stays_as_before():
    assert [Brought("price", _Picked([]), {}, function).get_next_value()
            for function in ("sum", "count", "min", "max")] == [0, 0, None, None]


def _shop(tmp_path, price):
    top, organizations = read_configuration(management_settings(tmp_path))
    shop = organizations["Shop"]
    del shop["catalogue_changes"]
    sales, _, packaging = shop["processes"]
    sales["arrivals"] = packaging["arrivals"] = 100
    sales["references"][1]["with"] = {"price": price}
    return SimulationConfig.from_json(write_configuration(tmp_path, organizations, **top))


def test_every_order_costs_its_products_prices_plus_a_fee(tmp_path):
    shop = _shop(tmp_path, {"sum": "price", "initial": 5.0})
    report = run_multiprocess_simulation(shop, tmp_path / "log.csv", ocel_out_path=tmp_path / "log.json")
    objects = json.loads((tmp_path / "log.json").read_text())["objects"]
    prices = {obj["id"]: next(attr["value"] for attr in obj["attributes"] if attr["name"] == "price")
              for obj in objects if obj["type"] in ("product", "order")}
    products = _products(report)
    orders = [obj["id"] for obj in objects if obj["type"] == "order"]
    assert len(orders) == 100
    for order in orders:
        assert prices[order] == pytest.approx(5.0 + sum(prices[product] for product in products[order]))


SALES = r"processes\[0\].references\[1\]"


@pytest.mark.parametrize("initial", ["5", True, None])
def test_with_an_initial_that_isnt_a_number_is_rejected(tmp_path, initial):
    with pytest.raises(ValueError, match=rf"{SALES} with 'price' initial must be a number, got {initial!r}"):
        set_up_organizations(_shop(tmp_path, {"sum": "price", "initial": initial}))


def test_initial_on_a_plain_copy_is_rejected(tmp_path):
    with pytest.raises(ValueError, match=rf"{SALES} with 'price' has initial but no function; initial is the first "
                                         r"value a sum, count, min or max works over, and a plain copy has none"):
        set_up_organizations(_shop(tmp_path, {"initial": 5}))


# aggregate: a package collects items weighing 0.8, 2.1 and 1.2, the first starting it

@pytest.mark.parametrize("function, values", [
    ("sum", [5.8, 7.9, 9.1]),
    ("count", [6, 7, 8]),
    ("min", [0.8, 0.8, 0.8]),  # initial takes part, as a ceiling
    ("max", [5, 5, 5]),  # and as a floor
])
def test_aggregate_works_over_initial_and_the_claimed_messages(tmp_path, function, values):
    _, _, claims = aggregate_items(tmp_path, WEIGHTS, {"result": {function: "weight", "initial": 5}})

    assert history(claims, "result") == [(pytest.approx(value), at) for value, at in
                                         zip(values, ["09:00", "09:10", "09:20"])]


@pytest.mark.parametrize("function", ["sum", "count", "min", "max"])
def test_aggregate_starts_with_initial_before_the_first_message(tmp_path, function):
    def collecting_only(settings):
        del settings["messages"]["consume"][0]["aggregate"]

    engine = ProsimosEngine(ProcessSpec("Packages", PACKAGES, settings_with(
        tmp_path, {"result": {function: "weight", "initial": 5}}, collecting_only)), START, seed=1)
    engine.deliver(Message("ItemPicked", {"weight": 0.8}, source="Picking"), START)

    assert engine._env.sim_setup.bpmn_graph.all_attributes[0]["result"] == 5


@pytest.mark.parametrize("initial", ["5", True, None])
def test_an_aggregate_initial_that_isnt_a_number_is_rejected(tmp_path, initial):
    rejected(tmp_path, {"weight": {"sum": "weight", "initial": initial}},
             rf"messages.consume\[0\]: aggregate 'weight' initial must be a number, got {initial!r}")


def test_an_aggregate_with_initial_but_no_function_is_rejected(tmp_path):
    rejected(tmp_path, {"weight": {"initial": 5}},
             r"messages.consume\[0\]: aggregate 'weight' must be one function and a message attribute")


def test_two_entries_aggregating_into_one_attribute_with_different_initials_are_rejected(tmp_path):
    def different(settings):
        settings["messages"]["consume"][1]["aggregate"] = {"weight": {"sum": "weight", "initial": 1}}

    rejected(tmp_path, {"weight": {"sum": "weight"}},
             r"messages.consume\[1\]: aggregate writes 'weight' with initial 1, but messages.consume\[0\] with "
             r"initial None: an attribute starts from one value", different)
