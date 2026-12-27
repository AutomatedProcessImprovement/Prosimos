"""
Object-to-object links made when an object joins a case (docs/orchestrator.md, "Objects"): each o2o line of its type
links it to every object of the target type the case holds then, reverse from that object to it; an object created
from an entry of the target type's list links only to its own entry; a link is made once.
"""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from prosimos.multiprocess.orchestrator.protocol import Message
from prosimos.multiprocess.organization.catalogue.picks import drawn_catalogues, picks_of
from prosimos.multiprocess.organization.catalogue.timetable import Timetable
from prosimos.multiprocess.organization.prosimos_engine import ProsimosEngine
from prosimos.multiprocess.organization.settings import ProcessSpec
from prosimos.multiprocess.runner.config import SimulationConfig
from prosimos.multiprocess.runner.run import run_engines
from testing_scripts.multiprocess.orchestrator_settings import settings_of, write_configuration
from testing_scripts.multiprocess.scripted_engine import ScriptedEngine, scripted_id

ITEM_A = scripted_id("item", "a")
ITEM_B = scripted_id("item", "b")
ITEM_C = scripted_id("item", "c")
ORDER_1 = scripted_id("order", "1")

START = datetime(2024, 1, 1, 9, tzinfo=timezone.utc)
ASSETS = "testing_scripts/assets/messaging"
QUOTES = Path("testing_scripts/assets/quotes")
# orders_and_items: an order is picked (Pick, 09:00-09:10), then collects 3 ItemReady for it at Catch_Items
# picked_items: an ItemOrdered starts an item case at Start_Item, then Pick_Item


def _orders(tmp_path, objects):
    """The engine of one order, whose Catch_Items entry receives items, run with three ItemReady at 09:20, 09:30 and
    09:40, with items item-a, item-b and item-c."""
    with open(f"{ASSETS}/orders_and_items.json") as file:
        settings = json.load(file)
    del settings["messages"]["consume"][0]["condition"]
    settings["messages"]["consume"][0]["objects"] = ["item"]
    settings["objects"] = objects
    path = tmp_path / "orders.json"
    path.write_text(json.dumps(settings))
    orders = ProsimosEngine(ProcessSpec("Orders", f"{ASSETS}/orders_and_items.bpmn", str(path), 1), START, seed=1)
    picking = ScriptedEngine("Picking")
    for minute, item in ((20, ITEM_A), (30, ITEM_B), (40, ITEM_C)):
        picking.publish_at(START + timedelta(minutes=minute), "ItemReady", item=item)
    run_engines({"Orders": orders, "Picking": picking}, None, 1)
    return orders


def _values(engine):
    return engine._env.sim_setup.bpmn_graph.all_attributes[0]


def test_a_received_object_links_the_case_s_package_to_it_with_reverse(tmp_path):
    # the package is created at Pick, before the items arrive
    orders = _orders(tmp_path, {"package": {"created_by": "Pick", "single": True},
                                "item": {"o2o": {"package": {"qualifier": "contains", "reverse": True}}}})

    package = _values(orders)["package"]
    assert orders._env.o2o_links == [(package, item, "contains") for item in (ITEM_A, ITEM_B, ITEM_C)]


def test_without_reverse_the_link_goes_from_the_joining_object(tmp_path):
    orders = _orders(tmp_path, {"package": {"created_by": "Pick", "single": True},
                                "item": {"o2o": {"package": {"qualifier": "packed in"}}}})

    package = _values(orders)["package"]
    assert orders._env.o2o_links == [(item, package, "packed in") for item in (ITEM_A, ITEM_B, ITEM_C)]


def test_an_object_links_only_what_the_case_holds_when_it_joins(tmp_path):
    # the package is created before any item arrives, so its own line links nothing
    orders = _orders(tmp_path, {"package": {"created_by": "Pick", "single": True,
                                            "o2o": {"item": {"qualifier": "contains"}}}, "item": {}})

    assert orders._env.o2o_links == []


def test_objects_created_at_one_element_see_each_other_whatever_the_declaration_order(tmp_path):
    # the order is created first, and still links the lines created after it at the same element
    objects = {"order": {"created_by": "Pick", "single": True, "o2o": {"line": {"qualifier": "contains"}}},
               "line": {"created_by": "Pick", "quantity": 2}, "item": {}}
    orders = _orders(tmp_path, objects)

    values = _values(orders)
    assert orders._env.o2o_links == [(values["order"], line, "contains") for line in values["line"]]


def test_a_link_declared_on_both_sides_is_made_once(tmp_path):
    objects = {"order": {"created_by": "Pick", "single": True, "o2o": {"line": {"qualifier": "contains"}}},
               "line": {"created_by": "Pick", "quantity": 2,
                        "o2o": {"order": {"qualifier": "contains", "reverse": True}}},
               "item": {}}
    orders = _orders(tmp_path, objects)

    values = _values(orders)
    assert orders._env.o2o_links == [(values["order"], line, "contains") for line in values["line"]]


def test_a_type_linking_its_own_type_links_each_object_to_the_others_only(tmp_path):
    lines = {"created_by": "Pick", "quantity": 2, "o2o": {"line": {"qualifier": "next to"}}}
    orders = _orders(tmp_path, {"line": lines, "item": {}})

    first, second = _values(orders)["line"]
    assert orders._env.o2o_links == [(first, second, "next to"), (second, first, "next to")]


def test_picked_objects_link_at_the_case_s_start(tmp_path):
    # each case picks a customer, then a product, which links the customer
    settings = json.loads((QUOTES / "rework_loop_limited.json").read_text())
    settings["objects"] = {"customer": {"single": True},
                           "product": {"single": True, "o2o": {"customer": {"qualifier": "bought by"}}}}
    # the process's settings; shop.json is the organization's file
    (tmp_path / "shop_process.json").write_text(json.dumps(settings))
    picks = [{"catalogue": "customer", "pick": "uniform"}, {"catalogue": "product", "pick": "uniform"}]
    process = {"name": "Shop", "bpmn_path": str((QUOTES / "rework_loop.bpmn").resolve()),
               "json_path": "shop_process.json", "arrivals": 2, "references": picks}
    shop = {"catalogues": {"customer": [{"id": "c1"}], "product": [{"id": "p1"}]}, "processes": [process]}
    path = write_configuration(tmp_path, {"Shop": shop}, start_time="2024-01-01T09:00:00+00:00", seed=1)
    config = SimulationConfig.from_json(path)
    organization = settings_of(config)[0]
    [spec] = organization.processes
    drawn = drawn_catalogues(organization, config.seed)
    timetable = Timetable(organization.catalogue_changes, config.start_datetime, config.seed)
    shop = ProsimosEngine(spec, config.start_datetime, seed=config.seed,
                          picks=tuple(picks_of(spec, config.seed, drawn, timetable, organization.name)),
                          organization=organization,
                          catalogues=drawn, timetable=timetable)
    while shop.next_event_time() is not None:
        shop.step()

    # the second case's picks make the same link, which is made once
    assert shop._env.o2o_links == [("Shop-product-p1", "Shop-customer-c1", "bought by")]


def test_an_object_created_from_a_list_entry_links_only_to_its_own_entry(tmp_path):
    with open(f"{ASSETS}/picked_items.json") as file:
        settings = json.load(file)
    settings["messages"]["publish"] = []
    settings["messages"]["consume"][0]["objects"] = ["product"]
    settings["objects"] = {
        "product": {},
        "item": {"created_by": "Pick_Item", "quantity": {"list": "product", "as": "kind"},
                 "o2o": {"product": {"qualifier": "is a"}}},
        "label": {"created_by": "Pick_Item", "single": True, "o2o": {"product": {"qualifier": "names"}}}}
    path = tmp_path / "warehouse.json"
    path.write_text(json.dumps(settings))
    warehouse = ProsimosEngine(ProcessSpec("Warehouse", f"{ASSETS}/picked_items.bpmn", str(path)), START, seed=1)
    warehouse.deliver(Message("ItemOrdered", {"order": ORDER_1, "index": 1, "items": 1,
                                              "product": ["p1", "p2"]}, "m1", "Sales"), START)
    while warehouse.next_event_time() is not None:
        warehouse.step()

    values = _values(warehouse)
    first, second = values["item"]
    # the label, created from no list, links every product the case holds
    assert warehouse._env.o2o_links == [(first, "p1", "is a"), (second, "p2", "is a"),
                                        (values["label"], "p1", "names"), (values["label"], "p2", "names")]
