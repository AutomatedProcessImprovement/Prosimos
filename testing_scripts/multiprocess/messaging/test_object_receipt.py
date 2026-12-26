"""
Received objects join the case's lists (docs/orchestrator.md): a claimed message's values named in its consume
entry's objects are ids of objects of those types, and join the case at the claim, as created objects do at their
creation; every join is recorded.
"""
import json
from datetime import datetime, timedelta, timezone

import pytest

from prosimos.multiprocess.messaging.engine.objects import ObjectJoin
from prosimos.multiprocess.orchestrator.protocol import Message
from prosimos.multiprocess.organization.prosimos_engine import ProsimosEngine
from prosimos.multiprocess.organization.settings import ProcessSpec
from prosimos.multiprocess.runner.run import run_engines
from testing_scripts.multiprocess.scripted_engine import ScriptedEngine, scripted_id

BOX_1 = scripted_id("box", "1")
BOX_2 = scripted_id("box", "2")
ITEM_A = scripted_id("item", "a")
ITEM_B = scripted_id("item", "b")
ITEM_C = scripted_id("item", "c")
ORDER_7 = scripted_id("order", "7")

START = datetime(2024, 1, 1, 9, tzinfo=timezone.utc)
ASSETS = "testing_scripts/assets/messaging"
# orders_and_items: an order is picked (09:00-09:10), then collects 3 ItemReady for it at Catch_Items, and is packed


def at(minute):
    return START + timedelta(minutes=minute)


def _orders(tmp_path, objects, *, received=("item",)):
    """The engine of one order, whose Catch_Items entry takes the received types' ids."""
    with open(f"{ASSETS}/orders_and_items.json") as file:
        settings = json.load(file)
    del settings["messages"]["consume"][0]["condition"]
    settings["messages"]["consume"][0]["objects"] = list(received)
    settings["objects"] = objects
    path = tmp_path / "orders.json"
    path.write_text(json.dumps(settings))
    return ProsimosEngine(ProcessSpec("Orders", f"{ASSETS}/orders_and_items.bpmn", str(path), 1), START, seed=1)


def _sent(orders, messages):
    """orders' run, with Picking sending each of messages, (minute, attributes), as an ItemReady for the order."""
    picking = ScriptedEngine("Picking")
    for minute, attributes in messages:
        picking.publish_at(at(minute), "ItemReady", **attributes)
    return run_engines({"Orders": orders, "Picking": picking}, None, 1)


def _values(engine):
    return engine._env.sim_setup.bpmn_graph.all_attributes[0]


def test_a_collect_of_several_messages_joins_each_id_at_its_claim(tmp_path):
    orders = _orders(tmp_path, {"item": {}})
    report = _sent(orders, [(20, {"item": ITEM_A}), (30, {"item": ITEM_B}), (40, {"item": ITEM_C})])

    assert report.stalled == []
    assert _values(orders)["item"] == [ITEM_A, ITEM_B, ITEM_C]
    assert orders._env.object_joins == [ObjectJoin(0, "item", object_id, "Catch_Items", at(minute), "received")
                                        for object_id, minute in ((ITEM_A, 20), (ITEM_B, 30), (ITEM_C, 40))]


def test_a_list_of_ids_in_one_message_joins_every_one(tmp_path):
    orders = _orders(tmp_path, {"item": {}})
    _sent(orders, [(20, {"item": [ITEM_A, ITEM_B]}), (30, {"item": []}), (40, {"item": (ITEM_C,)})])

    assert _values(orders)["item"] == [ITEM_A, ITEM_B, ITEM_C]
    assert [(join.id, join.at) for join in orders._env.object_joins] == [(ITEM_A, at(20)), (ITEM_B, at(20)),
                                                                         (ITEM_C, at(40))]


def test_an_object_the_case_already_holds_joins_once(tmp_path):
    # item-a comes again in a later message, and item-b twice in one message
    orders = _orders(tmp_path, {"item": {}})
    _sent(orders, [(20, {"item": ITEM_A}), (30, {"item": [ITEM_A, ITEM_B, ITEM_B]}),
                   (40, {"item": [ITEM_C, ITEM_A]})])

    assert _values(orders)["item"] == [ITEM_A, ITEM_B, ITEM_C]
    assert [(join.id, join.at) for join in orders._env.object_joins] == [(ITEM_A, at(20)), (ITEM_B, at(30)),
                                                                         (ITEM_C, at(40))]


def test_a_single_type_received_holds_a_plain_id_and_the_same_id_again_is_no_second_one(tmp_path):
    orders = _orders(tmp_path, {"item": {}, "box": {"single": True}}, received=("item", "box"))
    _sent(orders, [(20, {"item": ITEM_A, "box": BOX_1}), (30, {"item": ITEM_B, "box": BOX_1}),
                   (40, {"item": ITEM_C, "box": [BOX_1]})])

    assert _values(orders)["box"] == BOX_1
    assert [join.id for join in orders._env.object_joins if join.object_type == "box"] == [BOX_1]


def test_a_second_single_object_received_stops_the_run(tmp_path):
    orders = _orders(tmp_path, {"item": {}, "box": {"single": True}}, received=("item", "box"))

    with pytest.raises(ValueError, match=r"^process 'Orders', case 0: Catch_Items receives a second box, which is "
                                         rf"single: the case already holds {BOX_1}$"):
        _sent(orders, [(20, {"item": ITEM_A, "box": BOX_1}), (30, {"item": ITEM_B, "box": BOX_2})])


def test_a_message_without_the_value_joins_nothing_with_one_warning_per_entry_and_type(tmp_path):
    orders = _orders(tmp_path, {"item": {}, "box": {}}, received=("item", "box"))
    _sent(orders, [(20, {"item": ITEM_A}), (30, {"item": ITEM_B, "box": None}), (40, {"item": ITEM_C})])

    assert (_values(orders)["item"], _values(orders)["box"]) == ([ITEM_A, ITEM_B, ITEM_C], [])
    warnings = [warning for warning in orders.finish().warnings if "joins case" in warning]
    assert warnings == ["ItemReady message accepted at Catch_Items has no box; no box joins case 0"]


# a message start: the Tartu warehouse starts a case for each order from Tartu or Tapa

@pytest.mark.parametrize("creates", [False, True], ids=["without creation", "with creation"])
def test_a_message_start_receives_objects_and_may_create_others(tmp_path, creates):
    with open(f"{ASSETS}/tartu_warehouse.json") as file:
        settings = json.load(file)
    settings["messages"]["consume"][0]["objects"] = ["order"]
    settings["objects"] = {"order": {"single": True}}
    if creates:
        settings["objects"]["shipment"] = {"created_by": "Start_Order"}
    path = tmp_path / "warehouse.json"
    path.write_text(json.dumps(settings))
    engine = ProsimosEngine(ProcessSpec("Warehouse", f"{ASSETS}/tartu_warehouse.bpmn", str(path)), START, seed=1)

    engine.deliver(Message("OrderPlaced", {"city": "Tartu", "order": ORDER_7}, "m1", "Sales"),
                   START)
    while engine.next_event_time() is not None:
        engine.step()

    values = _values(engine)
    assert values["order"] == ORDER_7
    joins = [(join.object_type, join.element_id, join.at, join.how) for join in engine._env.object_joins]
    received = ("order", "Start_Order", START, "received")
    if creates:
        [shipment] = values["shipment"]
        assert list(engine._env.objects) == [ORDER_7, shipment]
        assert joins == [received, ("shipment", "Start_Order", START, "created")]
    else:
        assert joins == [received]
