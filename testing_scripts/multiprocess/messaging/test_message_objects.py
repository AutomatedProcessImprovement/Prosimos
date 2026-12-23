"""
Object ids and values in published messages (docs/messaging.md, "Publishing"): a publish entry's attributes may name
any object type of the process, whose case value it sends, and object_attributes puts the values of the objects a
message is about into the message's objects part, grouped per object.
"""
import json
from datetime import datetime, timedelta, timezone

import pytest

from prosimos.exceptions import InvalidSimScenarioException
from prosimos.orchestration.catalogue.model import CatalogueObject
from prosimos.orchestration.config import Organization, ProcessSpec
from prosimos.orchestration.orchestrator import orchestrate
from prosimos.orchestration.prosimos_engine import ProsimosEngine
from prosimos.orchestration.protocol import Message
from testing_scripts.multiprocess.scripted_engine import ScriptedEngine, scripted_id

ITEM_7 = scripted_id("item", "7")
ITEM_A = scripted_id("item", "a")
ITEM_B = scripted_id("item", "b")
ITEM_C = scripted_id("item", "c")
ORDER_1 = scripted_id("order", "1")
ORDER_2 = scripted_id("order", "2")
ORDER_3 = scripted_id("order", "3")
PART_A = scripted_id("part", "a")
PART_B = scripted_id("part", "b")

START = datetime(2024, 1, 1, 9, tzinfo=timezone.utc)
ASSETS = "testing_scripts/assets/messaging"
# an item case per ItemOrdered at Start_Item: Pick item (random), then Throw_OrderPicked, then Put on shelf
_BPMN, _JSON = f"{ASSETS}/picked_items.bpmn", f"{ASSETS}/picked_items.json"
_SIZE = {"type": "continuous", "values": {"distribution_name": "fix", "distribution_params": [{"value": 0.483}]}}
_WEIGHT = {"type": "continuous", "values": {"distribution_name": "uniform",
                                            "distribution_params": [{"value": 0.2}, {"value": 1.5}]}}


def _warehouse(tmp_path, objects, publish, *, received=(), received_attributes=None, catalogues=None, copy=()):
    """The Warehouse's engine, whose Throw_OrderPicked publishes ItemPicked with the entry publish, and whose
    Start_Item takes the received types' ids and also copies the message values named in copy; with catalogues, of
    organization Shop, which holds them."""
    with open(_JSON) as file:
        settings = json.load(file)
    settings["objects"] = objects
    settings["messages"]["consume"][0]["copy"]["order_id"] = "order"
    settings["messages"]["consume"][0]["copy"].update((name, name) for name in copy)
    settings["messages"]["consume"][0]["objects"] = list(received)
    if received_attributes is not None:
        settings["messages"]["consume"][0]["object_attributes"] = received_attributes
    settings["messages"]["publish"] = [{"event_id": "Throw_OrderPicked", "type": "ItemPicked", **publish}]
    path = tmp_path / "warehouse.json"
    path.write_text(json.dumps(settings))
    spec = ProcessSpec("Warehouse", _BPMN, str(path), None)
    organization = None if catalogues is None else Organization("Shop", [spec], catalogues)
    return ProsimosEngine(spec, START, seed=1, organization=organization)


def _published(warehouse, orders=((ORDER_1, {}),)):
    """The messages the Warehouse publishes when Sales sends an ItemOrdered for each of orders, (order id, more
    attributes) or (order id, more attributes, its objects part), a minute apart."""
    sales = ScriptedEngine("Sales")
    for minute, (order, more, *objects) in enumerate(orders):
        message = Message("ItemOrdered", {"index": 1, "items": 1, "order": order, **more},
                          objects=objects[0] if objects else {})
        sales.at(START + timedelta(minutes=minute), lambda now, message=message: [message])
    report = orchestrate({"Sales": sales, "Warehouse": warehouse}, None, 1)
    return [message for message in report.published if message.source == "Warehouse"], report


def _values(warehouse, case=0):
    return warehouse._env.sim_setup.bpmn_graph.all_attributes[case]


def test_attributes_send_a_single_type_s_plain_id_and_a_list_type_s_list_without_object_attributes(tmp_path):
    objects = {"box": {"created_by": "Pick_Item", "single": True}, "label": {"created_by": "Pick_Item",
                                                                             "quantity": 2}}
    warehouse = _warehouse(tmp_path, objects, {"attributes": ["box", "label"]})
    [message], _ = _published(warehouse)

    values = _values(warehouse)
    assert isinstance(values["box"], str) and len(values["label"]) == 2
    assert message.attributes == {"box": values["box"], "label": values["label"]}
    assert message.objects == {}


def test_a_received_type_and_a_catalogue_type_with_its_repeats_may_be_sent_too(tmp_path):
    objects = {"order": {"single": True}, "product": {}}
    catalogues = {"product": [CatalogueObject("p1"), CatalogueObject("p3")]}
    warehouse = _warehouse(tmp_path, objects, {"attributes": ["order", "product"]}, received=("order", "product"),
                           catalogues=catalogues)
    [message], _ = _published(warehouse, [(ORDER_1, {"product": ["p3", "p3", "p1"]})])

    assert message.attributes == {"order": ORDER_1, "product": ["p3", "p3", "p1"]}


def test_a_fan_in_s_same_may_name_an_object_type_without_object_attributes(tmp_path):
    publish = {"fan_in": 2, "same": ["order"], "attributes": ["order", {"item_ids": "item"}]}
    warehouse = _warehouse(tmp_path, {"order": {"single": True}, "item": {"created_by": "Start_Item", "single": True}},
                           publish, received=("order",))
    [message], _ = _published(warehouse, [(ORDER_1, {}), (ORDER_1, {})])

    # the items are picked at random times, so either may hand in first
    assert message.attributes["order"] == ORDER_1
    expected = [join.id for join in warehouse._env.object_joins if join.object_type == "item"]
    assert len(expected) == 2
    assert sorted(message.attributes["item_ids"]) == sorted(expected)
    assert message.objects == {}


def test_a_name_that_is_no_object_type_is_still_a_load_error(tmp_path):
    with pytest.raises(InvalidSimScenarioException, match="'parcel' not declared"):
        _warehouse(tmp_path, {"box": {"created_by": "Pick_Item", "single": True}}, {"attributes": ["parcel"]})


def test_a_single_type_s_object_attributes_travel_in_the_objects_part(tmp_path):
    objects = {"item": {"created_by": "Pick_Item", "single": True, "attributes": {"weight": _SIZE}}}
    publish = {"attributes": ["item"], "object_attributes": {"item": ["weight"]}}
    warehouse = _warehouse(tmp_path, objects, publish)
    [message], report = _published(warehouse)

    item = _values(warehouse)["item"]
    assert message.attributes == {"item": item}
    assert message.objects == {item: {"weight": 0.483}}
    [published] = [entry for entry in report.to_dict()["published"] if entry["source"] == "Warehouse"]
    assert published["objects"] == {item: {"weight": 0.483}}


def test_a_value_the_object_lacks_is_left_out(tmp_path):
    # the ItemOrdered has no note, so the item has no remark
    objects = {"item": {"created_by": "Pick_Item", "single": True,
                        "attributes": {"weight": _SIZE, "remark": {"copy": "note"}}}}
    publish = {"attributes": ["item"], "object_attributes": {"item": ["remark", "weight"]}}
    warehouse = _warehouse(tmp_path, objects, publish, copy=("note",))
    [message], _ = _published(warehouse)

    assert message.objects == {_values(warehouse)["item"]: {"weight": 0.483}}


def test_fan_out_over_a_type_s_list_sends_each_message_its_own_object(tmp_path):
    objects = {"part": {"created_by": "Pick_Item", "quantity": {"list": "sizes", "as": "size"}}}
    publish = {"fan_out": {"list": "part", "as": "part_id"}, "object_attributes": {"part": ["size"]}}
    warehouse = _warehouse(tmp_path, objects, publish, copy=("sizes",))
    messages, _ = _published(warehouse, [(ORDER_1, {"sizes": ["S", "L"]})])

    first, second = _values(warehouse)["part"]
    assert [message.attributes for message in messages] == [{"part_id": first}, {"part_id": second}]
    assert [message.objects for message in messages] == [{first: {"size": "S"}}, {second: {"size": "L"}}]


def test_fan_out_over_a_catalogue_type_sends_one_message_per_unit(tmp_path):
    catalogues = {"product": [CatalogueObject("p1"), CatalogueObject("p3")]}
    publish = {"fan_out": {"list": "product", "as": "unit"}}
    warehouse = _warehouse(tmp_path, {"product": {}}, publish, received=("product",), catalogues=catalogues)
    messages, _ = _published(warehouse, [(ORDER_1, {"product": ["p3", "p3", "p1"]})])

    assert [message.attributes for message in messages] == [{"unit": "p3"}, {"unit": "p3"}, {"unit": "p1"}]
    assert [message.objects for message in messages] == [{}, {}, {}]


def test_a_received_object_keeps_the_values_its_message_brings_on_its_row_and_not_in_the_case(tmp_path):
    warehouse = _warehouse(tmp_path, {"order": {"single": True}}, {}, received=("order",),
                           received_attributes={"order": ["volume"]})
    _published(warehouse, [(ORDER_1, {}, {ORDER_1: {"volume": 3.5}})])

    # set at the claim
    assert warehouse._env.objects[ORDER_1].attributes == [("volume", 3.5, START)]
    assert warehouse._env.objects[ORDER_1].object_type == "order"
    assert "volume" not in _values(warehouse)


def test_a_received_object_is_passed_on_with_its_values(tmp_path):
    publish = {"attributes": ["order"], "object_attributes": {"order": ["volume"]}}
    warehouse = _warehouse(tmp_path, {"order": {"single": True}}, publish, received=("order",),
                           received_attributes={"order": ["volume"]})
    [message], _ = _published(warehouse, [(ORDER_1, {}, {ORDER_1: {"volume": 3.5}})])

    assert message.attributes == {"order": ORDER_1}
    assert message.objects == {ORDER_1: {"volume": 3.5}}


def test_two_received_objects_with_the_same_attribute_name_stay_apart(tmp_path):
    publish = {"attributes": ["order", "item"], "object_attributes": {"order": ["weight"], "item": ["weight"]}}
    warehouse = _warehouse(tmp_path, {"order": {"single": True}, "item": {"single": True}}, publish,
                           received=("order", "item"), received_attributes={"order": ["weight"], "item": ["weight"]})
    brought = {ORDER_3: {"weight": 12.0}, ITEM_7: {"weight": 0.483}}
    [message], _ = _published(warehouse, [(ORDER_3, {"item": ITEM_7}, brought)])

    assert {object_id: warehouse._env.objects[object_id].values for object_id in brought} == brought
    assert message.objects == brought


def test_a_received_object_keeps_only_the_values_named_that_its_group_has(tmp_path):
    # the group has no weight, and a color that object_attributes doesn't name; another object's group is ignored
    warehouse = _warehouse(tmp_path, {"order": {"single": True}}, {}, received=("order",),
                           received_attributes={"order": ["volume", "weight"]})
    _published(warehouse, [(ORDER_1, {}, {ORDER_1: {"volume": 3.5, "color": "red"}, ORDER_2: {"weight": 1}})])

    assert warehouse._env.objects == {ORDER_1: warehouse._env.objects[ORDER_1]}
    assert warehouse._env.objects[ORDER_1].values == {"volume": 3.5}


def test_a_received_object_without_values_is_known_by_its_id_alone(tmp_path):
    warehouse = _warehouse(tmp_path, {"order": {"single": True}}, {}, received=("order",))
    _published(warehouse, [(ORDER_1, {}, {ORDER_1: {"volume": 3.5}})])

    assert warehouse._env.objects[ORDER_1].values == {}


def test_a_later_message_adds_a_timed_value_and_the_latest_is_current(tmp_path):
    warehouse = _warehouse(tmp_path, {"order": {"single": True}}, {}, received=("order",),
                           received_attributes={"order": ["volume", "weight"]})
    _published(warehouse, [(ORDER_1, {}, {ORDER_1: {"volume": 3.5, "weight": 12.0}}),
                           (ORDER_1, {}, {ORDER_1: {"volume": 4.0}})])

    row = warehouse._env.objects[ORDER_1]
    assert row.attributes == [("volume", 3.5, START), ("weight", 12.0, START),
                              ("volume", 4.0, START + timedelta(minutes=1))]
    assert row.values == {"volume": 4.0, "weight": 12.0}


def test_a_received_value_equal_to_the_current_one_adds_no_entry(tmp_path):
    warehouse = _warehouse(tmp_path, {"order": {"single": True}}, {}, received=("order",),
                           received_attributes={"order": ["volume", "weight"]})
    _published(warehouse, [(ORDER_1, {}, {ORDER_1: {"volume": 3.5}}),
                           (ORDER_1, {}, {ORDER_1: {"volume": 3.5, "weight": 12.0}}),
                           (ORDER_1, {}, {ORDER_1: {"volume": 3.5, "weight": 12.0}})])

    assert warehouse._env.objects[ORDER_1].attributes == [("volume", 3.5, START),
                                                            ("weight", 12.0, START + timedelta(minutes=1))]


def test_of_reads_the_values_received_objects_brought(tmp_path):
    objects = {"part": {}, "box": {"created_by": "Pick_Item", "single": True,
                                   "attributes": {"volume": {"sum": "volume", "of": "part"}}}}
    warehouse = _warehouse(tmp_path, objects, {}, received=("part",), received_attributes={"part": ["volume"]})
    _published(warehouse, [(ORDER_1, {"part": [PART_A, PART_B]},
                            {PART_A: {"volume": 1.5}, PART_B: {"volume": 2.0}})])

    assert warehouse._env.objects[_values(warehouse)["box"]].values == {"volume": 3.5}


def test_a_fan_in_message_carries_each_member_s_own_object_whose_ids_it_gathers(tmp_path):
    # as a shipment of three items of one order: each item case picks its own item, with a weight of its own
    objects = {"order": {"single": True}, "item": {"created_by": "Pick_Item", "single": True,
                                                   "attributes": {"weight": _WEIGHT}}}
    publish = {"fan_in": 3, "same": ["order"], "attributes": ["order", {"item_ids": "item"}],
               "object_attributes": {"item": ["weight"]}}
    warehouse = _warehouse(tmp_path, objects, publish, received=("order",))
    [message], _ = _published(warehouse, [(ORDER_1, {})] * 3)

    items = [_values(warehouse, case)["item"] for case in range(3)]
    assert message.attributes["order"] == ORDER_1
    assert sorted(message.attributes["item_ids"]) == sorted(items)
    weights = {item: warehouse._env.objects[item].values["weight"] for item in items}
    assert len(set(weights.values())) == 3
    assert message.objects == {item: {"weight": weight} for item, weight in weights.items()}


def test_a_fan_in_member_sends_every_object_of_a_list_type_it_gathers(tmp_path):
    objects = {"order": {"single": True}, "part": {"created_by": "Pick_Item", "quantity": {"list": "sizes",
                                                                                           "as": "size"}}}
    publish = {"fan_in": 2, "same": ["order"], "attributes": ["order", {"part_ids": "part"}],
               "object_attributes": {"part": ["size"]}}
    warehouse = _warehouse(tmp_path, objects, publish, received=("order",), copy=("sizes",))
    [message], _ = _published(warehouse, [(ORDER_1, {"sizes": ["S", "L"]}), (ORDER_1, {"sizes": ["M"]})])

    sizes = {part: warehouse._env.objects[part].values["size"] for case in range(2)
             for part in _values(warehouse, case)["part"]}
    assert sorted(sizes.values()) == ["L", "M", "S"]
    assert message.objects == {part: {"size": size} for part, size in sizes.items()}


def test_a_run_without_objects_writes_no_objects_part(tmp_path):
    warehouse = _warehouse(tmp_path, {"box": {"created_by": "Pick_Item", "single": True}}, {"attributes": ["box"]})
    _, report = _published(warehouse)

    assert all("objects" not in entry for entry in report.to_dict()["published"])
    assert Message("Any").objects == {}


def test_fan_in_gathers_single_type_ids_into_a_flat_list(tmp_path):
    publish = {"fan_in": 2, "attributes": [{"order_ids": "order"}]}
    warehouse = _warehouse(tmp_path, {"order": {"single": True}, "item": {"created_by": "Start_Item", "single": True}},
                           publish, received=("order",))
    [message], _ = _published(warehouse, [(ORDER_1, {}), (ORDER_1, {})])

    assert message.attributes["order_ids"] == [ORDER_1, ORDER_1]


def test_fan_in_skips_a_member_without_a_single_type_id(tmp_path):
    publish = {"fan_in": 3, "attributes": [{"item_ids": "item"}]}
    warehouse = _warehouse(tmp_path, {"item": {"single": True}}, publish, received=("item",))
    sales = ScriptedEngine("Sales")
    # Space the orders beyond the longest pick so the empty member hands in second.
    for day, items in enumerate(([ITEM_A], [], [ITEM_C])):
        sales.publish_at(START + timedelta(days=day), "ItemOrdered", order=ORDER_1, index=1, items=1, item=items)

    report = orchestrate({"Sales": sales, "Warehouse": warehouse}, None, 1)
    [message] = [message for message in report.published if message.source == "Warehouse"]
    assert message.attributes["item_ids"] == [ITEM_A, ITEM_C]


def test_fan_in_flattens_list_type_ids_in_member_and_list_order(tmp_path):
    publish = {"fan_in": 3, "attributes": [{"orders": "order_id"}, {"item_ids": "item"}]}
    warehouse = _warehouse(tmp_path, {"item": {}}, publish, received=("item",))
    items = {ORDER_1: [ITEM_C, ITEM_A], ORDER_2: [], ORDER_3: [ITEM_B, ITEM_A]}
    [message], _ = _published(warehouse, [(order, {"item": ids}) for order, ids in items.items()])

    orders = message.attributes["orders"]
    assert sorted(orders) == sorted(items)
    assert message.attributes["item_ids"] == [item for order in orders for item in items[order]]
