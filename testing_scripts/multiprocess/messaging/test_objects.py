import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from prosimos.exceptions import InvalidSimScenarioException
from prosimos.messaging.parser.objects import (
    AttributeQuantity, BetweenQuantity, ComputedAttribute, CopiedAttribute, ListQuantity, ObjectLink, ObjectQualifier,
    ObjectTypeSettings, PickedAttribute, WeightedQuantity, check_held_object_types, parse_objects,
)
from prosimos.orchestration.config import ProcessSpec
from prosimos.orchestration.prosimos_engine import ProsimosEngine

SALES = Path("testing_scripts/assets/order_management/sales.bpmn")


def test_reads_object_types_and_optional_creators():
    creators = ["Start", "Confirm_Order", "Throw_ItemOrdered", "Reminder_Due", "End"]
    objects = {name: {"created_by": name} for name in creators}
    objects["customer"] = {}
    assert parse_objects(objects, SALES, "Sales") == (
        *(ObjectTypeSettings(name, name) for name in creators), ObjectTypeSettings("customer"))
    assert parse_objects({}, SALES, "Sales") == ()


@pytest.mark.parametrize("creator", ["missing", "confirm order", "Await_Payment", "Flow_1", None, []])
def test_created_by_requires_task_or_event_id(creator):
    with pytest.raises(InvalidSimScenarioException, match=r"Sales.*objects\['order'\].created_by"):
        parse_objects({"order": {"created_by": creator}}, SALES, "Sales")


def test_unknown_object_type_key():
    allowed = "attributes, created_by, link_events, o2o, qualifier, quantity, single"
    error = f"Sales.*order.*unknown key 'quantities'.*allowed: {allowed}"
    with pytest.raises(InvalidSimScenarioException, match=error):
        parse_objects({"order": {"quantities": 1}}, SALES, "Sales")


@pytest.mark.parametrize("objects, reason", [(None, "mapping"), ({"order": []}, "order.*must be an object"),
                                             ({"": {}}, "type name")])
def test_malformed_objects_section(objects, reason):
    with pytest.raises(InvalidSimScenarioException, match=f"Sales.*objects.*{reason}"):
        parse_objects(objects, SALES, "Sales")


def test_loading_objects_with_object_type_fails(tmp_path):
    settings = json.loads(SALES.with_suffix(".json").read_text())
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({**settings, "objects": {}}))
    spec = ProcessSpec("Sales", str(SALES), str(path), arrivals=1, object_type="order")
    with pytest.raises(InvalidSimScenarioException, match="Sales.*objects.*object_type 'order'"):
        ProsimosEngine(spec, datetime(2026, 1, 1, tzinfo=timezone.utc))


@pytest.mark.parametrize("entry, expected", [
    ({}, 1),
    ({"quantity": 0}, 0),
    ({"quantity": 3.0}, 3),
    ({"quantity": {"between": [0, 0]}}, BetweenQuantity(0, 0)),
    ({"quantity": {"between": [1, 4]}}, BetweenQuantity(1, 4)),
    ({"quantity": {"weights": {"0": 0, "2": 0.5, "12": 2}}}, WeightedQuantity(((0, 0), (2, 0.5), (12, 2)))),
    ({"quantity": {"object_attribute": "count"}}, AttributeQuantity("count")),
    ({"quantity": {"list": "items", "as": "item"}}, ListQuantity("items", "item")),
])
def test_reads_object_quantity(entry, expected):
    (settings,) = parse_objects({"order": entry}, SALES, "Sales")
    assert settings.quantity == expected


@pytest.mark.parametrize("quantity, reason", [
    (-1, "non-negative whole number"), (1.5, "whole number"), (True, "whole number"), (None, "whole number"),
    ({"between": [3, 2]}, "between.*low 3 above high 2"),
    ({"between": [1]}, "between.*two"), ({"between": [-1, 1]}, "between.*non-negative"),
    ({"between": [1, 1.5]}, "between.*whole numbers"),
    ({"weights": []}, "weights.*map"), ({"weights": {}}, "weights.*positive"),
    ({"weights": {"1": 0, "2": 0}}, "weights.*positive"),
    ({"weights": {"1": 1, "2": -1}}, "weights.*non-negative"),
    ({"weights": {"1": True}}, "weights.*weight"), ({"weights": {"1": "1"}}, "weights.*weight"),
    ({"weights": {"1.5": 1}}, "weights.*whole number"), ({"weights": {"-1": 1}}, "weights.*non-negative"),
    ({"object_attribute": " "}, "object_attribute.*non-empty"), ({"object_attribute": 3}, "object_attribute.*string"),
    ({"list": "items"}, "list.*requires 'as'"), ({"list": [], "as": "item"}, "list.*string"),
    ({"list": "items", "as": " "}, "as.*non-empty"),
    ({"list": "items", "as": "object_id"}, "as.*object_id.*reserved"),
    ({"list": "items", "as": "index"}, "as.*index.*reserved"),
    ({"between": [1, 2], "step": 1}, "unknown key 'step'"), ({}, "exactly one"),
    ({"object_attribute": "count", "weights": {"1": 1}}, "exactly one"),
])
def test_invalid_object_quantity(quantity, reason):
    error = rf"Invalid 'objects' section:.*Sales.*order.*quantity.*{reason}"
    with pytest.raises(InvalidSimScenarioException, match=error):
        parse_objects({"order": {"quantity": quantity}}, SALES, "Sales")


def test_reads_drawn_object_attributes():
    attributes = {
        "color": {"type": "discrete", "values": [{"key": "blue", "value": 0.6}, {"key": "red", "value": 0.4}]},
        "price": {"type": "continuous", "values": {"distribution_name": "fix", "distribution_params": [{"value": 5}]}},
    }
    (settings,) = parse_objects({"order": {"attributes": attributes}}, SALES, "Sales")
    drawn = dict(settings.attributes)
    assert drawn["color"].name == "color"
    assert drawn["color"].value == {"options": ["blue", "red"], "probabilities": [0.6, 0.4]}
    assert drawn["price"].name == "price"
    assert drawn["price"].value.to_simple_function_call() == "fix(5.0)"


def test_reads_copied_object_attribute():
    entry = {"quantity": {"list": "lines", "as": "line"}, "attributes": {"price": {"copy": "unit_price"}}}
    (settings,) = parse_objects({"order": entry}, SALES, "Sales")
    assert settings.attributes == (("price", CopiedAttribute("unit_price")),)


@pytest.mark.parametrize("source, reason", [
    ("unit_price", "requires"), ({}, "requires"), ({"type": "discrete"}, "requires"),
    ({"copy": " "}, "copy.*non-empty"), ({"copy": 1}, "copy.*string"),
    ({"copy": "price", "type": "continuous", "values": {}}, "unknown keys"),
    ({"name": "other", "type": "discrete", "values": []}, "unknown key 'name'"),
])
def test_invalid_object_attribute_source(source, reason):
    with pytest.raises(InvalidSimScenarioException, match=f"Sales.*order.*attributes.*price.*{reason}"):
        parse_objects({"order": {"attributes": {"price": source}}}, SALES, "Sales")


@pytest.mark.parametrize("source, reason", [
    ({"type": "discrete", "values": [{"key": "red", "value": 0.1}]}, "probabilities' sum should be equal to 1"),
    ({"type": "continuous", "values": {"distribution_name": "unknown"}}, "unknown.*is not a valid DistributionType"),
])
def test_drawn_object_attribute_reports_prosimos_error(source, reason):
    with pytest.raises(InvalidSimScenarioException, match=f"Sales.*order.*attributes.*price.*{reason}"):
        parse_objects({"order": {"attributes": {"price": source}}}, SALES, "Sales")


def test_object_attribute_clashes_with_list_alias():
    entry = {"quantity": {"list": "lines", "as": "line"}, "attributes": {"line": {"copy": "item"}}}
    with pytest.raises(InvalidSimScenarioException, match="Sales.*order.*attributes.*line.*quantity.as"):
        parse_objects({"order": entry}, SALES, "Sales")


@pytest.mark.parametrize("attributes, reason", [(None, "map"), ([], "map"), ({" ": {"copy": "price"}}, "non-empty")])
def test_invalid_object_attributes_mapping(attributes, reason):
    with pytest.raises(InvalidSimScenarioException, match=f"Sales.*order.*attributes.*{reason}"):
        parse_objects({"order": {"attributes": attributes}}, SALES, "Sales")


@pytest.mark.parametrize("source, expected", [
    ({"pick": "product"}, PickedAttribute("product", "uniform", ())),
    ({"pick": "product", "how": "uniform", "with": {"mass": "weight"}},
     PickedAttribute("product", "uniform", (("mass", "weight"),))),
    ({"pick": "product", "how": {"weights": {"p1": 0.5, "p2": 0}}},
     PickedAttribute("product", (("p1", 0.5), ("p2", 0)), ())),
    ({"copy": "chosen", "catalogue": "parts", "with": {"mass": "weight"}},
     CopiedAttribute("chosen", "parts", (("mass", "weight"),))),
])
def test_reads_catalogue_attribute_source(source, expected):
    (order,) = parse_objects({"order": {"attributes": {"product": source}}}, SALES, "Sales")
    assert order.attributes == (("product", expected),)


@pytest.mark.parametrize("source, reason", [
    ({"pick": " "}, "pick.*string"), ({"pick": 1}, "pick.*string"),
    ({"pick": "p", "copy": "q"}, "unknown key 'copy'"), ({"copy": "p", "how": "uniform"}, "unknown key 'how'"),
    ({"pick": "p", "how": "other"}, "how.*uniform"), ({"pick": "p", "how": {"bad": 1}}, "how.*unknown key"),
    ({"pick": "p", "how": {"weights": []}}, "how.*weights"),
    ({"pick": "p", "how": {"weights": {" ": 1}}}, "weights.*id"),
    ({"pick": "p", "how": {"weights": {"a": True}}}, "weights.*weight"),
    ({"pick": "p", "how": {"weights": {"a": -1, "b": 2}}}, "weights.*non-negative"),
    ({"pick": "p", "how": {"weights": {}}}, "weights.*positive"),
    ({"pick": "p", "how": {"weights": {"a": 0}}}, "weights.*positive"),
    ({"copy": "p", "with": {}}, "catalogue.*with"), ({"copy": "p", "catalogue": "parts"}, "catalogue.*with"),
    ({"copy": "p", "catalogue": " ", "with": {}}, "catalogue.*string"),
    ({"pick": "p", "with": []}, "with.*map"),
    ({"copy": "p", "catalogue": "parts", "with": {" ": "mass"}}, "with.*name"),
    ({"copy": "p", "catalogue": "parts", "with": {"mass": " "}}, "with.mass.*string"),
    ({"pick": "p", "with": {"mass": {"sum": "weight"}}}, "with.mass.*string"),
])
def test_invalid_catalogue_attribute_source(source, reason):
    with pytest.raises(InvalidSimScenarioException, match=f"Sales.*order.*attributes.*product.*{reason}"):
        parse_objects({"order": {"attributes": {"product": source}}}, SALES, "Sales")


@pytest.mark.parametrize("function, options", [
    ("sum", {"initial": 5.0}), ("count", {}), ("min", {"initial": -2}), ("max", {"initial": 0}),
])
def test_reads_computed_object_attribute(function, options):
    source = {function: "price", "of": "item", **options}
    (order,) = parse_objects({"order": {"attributes": {"total": source}}}, SALES, "Sales")
    assert order.attributes == (("total", ComputedAttribute(function, "price", "item", options.get("initial"))),)


@pytest.mark.parametrize("source, reason", [
    ({"avg": "price", "of": "item"}, "unknown key 'avg'"),
    ({"sum": "price", "max": "price", "of": "item"}, "exactly one function"),
    ({"of": "item"}, "exactly one function"),
    ({"min": "price"}, "requires 'of'"),
    ({"min": "price", "of": " "}, "of.*non-empty string"),
    ({"min": "price", "of": 1}, "of.*non-empty string"),
    ({"sum": "", "of": "item"}, "sum.*non-empty string"),
    ({"sum": 1, "of": "item"}, "sum.*non-empty string"),
    ({"count": "price", "of": "item", "initial": True}, "initial.*number"),
    ({"count": "price", "of": "item", "initial": "5"}, "initial.*number"),
    ({"count": "price", "of": "item", "initial": None}, "initial.*number"),
    ({"sum": "price", "of": "item", "extra": 1}, "unknown key 'extra'"),
])
def test_invalid_computed_object_attribute(source, reason):
    error = rf"Invalid 'objects' section:.*Sales.*order.*attributes.*total.*{reason}"
    with pytest.raises(InvalidSimScenarioException, match=error):
        parse_objects({"order": {"attributes": {"total": source}}}, SALES, "Sales")


def test_reads_object_link_events():
    messages = json.loads(SALES.with_suffix(".json").read_text())["messages"]
    links = ["Throw_ItemOrdered", "Confirm_Order"]
    all_events, no_events, selected = parse_objects(
        {"order": {}, "customer": {"link_events": []}, "item": {"link_events": links}}, SALES, "Sales",
        messages=messages)
    assert all_events.link_events is None
    assert no_events.link_events == ()
    assert selected.link_events == tuple(links)


@pytest.mark.parametrize("value, expected", [
    ("paid", ObjectQualifier("paid")),
    ({"by_activity": {}}, ObjectQualifier("order")),
    ({"by_activity": {"Pay_Order": "paid"}}, ObjectQualifier("order", (("Pay_Order", "paid"),))),
    ({"default": "sale", "by_activity": {"Throw_ItemOrdered": "placed"}},
     ObjectQualifier("sale", (("Throw_ItemOrdered", "placed"),))),
])
def test_reads_object_qualifier(value, expected):
    messages = json.loads(SALES.with_suffix(".json").read_text())["messages"]
    (order,) = parse_objects({"order": {"qualifier": value}}, SALES, "Sales", messages=messages)
    assert order.qualifier == expected


@pytest.mark.parametrize("entry, reason", [
    ({"link_events": None}, "link_events.*list"), ({"link_events": "Pay_Order"}, "link_events.*list"),
    ({"link_events": ["Pay_Order", "Pay_Order"]}, "link_events.*duplicate.*Pay_Order"),
    ({"qualifier": None}, "qualifier.*non-empty string"), ({"qualifier": " "}, "qualifier.*non-empty string"),
    ({"qualifier": {"default": "paid"}}, "qualifier.by_activity"), ({"qualifier": {"by_activity": []}}, "by_activity"),
    ({"qualifier": {"default": 1, "by_activity": {}}}, "qualifier.default.*string"),
    ({"qualifier": {"extra": 1, "by_activity": {}}}, "qualifier.*unknown key 'extra'"),
    ({"qualifier": {"by_activity": {"Pay_Order": ""}}}, "by_activity.Pay_Order.*string"),
    ({"qualifier": {"by_activity": {"Pay_Order": 1}}}, "by_activity.Pay_Order.*string"),
])
def test_invalid_object_link_settings(entry, reason):
    with pytest.raises(InvalidSimScenarioException, match=f"Sales.*order.*{reason}"):
        parse_objects({"order": entry}, SALES, "Sales")


@pytest.mark.parametrize("activity", ["unknown", "confirm order", "place order", "Await_Payment", "Reminder_Due"])
@pytest.mark.parametrize("key", ["link_events", "qualifier"])
def test_object_links_require_eligible_element_ids(activity, key):
    value = [activity] if key == "link_events" else {"by_activity": {activity: "role"}}
    messages = json.loads(SALES.with_suffix(".json").read_text())["messages"]
    with pytest.raises(InvalidSimScenarioException, match=f"Sales.*order.*{key}.*{activity}.*ID"):
        parse_objects({"order": {key: value}}, SALES, "Sales", messages=messages)


@pytest.mark.parametrize("key", ["link_events", "qualifier"])
@pytest.mark.parametrize("model, event, section, arrivals", [
    (SALES, "Throw_ItemOrdered", "publish", 1),
    (SALES.with_name("warehouse.bpmn"), "Start_Item", "consume", None),
])
def test_object_links_require_message_entry(key, model, event, section, arrivals, tmp_path):
    settings = json.loads(model.with_suffix(".json").read_text())
    settings["messages"] = {section: [{"event_id": event, "type": "ordered"}]}
    value = [event] if key == "link_events" else {"by_activity": {event: "placed"}}
    settings["objects"] = {"order": {"created_by": event, key: value}}
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings))
    spec = ProcessSpec(model.stem, str(model), str(path), arrivals=arrivals)
    ProsimosEngine(spec, datetime(2026, 1, 1, tzinfo=timezone.utc))
    del settings["messages"]
    path.write_text(json.dumps(settings))
    with pytest.raises(InvalidSimScenarioException, match=f"{model.stem}.*order.*{key}.*{event}.*publish or consume"):
        ProsimosEngine(spec, datetime(2026, 1, 1, tzinfo=timezone.utc))


def test_reads_object_links():
    o2o = {"product": {"qualifier": "is a"}, "customer": {"qualifier": "places", "reverse": True},
           "package": {"qualifier": "part of", "reverse": False}}
    order, item = parse_objects({"order": {"o2o": o2o}, "item": {"o2o": {}}}, SALES, "Sales")
    assert order.o2o == (ObjectLink("product", "is a", False), ObjectLink("customer", "places", True),
                         ObjectLink("package", "part of", False))
    assert item.o2o == ()


@pytest.mark.parametrize("o2o, reason", [
    (None, "must map"), ([], "must map"), ({" ": {}}, "target type name.*non-empty"),
    ({"product": "is a"}, r'product.*write \{"qualifier": "is a"\}'),
    ({"product": None}, "product.*must be an object"),
    ({"product": {}}, "product.*requires 'qualifier'"),
    ({"product": {"qualifier": " "}}, "product.*qualifier.*non-empty"),
    ({"product": {"qualifier": 3}}, "product.*qualifier.*string"),
    ({"product": {"qualifier": "is a", "reverse": 1}}, "product.*reverse.*boolean"),
    ({"product": {"qualifier": "is a", "reverse": "false"}}, "product.*reverse.*boolean"),
    ({"product": {"qualifier": "is a", "extra": True}}, "product.*unknown key 'extra'"),
])
def test_invalid_object_links(o2o, reason):
    with pytest.raises(InvalidSimScenarioException, match=rf"Invalid 'objects' section:.*Sales.*order.*o2o.*{reason}"):
        parse_objects({"order": {"o2o": o2o}}, SALES, "Sales")


@pytest.mark.parametrize("entry, expected", [
    ({}, False), ({"single": False, "quantity": 2}, False),
    ({"single": True}, True), ({"single": True, "quantity": 1}, True),
])
def test_reads_single_object_type(entry, expected):
    (order,) = parse_objects({"order": entry}, SALES, "Sales")
    assert order.single is expected


@pytest.mark.parametrize("single", [None, 0, 1, "true", [], {}])
def test_single_requires_boolean(single):
    with pytest.raises(InvalidSimScenarioException, match=r"Invalid 'objects' section:.*Sales.*order.*single.*boolean"):
        parse_objects({"order": {"single": single}}, SALES, "Sales")


@pytest.mark.parametrize("quantity", [
    0, 2, {"between": [1, 1]}, {"weights": {"1": 1}}, {"object_attribute": "count"}, {"list": "items", "as": "item"},
])
def test_single_requires_fixed_quantity_one(quantity):
    error = r"Invalid 'objects' section:.*Sales.*order.*single.*quantity.*1"
    with pytest.raises(InvalidSimScenarioException, match=error):
        parse_objects({"order": {"single": True, "quantity": quantity}}, SALES, "Sales")


def test_type_conflicts_with_supplied_reference_alias():
    objects = parse_objects({"order": {"created_by": "Start"}}, SALES, "Sales")
    with pytest.raises(InvalidSimScenarioException, match="Sales.*order.*case attribute"):
        check_held_object_types(objects, (), "Sales", picked_types=set(), case_attributes=set(),
                                reference_names={"order"})
