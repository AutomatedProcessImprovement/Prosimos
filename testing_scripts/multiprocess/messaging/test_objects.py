import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from prosimos.exceptions import InvalidSimScenarioException
from prosimos.messaging.parser.objects import (
    AttributeQuantity, BetweenQuantity, ListQuantity, ObjectTypeSettings, WeightedQuantity, parse_objects,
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
    error = "Sales.*order.*unknown key 'quantities'.*allowed: created_by, quantity"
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
