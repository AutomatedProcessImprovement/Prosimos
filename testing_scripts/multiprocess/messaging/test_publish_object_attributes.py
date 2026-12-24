import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from prosimos.exceptions import InvalidSimScenarioException
from prosimos.orchestration.prosimos_engine import load_process

_WAREHOUSE = Path("testing_scripts/assets/order_management/warehouse.bpmn")
_NO_OBJECTS_WAREHOUSE = Path("testing_scripts/assets/messaging/warehouse.bpmn")
_ITEM = {"created_by": "Start_Item", "quantity": {"list": "lines", "as": "line"},
         "attributes": {"weight": {"copy": "mass"}}}
_FAN_OUT = {"list": "item", "as": "selected"}


def _load(tmp_path, publish, objects=None, received=None, object_type=None):
    model = _WAREHOUSE
    if object_type:
        model = _NO_OBJECTS_WAREHOUSE
    settings = json.loads(model.with_suffix(".json").read_text())
    if not object_type:
        settings["messages"]["consume"] = [{"event_id": "Start_Item", "type": "ProductOrdered"}]
        settings["objects"] = {}
    if objects is not None:
        settings["objects"] = objects
    settings["messages"]["publish"] = [{"event_id": "End_Picked", "type": "ItemPicked", **publish}]
    settings["messages"]["consume"][0].update(received or {})
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings))
    setup = load_process(str(model), path, None, datetime(2024, 1, 1, tzinfo=timezone.utc),
                         process="Warehouse", object_type=object_type)
    return setup.messaging.publish[0]


def test_publish_object_attributes_default_to_empty(tmp_path):
    assert _load(tmp_path, {}).object_attributes == ()


@pytest.mark.parametrize("extra", [{}, {"fan_in": 2, "same": ["order"]}])
def test_publish_attributes_of_single_object(tmp_path, extra):
    entry = {"attributes": ["order"], "object_attributes": {"order": ["weight"]}, **extra}
    received = {"objects": ["order"], "object_attributes": {"order": ["weight"]}}
    point = _load(tmp_path, entry, {"order": {"single": True}}, received)
    assert point.object_attributes == (("order", ("weight",)),)


def test_publish_attributes_grouped_by_object_type(tmp_path):
    entry = {"attributes": ["order"], "fan_out": _FAN_OUT,
             "object_attributes": {"item": ["line", "weight", "cost"], "order": ["weight"]}}
    received = {"objects": ["order", "item"], "object_attributes": {"order": ["weight"], "item": ["cost"]}}
    point = _load(tmp_path, entry, {"item": _ITEM, "order": {"single": True}}, received)
    assert point.object_attributes == (("item", ("line", "weight", "cost")), ("order", ("weight",)))
    assert point.attributes == ("order",)
    assert point.fan_out_list == "item"


@pytest.mark.parametrize("mapping, reason", [
    (None, "must map"), ([], "must map"), ({" ": []}, "type must be a non-empty string"),
    ({"item": "weight"}, "list of attribute names"), ({"item": [" "]}, "non-empty string"),
    ({"item": [1]}, "non-empty string"), ({"item": ["weight", "weight"]}, "more than once"),
])
def test_invalid_publish_object_attributes_shape(tmp_path, mapping, reason):
    with pytest.raises(InvalidSimScenarioException, match=rf"messages.publish\[0\].object_attributes.*{reason}"):
        _load(tmp_path, {"object_attributes": mapping})


@pytest.mark.parametrize("extra", [{}, {"fan_out": 1}, {"fan_out": {"list": "other", "as": "selected"}}])
def test_publish_list_object_requires_matching_fan_out(tmp_path, extra):
    entry = {"attributes": ["item"], "object_attributes": {"item": ["weight"]}, **extra}
    with pytest.raises(InvalidSimScenarioException, match="object_attributes.*item.*fan_out.*same list"):
        _load(tmp_path, entry, {"item": _ITEM}, {"copy": {"other": "other"}})


def test_publish_single_object_requires_id_in_attributes(tmp_path):
    with pytest.raises(InvalidSimScenarioException, match="object_attributes.*item.*ID.*attributes"):
        _load(tmp_path, {"object_attributes": {"item": []}}, {"item": {"single": True}})


@pytest.mark.parametrize("objects, reason", [
    ({}, "unknown object type"),
    ({"item": {"single": True, "attributes": {"price": {"copy": "cost"}}}}, "unknown attribute 'price'"),
    ({"item": {"single": True, "created_by": "Start_Item"}}, "unknown attribute 'price'"),
])
def test_publish_object_attribute_must_be_known_for_its_type(tmp_path, objects, reason):
    received = {"objects": ["order"], "object_attributes": {"order": ["price"]}}
    with pytest.raises(InvalidSimScenarioException, match=f"Warehouse.*object_attributes.*item.*{reason}"):
        _load(tmp_path, {"attributes": ["item"], "object_attributes": {"item": ["price"]}}, objects, received)


@pytest.mark.parametrize("mapping", [{}, {"item": ["price"]}])
def test_publish_object_attributes_conflict_with_object_type(tmp_path, mapping):
    with pytest.raises(InvalidSimScenarioException, match=r"Warehouse.*publish\[0\].object_attributes.*object_type"):
        _load(tmp_path, {"object_attributes": mapping}, object_type="item")
