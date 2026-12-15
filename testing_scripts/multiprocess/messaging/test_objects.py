import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from prosimos.exceptions import InvalidSimScenarioException
from prosimos.messaging.parser.objects import ObjectTypeSettings, parse_objects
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
    with pytest.raises(InvalidSimScenarioException, match="Sales.*order.*unknown key 'quantity'.*allowed: created_by"):
        parse_objects({"order": {"quantity": 1}}, SALES, "Sales")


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
