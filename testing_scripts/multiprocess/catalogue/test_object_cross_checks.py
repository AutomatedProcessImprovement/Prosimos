import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from prosimos.exceptions import InvalidSimScenarioException
from prosimos.orchestration.catalogue.model import CatalogueObject, Reference
from prosimos.orchestration.config import Organization, ProcessSpec
from prosimos.orchestration.prosimos_engine import load_process

_MODEL = Path("testing_scripts/assets/order_management/warehouse.bpmn")
_PRODUCT = CatalogueObject("p1", (("weight", 3),))


def _load(tmp_path, objects, *, consume=None, drawn=(), catalogues=None, references=(), other_refs=()):
    settings = json.loads(_MODEL.with_suffix(".json").read_text())
    settings["objects"] = objects
    settings["object_attributes"] = [{"name": name, "type": "discrete", "values": [{"key": 1, "value": 1}]}
                                     for name in drawn]
    settings["messages"] = {"consume": [{"event_id": "Start_Item", "type": "Ordered", **(consume or {})}]}
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings))
    spec = ProcessSpec("Warehouse", str(_MODEL), str(path), references=references)
    other = ProcessSpec("Other", str(_MODEL), str(path), references=other_refs)
    shop = Organization("Shop", [other, spec], catalogues or {})
    return load_process(spec.bpmn_path, spec.json_path, None, datetime(2026, 1, 1, tzinfo=timezone.utc),
                        process=spec.name, organization=shop)


def test_created_received_and_picked_types_are_held(tmp_path):
    objects = {"order": {"created_by": "Start_Item", "attributes": {"cost": {"sum": "price", "of": "item"}},
                         "o2o": {"product": {"qualifier": "contains"}}}, "item": {}, "product": {}}
    _load(tmp_path, objects, consume={"objects": ["item"]}, catalogues={"product": [_PRODUCT]},
          references=(Reference("chosen", "product", pick="uniform"),))


def test_type_without_source_is_rejected(tmp_path):
    with pytest.raises(InvalidSimScenarioException, match="Warehouse.*order.*never creates, receives or picks"):
        _load(tmp_path, {"order": {}})


@pytest.mark.parametrize("entry, reason", [
    ({"attributes": {"cost": {"sum": "price", "of": "item"}}}, "cost.*of.*item"),
    ({"o2o": {"item": {"qualifier": "contains"}}}, "o2o.*item"),
])
def test_object_target_must_be_held(tmp_path, entry, reason):
    with pytest.raises(InvalidSimScenarioException, match=f"Warehouse.*order.*{reason}.*never holds"):
        _load(tmp_path, {"order": {"created_by": "Start_Item", **entry}})


def test_catalogue_type_can_be_received_but_cannot_be_created(tmp_path):
    catalogues = {"product": [_PRODUCT]}
    _load(tmp_path, {"product": {"single": True}}, consume={"objects": ["product"]}, catalogues=catalogues,
          other_refs=(Reference("chosen", "product", pick="uniform"),))
    error = "Warehouse.*product.*created_by.*is a catalogue of Shop; its objects are picked or received, not created"
    with pytest.raises(InvalidSimScenarioException, match=error):
        _load(tmp_path, {"product": {"created_by": "Start_Item"}}, catalogues=catalogues,
              references=(Reference("chosen", "product", pick="uniform"),))


@pytest.mark.parametrize("kwargs", [
    {"drawn": ["weight"]},
    {"consume": {"copy": {"weight": "mass"}}},
    {"consume": {"append": {"weight": "mass"}}},
    {"consume": {"aggregate": {"weight": {"sum": "mass"}}}},
    {"catalogues": {"product": [_PRODUCT]},
     "references": (Reference("chosen", "product", pick="uniform", with_attributes=(("weight", "weight"),)),)},
])
def test_type_name_conflicts_with_case_attribute(tmp_path, kwargs):
    with pytest.raises(InvalidSimScenarioException, match="Warehouse.*weight.*case attribute"):
        _load(tmp_path, {"weight": {"created_by": "Start_Item"}}, **kwargs)
