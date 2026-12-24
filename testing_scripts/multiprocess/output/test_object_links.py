"""
Object-to-object links in OCEL.
"""
import json
from datetime import datetime

import pytest
import pytz

from prosimos.exceptions import InvalidSimScenarioException
from prosimos.orchestration.config import ProcessSpec
from prosimos.orchestration.prosimos_engine import ProsimosEngine

ASSETS = "testing_scripts/assets/messaging"
START = pytz.utc.localize(datetime(2024, 1, 1, 9))


def _related(ocel, object_type):
    """Object id -> [(object id, qualifier)] of every object of the type."""
    return {obj["id"]: [(link["objectId"], link["qualifier"]) for link in obj["relationships"]]
            for obj in ocel["objects"] if obj["type"] == object_type}


def test_every_package_contains_exactly_its_items(management_run, packed_items):
    # The package links the items its case claimed at Items received.
    _, _, ocel, _ = management_run

    packages = _related(ocel, "package")
    assert set(packages) >= set(packed_items)
    for package, links in packages.items():
        assert sorted(links) == sorted((item, "contains") for item in packed_items.get(package, []))
    assert any(len(links) > 1 for links in packages.values())


def test_pm4py_reads_the_object_links(management_run):
    pm4py = pytest.importorskip("pm4py")
    _, _, ocel, path = management_run

    read = pm4py.read_ocel2_json(str(path))

    assert len(read.o2o) == sum(len(obj["relationships"]) for obj in ocel["objects"])
    assert set(read.o2o["ocel:qualifier"]) == {"part of", "contains", "places", "is a"}


def test_an_o2o_key_must_be_a_non_empty_string(tmp_path):
    with open(f"{ASSETS}/orders_and_trucks.json") as file:
        settings = json.load(file)
    settings["messages"]["consume"][0]["o2o"] = ""
    (tmp_path / "orders.json").write_text(json.dumps(settings))
    spec = ProcessSpec("Orders", f"{ASSETS}/orders_and_trucks.bpmn", str(tmp_path / "orders.json"), 1)

    with pytest.raises(InvalidSimScenarioException, match=r"messages.consume\[0\]: 'o2o' must be a non-empty string"):
        ProsimosEngine(spec, START, None, seed=1)
