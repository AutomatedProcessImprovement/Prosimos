"""
Object-to-object links in OCEL.
"""
import pytest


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
