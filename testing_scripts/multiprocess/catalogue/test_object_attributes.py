import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from prosimos.exceptions import InvalidSimScenarioException
from prosimos.orchestration.catalogue.model import CatalogueObject, CataloguePool, GrowingCatalogue
from prosimos.orchestration.config import Organization, ProcessSpec, SimulationConfig
from prosimos.orchestration.prosimos_engine import load_process
from prosimos.orchestration.simulation import run_multiprocess_simulation

_SALES = Path("testing_scripts/assets/order_management/sales.bpmn")
_START = datetime(2026, 1, 1, tzinfo=timezone.utc)
_PRODUCTS = [CatalogueObject("p1", (("weight", 2),)), CatalogueObject("p2", (("weight", 3),))]


def _process(tmp_path, source):
    settings = json.loads(_SALES.with_suffix(".json").read_text())
    del settings["messages"]
    settings["objects"] = {"order": {"created_by": "Start", "attributes": {"product": source}}}
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings))
    return ProcessSpec("Sales", str(_SALES), str(path), arrivals=1)


@pytest.mark.parametrize("source", [
    {"pick": "parts", "how": {"weights": {"p2": 1}}, "with": {"mass": "weight"}},
    {"copy": "chosen", "catalogue": "parts", "with": {"mass": "weight"}},
    {"copy": "unrelated"},
])
def test_loads_object_attribute_with_organization_catalogues(tmp_path, source):
    spec = _process(tmp_path, source)
    shop = Organization("Shop", [spec], {"parts": _PRODUCTS})
    run_multiprocess_simulation(SimulationConfig([shop], _START, seed=1))


@pytest.mark.parametrize("source", [{"pick": "parts"}, {"pick": "parts", "how": "uniform"}])
def test_loads_uniform_pool_pick(tmp_path, source):
    spec = _process(tmp_path, source)
    shop = Organization("Shop", [spec], {"parts": CataloguePool(2)})
    run_multiprocess_simulation(SimulationConfig([shop], _START, seed=1))


@pytest.mark.parametrize("source, catalogues, access, reason", [
    ({"pick": "unknown"}, {}, {}, "pick.*unknown catalogue"),
    ({"pick": "parts"}, {"parts": _PRODUCTS}, {"parts": ["Other"]}, "pick.*can't use catalogue"),
    ({"pick": "parts", "how": {"weights": {"missing": 1}}}, {"parts": _PRODUCTS}, {}, "how.weights.*missing"),
    ({"pick": "parts", "with": {"mass": "weight"}}, {"parts": [*_PRODUCTS, CatalogueObject("p3")]}, {},
     "with.*weight.*not every object"),
    ({"pick": "parts"}, {"parts": GrowingCatalogue()}, {}, "pick.*growing catalogue"),
    ({"pick": "parts", "how": {"weights": {"parts-1": 1}}}, {"parts": CataloguePool(2)}, {}, "how.weights.*pool"),
    ({"copy": "chosen", "catalogue": "parts", "with": {"mass": "weight"}}, {}, {}, "catalogue.*unknown catalogue"),
    ({"copy": "chosen", "catalogue": "parts", "with": {"mass": "weight"}}, {"parts": _PRODUCTS}, {"parts": ["Other"]},
     "catalogue.*can't use catalogue"),
    ({"copy": "chosen", "catalogue": "parts", "with": {"cost": "price"}}, {"parts": _PRODUCTS}, {},
     "with.*price.*not every object"),
])
def test_object_attribute_catalogue_load_errors(tmp_path, source, catalogues, access, reason):
    spec = _process(tmp_path, source)
    shop = Organization("Shop", [spec], catalogues, catalogue_access=access)
    error = rf"Invalid 'objects' section:.*Sales.*order.*attributes.*product.*{reason}"
    with pytest.raises(InvalidSimScenarioException, match=error):
        load_process(spec.bpmn_path, spec.json_path, spec.arrivals, _START, process=spec.name, organization=shop)
