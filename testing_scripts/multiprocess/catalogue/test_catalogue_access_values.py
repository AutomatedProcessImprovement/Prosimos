"""
A process's final report gives a catalogue object's values only if the process may use that catalogue
(catalogue_access); the combined OCEL file takes them from a process that may.
"""
import dataclasses
import json
import shutil
from datetime import datetime

import pytest
import pytz

from prosimos.exceptions import InvalidSimScenarioException
from prosimos.multiprocess.orchestrator.protocol import CreatedObject, EngineReport, Message
from prosimos.multiprocess.organization import setup
from prosimos.multiprocess.runner.config import SimulationConfig
from prosimos.multiprocess.runner.output import held_catalogue_objects
from prosimos.multiprocess.runner.run import run_multiprocess_simulation
from testing_scripts.multiprocess.scripted_engine import ScriptedEngine

MANAGEMENT = "testing_scripts/assets/order_management"
START = pytz.utc.localize(datetime(2023, 4, 3, 6))


def _shop(tmp_path, access, sales_orders=5, warehouse_change=None):
    """Order Management's Sales and Warehouse, without Packaging: Sales places sales_orders orders, and the Warehouse
    receives each order's products but doesn't look them up, so it needs no access to the product catalogue;
    access: the organization's catalogue_access, None for none; warehouse_change: changes the Warehouse's settings
    further, if given. Its simulation.json."""
    folder = tmp_path / "shop"
    shutil.copytree(MANAGEMENT, folder)
    shop = json.loads((folder / "shop.json").read_text())
    shop["processes"] = [process for process in shop["processes"] if process["name"] != "Packaging"]
    shop["processes"][0]["arrivals"] = sales_orders
    if access is not None:
        shop["catalogue_access"] = access
    (folder / "shop.json").write_text(json.dumps(shop))
    warehouse = json.loads((folder / "warehouse.json").read_text())
    warehouse["objects"]["item"]["attributes"]["product"] = {"copy": "product"}
    del warehouse["messages"]["publish"]
    if warehouse_change is not None:
        warehouse_change(warehouse)
    (folder / "warehouse.json").write_text(json.dumps(warehouse))
    return folder / "simulation.json"


def _products(engine_report):
    return {obj.id: obj.attributes for obj in engine_report.catalogue_objects if obj.object_type == "product"}


def _written_products(path):
    return {obj["id"]: obj["attributes"] for obj in json.loads(path.read_text())["objects"]
            if obj["type"] == "product"}


def test_a_process_without_access_reports_the_products_it_held_without_values(tmp_path):
    config = SimulationConfig.from_json(str(_shop(tmp_path, {"product": ["Sales"]})))
    report = run_multiprocess_simulation(config, ocel_out_path=tmp_path / "ocel.json")

    sales, warehouse = _products(report.engine_reports["Sales"]), _products(report.engine_reports["Warehouse"])
    assert warehouse and set(warehouse) <= set(sales)
    assert all(values == [] for values in warehouse.values())
    assert all({name for name, _, _ in values} == {"weight", "price"} for values in sales.values())
    # the combined file has Sales's values, though Warehouse held the products too
    written = _written_products(tmp_path / "ocel.json")
    assert set(written) == set(sales)
    assert all([value["name"] for value in written[product]] == [name for name, _, _ in sales[product]]
               for product in sales)


def test_an_object_only_processes_without_access_held_is_written_without_values(tmp_path):
    # Sales places no orders; a supplier outside the shop orders an iPad from the Warehouse
    supplier = ScriptedEngine("Supplier")
    supplier.publish_at(START, "ProductOrdered", product="Shop-product-iPad", order=supplier.create("order", 0),
                        customer="Shop-customer-c1")
    shop = SimulationConfig.from_json(str(_shop(tmp_path, {"product": ["Sales"]}, sales_orders=0)))
    config = dataclasses.replace(shop, extra_processes=["Supplier"])
    report = run_multiprocess_simulation(config, None, {"Supplier": supplier}, ocel_out_path=tmp_path / "ocel.json")

    assert _products(report.engine_reports["Warehouse"]) == {"Shop-product-iPad": []}
    assert _written_products(tmp_path / "ocel.json") == {"Shop-product-iPad": []}


def test_without_catalogue_access_every_process_reports_the_values(tmp_path):
    report = run_multiprocess_simulation(SimulationConfig.from_json(str(_shop(tmp_path, None))))

    warehouse = _products(report.engine_reports["Warehouse"])
    assert warehouse and all({name for name, _, _ in values} == {"weight", "price"} for values in warehouse.values())
    assert all(warehouse[product] == values for product, values in _products(report.engine_reports["Sales"]).items()
               if product in warehouse)


def test_the_combined_file_takes_the_values_of_a_process_with_access_whatever_the_order_of_the_reports():
    values = [("price", 10, START)]
    with_access = EngineReport(catalogue_objects=[CreatedObject("product", "Shop-product-a", values)])
    without = EngineReport(catalogue_objects=[CreatedObject("product", "Shop-product-a", [])])

    for reports in ([with_access, without], [without, with_access]):
        assert held_catalogue_objects([reports]) == [("product", "Shop-product-a", values)]



def test_an_engine_without_access_does_not_hold_the_catalogues_values(tmp_path, monkeypatch):
    given = {}  # process -> what the setup hands its engine

    class _Recorded(setup.ProsimosEngine):
        def __init__(self, spec, *args, **kwargs):
            given[spec.name] = kwargs
            super().__init__(spec, *args, **kwargs)

    monkeypatch.setattr(setup, "ProsimosEngine", _Recorded)
    config = SimulationConfig.from_json(str(_shop(tmp_path, {"product": ["Sales"]})))
    setup.set_up(config.organizations[0], config.start_datetime, config.seed)

    for process, held in (("Sales", True), ("Warehouse", False)):
        organization, timetable = given[process]["organization"], given[process]["timetable"]
        assert ("product" in organization.catalogues) is held
        assert ("product" in given[process]["catalogues"]) is held
        assert any(change.catalogue == "product" for change in organization.catalogue_changes) is held
        assert any(catalogue == "product" for catalogue, _ in timetable._changes) is held
        assert organization.hidden_catalogues == (() if held else ("product",))


def test_a_process_without_access_that_looks_its_catalogue_up_cant_use_it(tmp_path):
    def looks_up(warehouse):
        warehouse["objects"]["item"]["attributes"]["product"] = {"copy": "product", "catalogue": "product",
                                                                 "with": {"weight": "weight"}}

    config = SimulationConfig.from_json(str(_shop(tmp_path, {"product": ["Sales"]}, warehouse_change=looks_up)))
    with pytest.raises(InvalidSimScenarioException, match="Warehouse can't use catalogue 'product'"):
        setup.set_up(config.organizations[0], config.start_datetime, config.seed)


def test_a_process_without_access_cant_create_objects_of_its_catalogue(tmp_path):
    def creates(warehouse):
        warehouse["objects"]["product"]["created_by"] = "Start_Item"

    config = SimulationConfig.from_json(str(_shop(tmp_path, {"product": ["Sales"]}, warehouse_change=creates)))
    with pytest.raises(InvalidSimScenarioException, match="'product' is a catalogue of Shop"):
        setup.set_up(config.organizations[0], config.start_datetime, config.seed)


def test_a_process_without_access_keeps_every_unit_and_reports_only_its_organizations_products(tmp_path):
    # a supplier outside the shop orders two iPads and another organization's product from the Warehouse
    def many_products(warehouse):
        warehouse["objects"]["product"].pop("single")

    supplier = ScriptedEngine("Supplier")
    ordered = ["Shop-product-iPad", "Shop-product-iPad", "Wolt-product-iPad"]
    supplier.publish_at(START, "ProductOrdered", product=ordered, order=supplier.create("order", 0),
                        customer="Shop-customer-c1")
    shop = SimulationConfig.from_json(str(_shop(tmp_path, {"product": ["Sales"]}, 0, many_products)))
    config = dataclasses.replace(shop, extra_processes=["Supplier"])
    report = run_multiprocess_simulation(config, None, {"Supplier": supplier})

    items = [obj for obj in report.engine_reports["Warehouse"].created_objects if obj.object_type == "item"]
    assert [[value for name, value, _ in item.attributes if name == "product"] for item in items] == [[ordered]]
    assert report.engine_reports["Warehouse"].catalogue_objects == [CreatedObject("product", "Shop-product-iPad", [])]


@pytest.mark.parametrize("access", [{"product": ["Sales"]}, None])
def test_a_process_s_own_file_has_a_catalogue_object_s_values_only_if_it_may_use_the_catalogue(tmp_path, access):
    # a supplier outside the shop orders an iPad from the Warehouse, telling it a weight of its own
    def takes_the_weight(warehouse):
        warehouse["messages"]["consume"][0]["object_attributes"] = {"product": ["weight"]}

    supplier = ScriptedEngine("Supplier")
    order = supplier.create("order", 0)
    supplier.at(START, lambda now: [Message("ProductOrdered", {"product": "Shop-product-iPad", "order": order,
                                                               "customer": "Shop-customer-c1"},
                                            objects={"Shop-product-iPad": {"weight": 9.5}})])
    shop = SimulationConfig.from_json(str(_shop(tmp_path, access, 0, takes_the_weight)))
    config = dataclasses.replace(shop, extra_processes=["Supplier"])
    run_multiprocess_simulation(config, None, {"Supplier": supplier}, process_log_folder=tmp_path / "logs")

    written = _written_products(tmp_path / "logs" / "Warehouse.ocel.json")
    objects = json.loads((tmp_path / "logs" / "Warehouse.ocel.json").read_text())["objects"]
    assert [obj["id"] for obj in objects if obj["type"] == "product"] == ["Shop-product-iPad"]
    if access is None:
        # the catalogue's, from the start of the run
        start = "2023-04-03T06:00:00.000000Z"
        assert written == {"Shop-product-iPad": [{"name": "weight", "value": 0.483, "time": start},
                                                 {"name": "price", "value": 495, "time": start}]}
    else:
        # what it received, at the claim
        assert written == {"Shop-product-iPad": [{"name": "weight", "value": 9.5,
                                                  "time": "2023-04-03T06:00:00.000000Z"}]}
