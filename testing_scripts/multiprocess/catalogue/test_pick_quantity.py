"""
A pick with quantity (docs/catalogue.md, "Quantity"): the reference picks that many catalogue objects, each one
independently by the same rule, into a list, which the OCEL output links entry by entry.
"""
import dataclasses
import json
from collections import Counter

import pandas as pd
import pytest

from prosimos.multiprocess.organization.catalogue.model import QuantityFrom
from prosimos.multiprocess.organization.catalogue.picks import Pick, picks_of
from prosimos.multiprocess.runner.config import SimulationConfig
from prosimos.multiprocess.runner.run import run_multiprocess_simulation
from testing_scripts.multiprocess.catalogue.test_catalogue import management
from testing_scripts.multiprocess.catalogue.test_pick import CUSTOMER, CUSTOMERS, PRODUCTS_LIST
from testing_scripts.multiprocess.examples.test_order_management import CONFIG
from testing_scripts.multiprocess.orchestrator_settings import (catalogues_of, one_organization, processes_of,
                                                                read_configuration, set_up_organizations, settings_of,
                                                                write_configuration)

PRODUCT_PICK = {"catalogue": "product", "pick": "uniform", "as": "products"}
SALES = r"processes\[0\].references\[1\]"


def sales_picking(tmp_path, products, orders=100):
    """Sales alone. Fan out by item count so the run without a product pick sends as many messages."""
    path = management(tmp_path, catalogues={"customer": CUSTOMERS, "product": PRODUCTS_LIST},
                      references={"Sales": [{**CUSTOMER, "pick": "uniform"}, *([products] if products else [])]})
    with open(CONFIG.replace("simulation.json", "sales.json")) as file:
        sales = json.load(file)
    sales["messages"]["publish"][0]["fan_out"] = {"case_attribute": "item_count"}
    order = sales["objects"]["order"]
    order.pop("attributes")
    if products:
        order["o2o"]["product"] = {"qualifier": "contains"}
        sales["objects"]["product"] = {"qualifier": "products"}
    else:
        del sales["objects"]["product"]
    (tmp_path / "sales.json").write_text(json.dumps(sales))
    top, organizations = read_configuration(path)
    next(process for process in organizations["Shop"]["processes"] if process["name"] == "Sales")["json_path"] = \
        str(tmp_path / "sales.json")
    config = SimulationConfig.from_json(write_configuration(tmp_path, organizations, **top))
    [sales_spec] = [spec for spec in processes_of(config) if spec.name == "Sales"]
    shop = one_organization([dataclasses.replace(sales_spec, arrivals=orders)], catalogues_of(config))
    return dataclasses.replace(config, organizations=shop, consumer_groups=None)


def _run(tmp_path, products, name="log"):
    report = run_multiprocess_simulation(sales_picking(tmp_path, products), tmp_path / f"{name}.csv",
                                         ocel_out_path=tmp_path / f"{name}.json")
    with open(tmp_path / f"{name}.json") as file:
        return report, pd.read_csv(tmp_path / f"{name}.csv"), json.load(file)


def at_creation(log, process, attribute):
    """Case id -> the value its attribute was created with: in its first row of the CSV log, as no message comes
    before; a list is read from its JSON text."""
    rows = log[log["process"] == process].drop_duplicates("case_id")
    return {case: json.loads(value) if isinstance(value, str) and value.startswith("[") else value
            for case, value in zip(rows["case_id"], rows[attribute])}


def test_a_fixed_quantity_picks_that_many_ids_into_a_list():
    pick = Pick("products", ["a", "b", "c"], None, seed=1, process="P", quantity=2)

    picked = [pick.get_next_value() for _ in range(100)]

    assert all(len(value) == 2 and set(value) <= {"a", "b", "c"} for value in picked)


def test_each_pick_is_independent_so_an_id_can_come_more_than_once():
    pick = Pick("products", ["a", "b"], None, seed=1, process="P", quantity=5)

    assert any(len(set(pick.get_next_value())) < 5 for _ in range(10))  # five picks among two ids repeat one


def test_a_quantity_of_0_picks_an_empty_list():
    assert Pick("products", ["a", "b"], None, seed=1, process="P", quantity=0).get_next_value() == []


def test_the_picks_follow_the_weights_over_many_cases():
    pick = Pick("products", ["a", "b", "c"], [3, 1, 1], seed=1, process="P", quantity=3)

    shares = Counter(product for _ in range(10000) for product in pick.get_next_value())

    assert {product: round(count / 30000, 2) for product, count in shares.items()} == {"a": 0.6, "b": 0.2, "c": 0.2}


def test_without_quantity_a_pick_gives_a_single_value_as_before():
    with_quantity = Pick("product", ["a", "b", "c"], [3, 1, 1], seed=1, process="P", quantity=1)
    without = Pick("product", ["a", "b", "c"], [3, 1, 1], seed=1, process="P")

    # the same draws; with quantity each is a list of one
    assert [[without.get_next_value()] for _ in range(20)] == [with_quantity.get_next_value() for _ in range(20)]


class _Drawn:
    """A case attribute the engine draws, standing in for Prosimos's CaseAttribute."""

    def __init__(self, name, values):
        self.name, self._values = name, iter(values)

    def get_next_value(self):
        return next(self._values)


def test_a_quantity_read_from_an_attribute_takes_the_value_drawn_for_the_same_case():
    items = _Drawn("items", [3, 1, 4])
    pick = Pick("products", ["a", "b"], None, seed=1, process="P", quantity=QuantityFrom("items"))
    pick.read_quantity_from(items)

    # the engine draws items, then the pick, for each case in turn
    drawn = [(items.get_next_value(), pick.get_next_value()) for _ in range(3)]

    assert [(quantity, len(products)) for quantity, products in drawn] == [(3, 3), (1, 1), (4, 4)]


def test_a_quantity_attribute_without_a_whole_number_picks_one_with_one_warning(monkeypatch, tmp_path):
    warnings = []
    monkeypatch.setattr("prosimos.multiprocess.organization.catalogue.picks.warning_logger.add_warning",
                        warnings.append)
    items = _Drawn("item_count", [2.5, -1])
    config = sales_picking(tmp_path, {**PRODUCT_PICK, "quantity": {"case_attribute": "item_count"}})
    _, pick = picks_of(processes_of(config)[0], config.seed, catalogues_of(config), None,
                       settings_of(config)[0].name)
    pick.read_quantity_from(items)

    picked = [(items.get_next_value(), pick.get_next_value())[1] for _ in range(2)]

    assert [len(products) for products in picked] == [1, 1]
    assert warnings == [
        "item_count is 2.5, no whole number of at least 0; the product pick (reference 2 of Sales) picks one"
    ]


# in a run: Sales picks one product per item, the quantity read from item_count, which sales.json draws

@pytest.fixture(scope="module")
def picking_run(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("pick_quantity"), {**PRODUCT_PICK, "quantity": {"case_attribute": "item_count"}})


def test_every_order_picks_as_many_products_as_it_has_items(picking_run):
    _, log, _ = picking_run

    items, products = at_creation(log, "Sales", "item_count"), at_creation(log, "Sales", "products")

    assert len(products) == 100
    ids = {f"Organization-product-{product['id']}" for product in PRODUCTS_LIST}
    assert all(len(products[order]) == items[order] and set(products[order]) <= ids for order in products)


def test_an_order_links_each_product_it_picked(picking_run):
    report, log, ocel = picking_run
    by_case = at_creation(log, "Sales", "products")
    products = {join.object_id: by_case[join.case_id] for join in report.object_links["Sales"][0]
                if join.object_type == "order"}
    assert len(products) == 100

    for order in (obj for obj in ocel["objects"] if obj["type"] == "order"):
        assert [link["objectId"] for link in order["relationships"] if link["qualifier"] == "contains"] == list(
            dict.fromkeys(products[order["id"]]))  # a product it picked twice once
    place_order = next(event for event in ocel["events"] if event["type"] == "place order")
    [order] = [link["objectId"] for link in place_order["relationships"] if link["qualifier"] == "order"]
    assert [link["objectId"] for link in place_order["relationships"] if link["qualifier"] == "products"] == list(
        dict.fromkeys(products[order]))


def test_the_list_is_a_column_of_the_log(picking_run):
    report, log, _ = picking_run

    sales = log[log["process"] == "Sales"].groupby("case_id").first()

    # in the order picked, with a product picked twice twice; the case's links hold each product once
    joined = {}
    for join in report.object_links["Sales"][0]:
        if join.object_type == "product":
            joined.setdefault(join.case_id, []).append(join.object_id)
    assert len(sales) == 100
    assert all(list(dict.fromkeys(json.loads(value))) == joined[case] and len(json.loads(value)) == count
               for case, value, count in zip(sales.index, sales["products"], sales["item_count"]))


def test_a_quantity_pick_doesnt_change_the_rest_of_the_run(tmp_path, picking_run):
    _, picking, _ = picking_run
    _, plain, _ = _run(tmp_path, None, "plain")

    pd.testing.assert_frame_equal(picking.drop(columns="products"), plain)


# load errors

@pytest.mark.parametrize("products, problem", [
    ({**PRODUCT_PICK, "quantity": -1}, r'quantity must be a whole number of at least 0 or \{"case_attribute": <case '
                                r"attribute>\}, got -1"),
    ({**PRODUCT_PICK, "quantity": 2.5}, "quantity must be a whole number of at least 0"),
    ({**PRODUCT_PICK, "quantity": "3"}, "quantity must be a whole number of at least 0"),
    ({**PRODUCT_PICK, "quantity": True}, "quantity must be a whole number of at least 0"),
    ({**PRODUCT_PICK, "quantity": {"case_attribute": "lines"}},
     "quantity reads 'lines', which process Sales doesn't draw in its case_attributes; the quantity is read when the "
     "case is created"),
])
def test_an_invalid_quantity_is_rejected(tmp_path, products, problem):
    with pytest.raises(ValueError, match=rf"{SALES} {problem}"):
        set_up_organizations(sales_picking(tmp_path, products))


def test_a_quantity_object_with_another_key_is_rejected(tmp_path):
    with pytest.raises(ValueError, match=r"processes\[0\].references\[1\].quantity: unknown key 'attribute'; allowed: "
                                         r"case_attribute$"):
        set_up_organizations(sales_picking(tmp_path, {**PRODUCT_PICK, "quantity": {"attribute": "items"}}))
