"""
with (docs/catalogue.md, "With"): a picking reference gives the case starting values from the objects it picked,
as {attribute: source}: a plain name copies the picked object's attribute, under any name; {function: attribute}
computes over the picked objects, as aggregate does over messages. An object attribute's with gives them from the
object its value names when the object gets it: copied from the message that starts the case, or drawn.
"""
import dataclasses
import json

import pytest

from prosimos.multiprocess.messaging.parser.objects import parse_objects
from prosimos.multiprocess.organization.catalogue.model import CatalogueObject, Computed
from prosimos.multiprocess.organization.catalogue.picks import Brought, Pick
from prosimos.multiprocess.organization.settings import Organization, ProcessSpec
from prosimos.multiprocess.runner.config import SimulationConfig
from prosimos.multiprocess.runner.run import run_multiprocess_simulation
from testing_scripts.multiprocess.catalogue.test_catalogue import management
from testing_scripts.multiprocess.catalogue.test_pick import (CUSTOMER, CUSTOMERS, POOL, PRODUCTS_LIST, RATED,
                                                              picking_loans, run, starting_values)
from testing_scripts.multiprocess.catalogue.test_pick_quantity import PRODUCT_PICK, SALES, at_creation, sales_picking
from testing_scripts.multiprocess.examples.test_order_management import CONFIG
from testing_scripts.multiprocess.messaging.test_collect import START, at
from testing_scripts.multiprocess.orchestrator_settings import (catalogues_of, one_organization, processes_of,
                                                                set_up_organizations, short)
from testing_scripts.multiprocess.scripted_engine import ScriptedEngine

PRICE = {obj["id"]: obj["attributes"]["price"] for obj in PRODUCTS_LIST}


def _brought(pick, catalogue, with_attributes):
    """The values with gives the next case: the pick draws, then what it brings, in order, as the engine draws them."""
    values = {obj.id: dict(obj.attributes) for obj in catalogue}
    brought = [Brought(name, pick, {object_id: attributes[source.source if isinstance(source, Computed) else source]
                                    for object_id, attributes in values.items()},
                       source.function if isinstance(source, Computed) else None)
               for name, source in with_attributes]
    picked = pick.get_next_value()
    return picked, {bringing.name: bringing.get_next_value() for bringing in brought}


# copy

def test_a_plain_name_copies_the_attribute_and_may_rename_it(tmp_path):
    config = picking_loans(tmp_path, 200, RATED, "uniform")
    [loans] = processes_of(config)
    reference = dataclasses.replace(loans.references[0], with_attributes=(("segment", "segment"), ("credit", "limit")))
    config = dataclasses.replace(config,
                                 organizations=one_organization([dataclasses.replace(loans, references=(reference,))],
                                                                catalogues_of(config)))

    _, log, _ = run(config, tmp_path)

    rated = {obj.id: dict(obj.attributes) for obj in RATED}
    values = starting_values(log, "Loans").values()
    assert len(values) == 200
    assert all(case["segment"] == rated[short(case["buyer"])]["segment"]
               and case["credit"] == rated[short(case["buyer"])]["limit"] and "limit" not in case for case in values)


# functions

THREE = [CatalogueObject(object_id, (("price", price), ("name", object_id))) for object_id, price in
         (("a", 10), ("b", 2.5), ("c", 4))]
ALL_FOUR = (("total", Computed("sum", "price")), ("lines", Computed("count", "price")),
            ("cheapest", Computed("min", "price")), ("dearest", Computed("max", "price")))


def test_the_functions_over_a_list_pick_count_a_repeated_object_each_time():
    pick = Pick("products", ["a", "b", "c"], [1, 1, 1], seed=1, process="P", quantity=4)

    picked, values = next((picked, values) for picked, values in (_brought(pick, THREE, ALL_FOUR) for _ in range(20))
                          if len(set(picked)) < 4)  # one with a repeat

    prices = [dict(dict((obj.id, obj.attributes) for obj in THREE)[object_id])["price"] for object_id in picked]
    assert values == {"total": sum(prices), "lines": 4, "cheapest": min(prices), "dearest": max(prices)}


def test_a_sum_of_whole_numbers_stays_whole_and_others_add_up_in_any_order():
    # as aggregate: a sum of whole numbers is a whole number; any other is rounded once, at the end
    whole = Pick("products", ["a", "c"], None, seed=1, process="P", quantity=3)
    assert isinstance(_brought(whole, THREE, ALL_FOUR[:1])[1]["total"], int)
    prices = {"x": 1.2, "y": 0.8, "z": 2.1}

    class Picked:  # a pick that picked these, in this order
        def __init__(self, last):
            self.last = last

    assert {Brought("total", Picked(order), prices, "sum").get_next_value()
            for order in (["x", "y", "z"], ["z", "y", "x"], ["y", "x", "z"])} == {4.1}


def test_over_no_objects_a_sum_and_a_count_are_0_and_a_min_and_a_max_have_no_value():
    pick = Pick("products", ["a"], None, seed=1, process="P", quantity=0)

    assert _brought(pick, THREE, ALL_FOUR) == ([], {"total": 0, "lines": 0, "cheapest": None, "dearest": None})


def test_a_function_on_a_single_pick_works_over_the_one_object():
    pick = Pick("product", ["a", "b", "c"], None, seed=1, process="P")

    picked, values = _brought(pick, THREE, ALL_FOUR)

    price = dict(dict((obj.id, obj.attributes) for obj in THREE)[picked])["price"]
    assert values == {"total": price, "lines": 1, "cheapest": price, "dearest": price}


# in a run: each order picks one product per item and starts with their total price

@pytest.fixture(scope="module")
def priced_run(tmp_path_factory):
    path = tmp_path_factory.mktemp("with")
    return run(sales_picking(path, {**PRODUCT_PICK, "quantity": {"case_attribute": "item_count"},
                                    "with": {"price": {"sum": "price"}, "dearest": {"max": "price"}}}), path)


def test_every_order_starts_with_the_sum_of_its_products_prices(priced_run):
    report, log, _ = priced_run

    products, prices = at_creation(log, "Sales", "products"), at_creation(log, "Sales", "price")
    dearest = at_creation(log, "Sales", "dearest")

    assert len(products) == 100
    assert any(len(set(picked)) < len(picked) for picked in products.values())  # some order repeats a product
    assert all(prices[order] == pytest.approx(sum(PRICE[short(product)] for product in products[order]))
               and dearest[order] == max(PRICE[short(product)] for product in products[order]) for order in products)
    # a normal case value from then on: a column of the log
    sales = log[log["process"] == "Sales"]
    assert all(value == pytest.approx(prices[case]) for case, value in zip(sales["case_id"], sales["price"]))


def test_a_computed_with_doesnt_change_the_picks_or_the_rest_of_the_run(tmp_path, priced_run):
    _, priced, _ = priced_run
    _, plain, _ = run(sales_picking(tmp_path, {**PRODUCT_PICK, "quantity": {"case_attribute": "item_count"}}), tmp_path,
                      "plain")

    assert priced.drop(columns=["price", "dearest"]).equals(plain)


def test_order_management_spells_its_with_as_an_object():
    [warehouse] = [spec for spec in processes_of(SimulationConfig.from_json(CONFIG)) if spec.name == "Warehouse"]

    with open(warehouse.json_path) as file:
        settings = json.load(file)
    objects = parse_objects(settings["objects"], warehouse.bpmn_path, warehouse.name, messages=settings["messages"])
    [item] = [obj for obj in objects if obj.name == "item"]
    assert dict(item.attributes)["product"].with_attributes == (("weight", "weight"), ("price", "price"))


# load errors

def test_a_plain_copy_on_a_list_pick_is_rejected(tmp_path):
    with pytest.raises(ValueError, match=rf"{SALES} copies \['price'\] on a pick with quantity; a list pick needs a "
                                         r'function over the picked objects, e.g. \{"sum": "price"\}'):
        set_up_organizations(sales_picking(tmp_path, {**PRODUCT_PICK, "quantity": 3,
                                                      "with": {"price": "price", "total": {"sum": "price"}}}))


@pytest.mark.parametrize("function", ["sum", "min", "max"])
def test_a_sum_min_or_max_of_an_attribute_that_isnt_a_number_is_rejected(tmp_path, function):
    products = json.loads(json.dumps(PRODUCTS_LIST))
    products[2]["attributes"]["price"] = "39.99"  # text, not a number

    path = management(tmp_path, catalogues={"customer": CUSTOMERS, "product": products},
                       references={"Sales": [{**CUSTOMER, "pick": "uniform"},
                                              {**PRODUCT_PICK, "quantity": 3, "with": {"price": {function: "price"}}}]})

    with pytest.raises(ValueError, match=rf"{SALES} with sums, or takes the min or max of, \['price'\], which not "
                                         r"every object of catalogue 'product' has as a number"):
        set_up_organizations(SimulationConfig.from_json(path))


def test_a_count_of_an_attribute_that_isnt_a_number_is_allowed(tmp_path):
    # count only needs the attribute to be there
    customers = [{"id": customer["id"], "attributes": {"region": "north"}} for customer in CUSTOMERS]
    path = management(tmp_path, catalogues={"customer": customers},
                       references={"Sales": [{**CUSTOMER, "pick": "uniform", "with": {"regions": {"count": "region"}}}]})

    SimulationConfig.from_json(path)


POOL_OF_TEXT = {"size": 10, "attributes": [{"name": "segment", "type": "discrete",
                                             "values": [{"key": "retail", "value": 0.8},
                                                        {"key": "business", "value": 0.2}]}]}


def test_a_sum_of_a_pool_attribute_that_draws_text_is_rejected(tmp_path):
    path = management(tmp_path, catalogues={"customer": POOL_OF_TEXT},
                       references={"Sales": [{**CUSTOMER, "pick": "uniform", "with": {"segments": {"max": "segment"}}}]})

    with pytest.raises(ValueError, match=r"processes\[0\].references\[0\] with sums, or takes the min or max of, "
                                         r"\['segment'\], which not every object of catalogue 'customer' has as a number"):
        set_up_organizations(SimulationConfig.from_json(path))


def test_a_sum_of_a_pool_attribute_that_draws_numbers_is_allowed(tmp_path):
    path = management(tmp_path, catalogues={"customer": {"size": 10, "attributes": list(POOL.attributes)}},
                       references={"Sales": [{**CUSTOMER, "pick": "uniform",
                                              "with": {"limit": {"sum": "credit_limit"}}}]})

    SimulationConfig.from_json(path)


# with for a received value: an object attribute's with

PRODUCT_OBJECTS = [CatalogueObject(obj["id"], tuple(obj["attributes"].items())) for obj in PRODUCTS_LIST]
WEIGHT = {obj["id"]: obj["attributes"]["weight"] for obj in PRODUCTS_LIST}


def product_orders(tmp_path, sent, changes=()):
    """Send one product per order to the example Warehouse, ten minutes apart."""
    config = SimulationConfig.from_json(CONFIG)
    [warehouse] = [spec for spec in processes_of(config) if spec.name == "Warehouse"]
    shop = Organization("Shop", [warehouse], {"product": PRODUCT_OBJECTS}, tuple(changes))
    picking = ScriptedEngine("Picking")
    for number, product in enumerate(sent):
        picking.publish_at(at(f"09:{10 * number:02}"), "ProductOrdered", order=picking.create("order", number),
                           customer="c1", product=product)
    return run_multiprocess_simulation(SimulationConfig([shop], START, 1, extra_processes=["Picking"]),
                                       tmp_path / "log.csv", {"Picking": picking}, ocel_out_path=tmp_path / "log.json")


def created(report, kind):
    """Values on each object at creation and the time it joined the case."""
    joined = {join.object_id: join.at for joins, *_ in report.object_links.values()
              for join in joins if join.object_type == kind}
    return {obj.id: ({name: value for name, value, time in obj.attributes if time == joined[obj.id]}, joined[obj.id])
            for obj in report.created_objects if obj.object_type == kind}


def test_an_item_started_by_a_message_naming_its_product_gets_its_weight_and_price_at_creation(tmp_path):
    sent = ["Kindle", "iPad", "Kindle", "Echo Dot"]
    report = product_orders(tmp_path, sent)

    items = created(report, "item")
    assert sorted(values["product"] for values, _ in items.values()) == sorted(sent)
    assert all(values["weight"] == WEIGHT[values["product"]] and values["price"] == PRICE[values["product"]]
               for values, _ in items.values())
    with open(tmp_path / "log.json") as file:
        objects = {obj["id"]: obj for obj in json.load(file)["objects"] if obj["type"] == "item"}
    # written on the item, at its creation
    assert all({(value["name"], value["value"]) for value in objects[item]["attributes"]} ==
               {("product", values["product"]), ("weight", WEIGHT[values["product"]]), ("price", PRICE[values["product"]])}
               for item, (values, _) in items.items())


def test_a_received_catalogue_id_stays_the_senders_and_brings_none_of_the_receivers_values(tmp_path):
    # Picking, outside Shop, sends a partner's Kindle, then Shop's: only Shop's is one of Shop's products
    report = product_orders(tmp_path, ["Partner-product-Kindle", "Shop-product-Kindle"])

    items = sorted(list(values.items()) for values, _ in created(report, "item").values())
    assert items == [[("product", "Partner-product-Kindle")],
                     [("product", "Shop-product-Kindle"), ("weight", WEIGHT["Kindle"]), ("price", PRICE["Kindle"])]]
    assert [warning for warning in report.engine_reports["Warehouse"].warnings if "not in catalogue" in warning] == [
        "case 0 at Start_Item: product is 'Partner-product-Kindle', which is not in catalogue product; the item's "
        "weight, price are left unset"]


def test_a_drawn_value_brings_its_object_attributes_at_creation(tmp_path):
    # Sales draws each order's city in its case_attributes; a city catalogue gives the order its city's region
    regions = {"Tartu": "south", "Tallinn": "north", "Tapa": "north", "Pärnu": "west"}
    cities = [CatalogueObject(city, (("region", region),)) for city, region in regions.items()]
    with open("testing_scripts/assets/messaging/sales.json") as file:
        settings = json.load(file)
    settings["objects"] = {"order": {"created_by": "Start", "single": True, "attributes": {
        "city": {"copy": "city", "catalogue": "city", "with": {"region": "region"}}}}}
    path = tmp_path / "sales.json"
    path.write_text(json.dumps(settings))
    sales = ProcessSpec("Sales", "testing_scripts/assets/messaging/sales.bpmn", str(path), 20)
    shop = Organization("Shop", [sales], {"city": cities})

    report = run_multiprocess_simulation(SimulationConfig([shop], START, 1), tmp_path / "log.csv")

    orders = [values for values, _ in created(report, "order").values()]
    assert len(orders) == 20 and len({order["city"] for order in orders}) > 1
    assert all(order["region"] == regions[order["city"]] for order in orders)
