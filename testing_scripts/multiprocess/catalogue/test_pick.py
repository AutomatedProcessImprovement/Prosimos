"""
Picking (docs/catalogue.md, "Pick" and "Pool"): with pick, a reference chooses the
catalogue object of each case when the case is created, "uniform" or by weights; a catalogue can also be a pool,
its objects generated with attributes drawn at the start, of which only the referred ones are written.
"""
import dataclasses
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest
import pytz

from prosimos.orchestration.catalogue.model import CatalogueObject, CataloguePool, Reference
from prosimos.orchestration.catalogue.picks import Pick, drawn_catalogues
from prosimos.orchestration.config import ProcessSpec, SimulationConfig
from prosimos.orchestration.simulation import run_multiprocess_simulation
from testing_scripts.multiprocess.catalogue.test_catalogue import config_with, management
from testing_scripts.multiprocess.examples.test_order_management import CONFIG as MANAGEMENT, order_management_config
from testing_scripts.multiprocess.order_management_old_form import CONFIG
from testing_scripts.multiprocess.orchestrator_settings import one_organization

ASSETS = Path("testing_scripts/assets")
LOANS = (str(ASSETS / "LoanApp_sequential_9-5.bpmn"), str(ASSETS / "LoanApp_arrival_fix_10.json"))  # no case attributes
START = pytz.utc.localize(datetime(2022, 6, 21, 9))
LOAN_START = "sid-5B223415-80B9-41F6-BECB-D8D724DDB9F5"
POOL = CataloguePool(1500, (
    {"name": "segment", "type": "discrete",
     "values": [{"key": "retail", "value": 0.8}, {"key": "business", "value": 0.2}]},
    {"name": "credit_limit", "type": "continuous",
     "values": {"distribution_name": "norm",
                "distribution_params": [{"value": 5000}, {"value": 1000}, {"value": 1000}, {"value": 9000}]}}))
THREE = [CatalogueObject("c1"), CatalogueObject("c2"), CatalogueObject("c3")]


def loans_config(cases, catalogue, pick, seed=1, with_attributes=()):
    """Old-form Loans for growing catalogues only."""
    return SimulationConfig(one_organization([
        ProcessSpec("Loans", *LOANS, cases, "loan", ocel_attributes=("customer", *with_attributes),
                    references=(Reference("customer", "customer", o2o="applies for", reverse=True, link_events=(),
                                          pick=pick,
                                          with_attributes=tuple((name, name) for name in with_attributes)),))],
        {"customer": catalogue}),
        START, seed)


def picking_loans(tmp_path, cases, catalogue, pick, seed=1, with_attributes=()):
    """Keep the picked customer in the log as buyer and link it to the loan in OCEL."""
    settings = json.loads(Path(LOANS[1]).read_text())
    settings["objects"] = {
        "loan": {"created_by": LOAN_START, "single": True,
                 "attributes": {name: {"copy": name} for name in ("customer", *with_attributes)},
                 "o2o": {"customer": {"qualifier": "applies for", "reverse": True}}},
        "customer": {"single": True, "link_events": []},
    }
    path = tmp_path / "loans.json"
    path.write_text(json.dumps(settings))
    reference = Reference(None, "customer", pick=pick, as_name="buyer",
                          with_attributes=tuple((name, name) for name in with_attributes))
    spec = ProcessSpec("Loans", LOANS[0], str(path), cases, references=(reference,))
    return SimulationConfig(one_organization([spec], {"customer": catalogue}), START, seed)


def run(config, tmp_path, name="log"):
    report = run_multiprocess_simulation(config, tmp_path / f"{name}.csv", ocel_out_path=tmp_path / f"{name}.json")
    with open(tmp_path / f"{name}.json") as file:
        return report, pd.read_csv(tmp_path / f"{name}.csv"), json.load(file)


def picked_customers(report, process):
    return {join.case: join.object_id for join in report.object_links[process][0] if join.object_type == "customer"}


def customers_of_cases(report, process):
    """Case id -> the customer it picked."""
    return {case_object.object_id: value for name, case_object in report.objects if name == process
            for attribute, value, _ in case_object.attributes if attribute == "customer"}


# Order Management

def test_order_management_picks_its_customer_and_sales_json_doesnt_draw_it(tmp_path):
    with open(ASSETS / "order_management" / "sales.json") as file:
        assert "customer" not in {attribute["name"] for attribute in json.load(file)["case_attributes"]}
    config = order_management_config(100)
    [shop] = config.organizations
    sales, *others = shop.processes
    customer, products = sales.references
    assert customer.catalogue == "customer" and customer.pick == "uniform"

    sales = dataclasses.replace(sales, references=(dataclasses.replace(customer, as_name="buyer"), products))
    shop = dataclasses.replace(shop, processes=[sales, *others])
    report, log, _ = run(dataclasses.replace(config, organizations=[shop]), tmp_path)

    customers = picked_customers(report, "Sales")
    assert len(customers) == 100 and set(customers.values()) <= {f"c{n}" for n in range(1, 16)}
    assert len(set(customers.values())) > 10  # uniform over 15
    # a normal case attribute from then on: a column of the log, and copied to items by ProductOrdered
    sales = log[log["process"] == "Sales"]
    assert sales["buyer"].notna().all() and set(sales["buyer"]) == set(customers.values())
    assert set(customers_of_cases(report, "Warehouse").values()) <= set(customers.values())


# weights

def test_weights_give_their_shares():
    pick = Pick("customer", ["c1", "c2", "c3"], [3, 1, 1], seed=1, process="P")

    shares = Counter(pick.get_next_value() for _ in range(30000))

    assert {customer: round(count / 30000, 2) for customer, count in shares.items()} == {"c1": 0.6, "c2": 0.2, "c3": 0.2}


def test_a_run_with_weights_picks_in_their_shares_and_never_an_id_left_out(tmp_path):
    catalogue = THREE + [CatalogueObject("c4")]
    report, _, _ = run(picking_loans(tmp_path, 1000, catalogue, (("c1", 3), ("c2", 1), ("c3", 1))), tmp_path)

    shares = Counter(picked_customers(report, "Loans").values())

    assert set(shares) == {"c1", "c2", "c3"}  # c4 has no weight
    assert abs(shares["c1"] / 1000 - 0.6) < 0.05 and abs(shares["c2"] / 1000 - 0.2) < 0.05


# pools

@pytest.fixture(scope="module")
def pool_run(tmp_path_factory):
    """2,000 loans, each picking its customer from a pool of 1,500."""
    tmp_path = tmp_path_factory.mktemp("pool")
    return run(picking_loans(tmp_path, 2000, POOL, "uniform"), tmp_path)


def test_a_pool_of_1500_with_2000_cases_writes_only_the_picked_customers(pool_run):
    report, _, ocel = pool_run

    picked = set(picked_customers(report, "Loans").values())
    written = {obj["id"]: obj for obj in ocel["objects"] if obj["type"] == "customer"}

    assert set(written) == picked
    assert 900 < len(picked) < 1300  # uniform: about 1500 * (1 - e^(-2000/1500)) = 1105 different customers
    assert picked <= {f"customer-{number}" for number in range(1, 1501)}
    for customer in written.values():
        attributes = {attribute["name"]: attribute["value"] for attribute in customer["attributes"]}
        assert attributes["segment"] in ("retail", "business") and 1000 <= attributes["credit_limit"] <= 9000
        assert customer["relationships"]  # each applies for at least one loan
    assert sum(len(customer["relationships"]) for customer in written.values()) == 2000


def test_a_pools_attributes_are_drawn_in_their_shares(pool_run):
    _, _, ocel = pool_run

    segments = Counter(attribute["value"] for obj in ocel["objects"] if obj["type"] == "customer"
                       for attribute in obj["attributes"] if attribute["name"] == "segment")

    assert abs(segments["retail"] / sum(segments.values()) - 0.8) < 0.04


def test_the_same_seed_gives_the_same_pool_and_the_same_picks(tmp_path):
    first, _, first_ocel = run(picking_loans(tmp_path, 300, POOL, "uniform"), tmp_path, "first")
    again, _, again_ocel = run(picking_loans(tmp_path, 300, POOL, "uniform"), tmp_path, "again")
    other, _, _ = run(picking_loans(tmp_path, 300, POOL, "uniform", seed=2), tmp_path, "other")

    def customers(ocel):
        return [obj for obj in ocel["objects"] if obj["type"] == "customer"]

    assert picked_customers(first, "Loans") == picked_customers(again, "Loans")
    assert customers(first_ocel) == customers(again_ocel)
    assert picked_customers(first, "Loans") != picked_customers(other, "Loans")


def test_the_pool_is_drawn_from_the_seed(tmp_path):
    def drawn(seed=1):
        return drawn_catalogues(picking_loans(tmp_path, 1, POOL, "uniform").organizations[0], seed)["customer"]

    pool = drawn()

    assert pool == drawn()
    assert pool != drawn(seed=2)
    assert [obj.id for obj in pool] == [f"customer-{number}" for number in range(1, 1501)]


def test_picking_doesnt_change_the_processs_other_draws(tmp_path):
    # the loans also draw a size from the engine's generator when a case is created, as the customer would be
    # drawn by case_attributes; the picks have a generator of their own, so the sizes and the rest of the log
    # are the same with and without the pick
    with open(LOANS[1]) as file:
        settings = json.load(file)
    settings["case_attributes"] = [{"name": "size", "type": "discrete",
                                    "values": [{"key": "small", "value": 0.5}, {"key": "large", "value": 0.5}]}]
    settings["objects"] = {"loan": {"created_by": LOAN_START, "single": True}}
    (tmp_path / "loans.json").write_text(json.dumps(settings))
    plain = ProcessSpec("Loans", LOANS[0], str(tmp_path / "loans.json"), 200)
    settings["objects"]["customer"] = {"single": True}
    picked = tmp_path / "picking.json"
    picked.write_text(json.dumps(settings))
    spec = dataclasses.replace(plain, json_path=str(picked),
                               references=(Reference(None, "customer", pick="uniform", as_name="buyer"),))
    _, with_pick, _ = run(SimulationConfig(one_organization([spec], {"customer": THREE}), START, 1), tmp_path, "with")
    _, without, _ = run(SimulationConfig(one_organization([plain], {"customer": THREE}), START, 1), tmp_path, "without")

    assert set(with_pick["buyer"]) == {"c1", "c2", "c3"} and "buyer" not in without
    assert set(without["size"]) == {"small", "large"}
    assert with_pick.drop(columns="buyer").equals(without)


# with

RATED = [CatalogueObject("c1", (("segment", "retail"), ("limit", 2000))),
         CatalogueObject("c2", (("segment", "business"), ("limit", 9000.5))),
         CatalogueObject("c3", (("segment", "retail"), ("limit", 500)))]


def starting_values(report, process):
    """Case id -> its attribute values when it was created."""
    return {case_object.object_id: {name: value for name, value, time in case_object.attributes
                                  if time == case_object.attributes[0][2]}
            for process_name, case_object in report.objects if process_name == process}


def test_a_case_starts_with_the_attributes_with_names_of_the_object_it_picks(tmp_path):
    report, log, ocel = run(picking_loans(tmp_path, 200, RATED, (("c1", 1), ("c2", 1), ("c3", 1)),
                                         with_attributes=("segment", "limit")), tmp_path)

    rated = {obj.id: dict(obj.attributes) for obj in RATED}
    values = starting_values(report, "Loans")
    assert {case["buyer"] for case in values.values()} == {"c1", "c2", "c3"}
    assert all(case == {"buyer": case["buyer"], **rated[case["buyer"]]} for case in values.values())
    # normal case values from then on: columns of the log and attributes of the case's OCEL object
    assert all(rated[customer] == {"segment": segment, "limit": limit}
               for customer, segment, limit in zip(log["buyer"], log["segment"], log["limit"]))
    loans = [obj for obj in ocel["objects"] if obj["type"] == "loan"]
    assert {attribute["name"] for obj in loans for attribute in obj["attributes"]} == {"customer", "segment", "limit"}


def test_a_pool_object_brings_the_attributes_drawn_for_it(tmp_path):
    report, _, ocel = run(picking_loans(tmp_path, 300, POOL, "uniform", with_attributes=("credit_limit",)), tmp_path)

    drawn = {obj["id"]: {attribute["name"]: attribute["value"] for attribute in obj["attributes"]}
             for obj in ocel["objects"] if obj["type"] == "customer"}
    values = starting_values(report, "Loans").values()
    assert len(values) == 300
    assert all(case["credit_limit"] == drawn[case["buyer"]]["credit_limit"] for case in values)


def test_bringing_attributes_doesnt_change_what_is_picked_or_the_rest_of_the_log(tmp_path):
    picks = (("c1", 1), ("c2", 1), ("c3", 1))
    _, bringing, _ = run(picking_loans(tmp_path, 200, RATED, picks, with_attributes=("segment", "limit")), tmp_path, "with")
    _, plain, _ = run(picking_loans(tmp_path, 200, RATED, picks), tmp_path, "without")

    assert bringing.drop(columns=["segment", "limit"]).equals(plain)


# load errors

CUSTOMER = {"catalogue": "customer"}
PICKING = {"object_attribute": "customer", "catalogue": "customer"}
OM = json.loads(Path(MANAGEMENT).read_text())
CUSTOMERS, PRODUCTS_LIST = (OM["organizations"][0]["catalogues"][name] for name in ("customer", "product"))


def test_weights_naming_unknown_ids_are_rejected(tmp_path):
    path = management(tmp_path, references={"Sales": [{**CUSTOMER, "pick": {"weights": {"c1": 3, "c99": 1}}}]})

    with pytest.raises(ValueError, match=r"processes\[0\].references\[0\] weights name \['c99'\], which are no ids of "
                                         r"catalogue 'customer'"):
        SimulationConfig.from_json(path)


def test_weights_on_a_pool_are_rejected(tmp_path):
    path = management(tmp_path, catalogues={"customer": {"size": 10}},
                       references={"Sales": [{**CUSTOMER, "pick": {"weights": {"customer-1": 1}}}]})

    with pytest.raises(ValueError, match=r"processes\[0\].references\[0\] has weights on pool 'customer'"):
        SimulationConfig.from_json(path)


@pytest.mark.parametrize("size", [0, -5, "10", 2.5, None])
def test_a_pool_size_below_1_or_not_a_whole_number_is_rejected(tmp_path, size):
    path = management(tmp_path, catalogues={"customer": {"size": size}},
                       references={"Sales": [{**CUSTOMER, "pick": "uniform"}]})

    with pytest.raises(ValueError, match=r"catalogue 'customer': size must be a whole number of at least 1"):
        SimulationConfig.from_json(path)


def test_pool_attributes_prosimos_cant_parse_are_rejected(tmp_path):
    path = management(tmp_path, catalogues={"customer": {"size": 10, "attributes": [
        {"name": "segment", "type": "discrete", "values": [{"key": "retail", "value": 0.5}]}]}}, references={})

    with pytest.raises(ValueError, match=r"catalogue 'customer': attributes\[0\]: .*probabilities' sum should be equal to 1"):
        SimulationConfig.from_json(path)


def test_picking_an_attribute_also_in_object_attributes_is_rejected(tmp_path):
    with open(CONFIG.replace("simulation.json", "sales.json")) as file:
        sales = json.load(file)
    sales["case_attributes"].append({"name": "customer", "type": "discrete", "values": [{"key": "c1", "value": 1}]})
    (tmp_path / "sales.json").write_text(json.dumps(sales))
    path = config_with(tmp_path, references={"Sales": [{**PICKING, "pick": "uniform"}]})
    data = json.loads(path.read_text())
    next(process for process in data["organizations"][0]["processes"] if process["name"] == "Sales")["json_path"] = str(tmp_path / "sales.json")
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match=r"processes\[0\].references\[0\] picks customer, which process Sales also draws "
                                         r"in its case_attributes"):
        SimulationConfig.from_json(path)


def test_picking_an_attribute_the_process_copies_from_a_message_is_rejected(tmp_path):
    # the Warehouse copies customer from ItemOrdered; a pick from a customer catalogue of its own would be replaced
    # by the copied value
    path = config_with(tmp_path, catalogues={"customer": CUSTOMERS},
                       references={"Warehouse": [{**PICKING, "pick": "uniform"}]})

    with pytest.raises(ValueError, match=r"processes\[1\].references\[0\] picks customer, which process Warehouse also "
                                         r"copies from a message \(consume entries at \['Start_Item'\]\)"):
        SimulationConfig.from_json(path)


def test_an_unknown_pick_is_rejected(tmp_path):
    path = management(tmp_path, references={"Sales": [{**CUSTOMER, "pick": "random"}]})

    with pytest.raises(ValueError, match=r'processes\[0\].references\[0\] pick must be "uniform", \{"weights"'):
        SimulationConfig.from_json(path)


def test_weights_that_are_negative_or_all_zero_are_rejected(tmp_path):
    path = management(tmp_path, references={"Sales": [{**CUSTOMER, "pick": {"weights": {"c1": 0, "c2": 0}}}]})

    with pytest.raises(ValueError, match=r"processes\[0\].references\[0\] weights must be numbers of at least 0, not all 0"):
        SimulationConfig.from_json(path)


def test_two_references_picking_the_same_attribute_are_rejected(tmp_path):
    path = config_with(tmp_path, references={"Sales": [{**PICKING, "pick": "uniform"}, {**PICKING, "pick": "uniform"}]})

    with pytest.raises(ValueError, match=r"more than one reference picks customer of process Sales"):
        SimulationConfig.from_json(path)


PRODUCTS = {"catalogue": "product", "pick": "uniform"}
WAREHOUSE = r"organizations\[0\].processes\[1\].references"


def _products_with(tmp_path, names, attributes):
    """The legacy reference that picks directly into a case attribute."""
    return _product_pick(tmp_path, names, attributes=attributes, legacy=True)


def _product_pick(tmp_path, names, *other_references, attributes=None, process="Warehouse", legacy=False):
    """The Order Management configuration whose only catalogue is the products, with weight and price and
    attributes if given, and whose only references are a product pick with this with (a list of names: each copied
    under its own name) and the other references, all in process."""
    if isinstance(names, list):
        names = {name: name for name in names}
    products = json.loads(json.dumps(PRODUCTS_LIST))
    if attributes is not None:
        for product in products:
            product["attributes"].update(attributes)
    reference = {**PRODUCTS, "with": names}
    if legacy:
        reference["object_attribute"] = "product"
        return config_with(tmp_path, catalogues={"product": products}, references={process: [reference]})
    path = management(tmp_path, catalogues={"product": products}, references={process: [reference, *other_references]})
    if process == "Packaging":
        data = json.loads(path.read_text())
        packaging = data["organizations"][0]["processes"][2]
        settings = json.loads(Path(packaging["json_path"]).read_text())
        settings["messages"]["consume"][0].update(append={"item_ids": "item"}, aggregate={"weight": {"sum": "mass"}})
        packaging["json_path"] = str(tmp_path / "packaging.json")
        Path(packaging["json_path"]).write_text(json.dumps(settings))
        path.write_text(json.dumps(data))
    return path


def test_with_without_a_pick_loads(tmp_path):
    # the product comes in a message or is drawn; with brings its weight once the item has it
    path = management(tmp_path, catalogues={"product": PRODUCTS_LIST},
                       references={"Warehouse": [{"catalogue": "product",
                                                  "with": {"weight": "weight"}}]})

    [warehouse] = [spec for spec in SimulationConfig.from_json(path).processes if spec.name == "Warehouse"]
    [reference] = warehouse.references

    assert reference.pick is None and reference.with_attributes == (("weight", "weight"),)


@pytest.mark.parametrize("pick", [{"pick": "new"}, {}])  # a pick creating its objects, or a value received
def test_with_on_a_growing_catalogue_is_rejected_as_a_known_limitation(tmp_path, pick):
    references = [{"object_attribute": "product", "catalogue": "product", **pick, "with": {"weight": "weight"}}]
    if not pick:  # the growing catalogue's objects are created by another reference
        references.append({"object_attribute": "gift", "catalogue": "product", "pick": "new"})
    path = config_with(tmp_path, catalogues={"product": {"attributes": [
        {"name": "weight", "type": "discrete", "values": [{"key": 1, "value": 1}]}]}},
                       references={"Warehouse": references})

    with pytest.raises(ValueError, match=rf"{WAREHOUSE}\[0\] has with on growing catalogue 'product'; with doesn't "
                                         r"read a growing catalogue yet, a known limitation"):
        SimulationConfig.from_json(path)


def test_with_naming_an_attribute_not_every_object_has_is_rejected(tmp_path):
    products = json.loads(json.dumps(PRODUCTS_LIST))
    products[3]["attributes"]["volume"] = 2.5  # only one product has a volume
    path = management(tmp_path, catalogues={"product": products},
                       references={"Warehouse": [{**PRODUCTS, "with": {"weight": "weight", "volume": "volume",
                                                                       "colour": "colour"}}]})

    with pytest.raises(ValueError, match=rf"{WAREHOUSE}\[0\] with names \['volume', 'colour'\], which not every object "
                                         r"of catalogue 'product' has"):
        SimulationConfig.from_json(path)


def test_with_naming_an_attribute_a_pool_doesnt_draw_is_rejected(tmp_path):
    path = management(tmp_path, catalogues={"product": {"size": 5, "attributes": [
        {"name": "weight", "type": "discrete", "values": [{"key": 1, "value": 1}]}]}},
                       references={"Warehouse": [{**PRODUCTS, "with": {"weight": "weight", "price": "price"}}]})

    with pytest.raises(ValueError, match=rf"{WAREHOUSE}\[0\] with names \['price'\], which not every object of "
                                         r"catalogue 'product' has"):
        SimulationConfig.from_json(path)


@pytest.mark.parametrize("names", [
    ["weight", "price"],  # a list, which with no longer is
    "weight", {"weight": 3}, {"": "weight"}, {"weight": ""},
    {"price": {"avg": "price"}}, {"price": {"sum": "price", "max": "price"}}, {"price": {"sum": 3}}])
def test_with_that_doesnt_map_names_to_an_attribute_or_a_function_of_one_is_rejected(tmp_path, names):
    path = management(tmp_path, catalogues={"product": PRODUCTS_LIST},
                       references={"Warehouse": [{**PRODUCTS, "with": names}]})

    with pytest.raises(ValueError, match=rf"{WAREHOUSE}\[0\] with must map attribute names to an attribute of the "
                                         r'picked object or to one function of one, \{"sum" \| "count" \| "min" \| '
                                         r'"max": <attribute>\}, got'):
        SimulationConfig.from_json(path)


def test_bringing_an_attribute_the_process_draws_in_its_object_attributes_is_rejected(tmp_path):
    with open(MANAGEMENT.replace("simulation.json", "warehouse.json")) as file:
        warehouse = json.load(file)
    warehouse["case_attributes"] = [{"name": "price", "type": "discrete", "values": [{"key": 1, "value": 1}]}]
    (tmp_path / "warehouse.json").write_text(json.dumps(warehouse))
    path = _product_pick(tmp_path, ["weight", "price"])
    data = json.loads(path.read_text())
    next(process for process in data["organizations"][0]["processes"] if process["name"] == "Warehouse")["json_path"] = \
        str(tmp_path / "warehouse.json")
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match=rf"{WAREHOUSE}\[0\] brings price, which process Warehouse also draws in its "
                                         r"case_attributes"):
        SimulationConfig.from_json(path)


def test_bringing_an_attribute_the_process_picks_is_rejected(tmp_path):
    path = _products_with(tmp_path, ["weight", "product"], attributes={"product": "same"})

    with pytest.raises(ValueError, match=rf"{WAREHOUSE}\[0\] brings product, which process Warehouse also picks"):
        SimulationConfig.from_json(path)


def test_two_withs_bringing_the_same_attribute_to_a_process_are_rejected(tmp_path):
    gift = {"as": "gift", "catalogue": "product", "pick": "uniform", "with": {"weight": "weight"}}
    path = _product_pick(tmp_path, ["weight"], gift)

    with pytest.raises(ValueError, match=rf"{WAREHOUSE}\[0\] brings weight, which another with also brings to process "
                                         rf"Warehouse; {WAREHOUSE}\[1\] brings weight, which another with"):
        SimulationConfig.from_json(path)


@pytest.mark.parametrize("process, index, name, verb, event", [
    ("Warehouse", 1, "customer", "copies", "Start_Item"),
    ("Packaging", 2, "item_ids", "appends to", "Catch_Items"),
    ("Packaging", 2, "weight", "aggregates into", "Catch_Items"),
])
def test_bringing_an_attribute_the_process_sets_from_a_message_is_rejected(tmp_path, process, index, name, verb, event):
    path = _product_pick(tmp_path, [name], attributes={name: "x"}, process=process)

    with pytest.raises(ValueError, match=rf"processes\[{index}\].references\[0\] brings {name}, which process {process} "
                                         rf"also {verb} from a message \(consume entries at \['{event}'\]\)"):
        SimulationConfig.from_json(path)


def test_bringing_object_id_is_rejected(tmp_path):
    path = _products_with(tmp_path, ["object_id"], attributes={"object_id": "x"})

    with pytest.raises(ValueError, match=rf"{WAREHOUSE}\[0\] brings object_id, which is reserved for the object's own id"):
        SimulationConfig.from_json(path)
