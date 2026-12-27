"""
The catalogue of objects with no events of their own, and the references that pick from it (docs/catalogue.md).
"""
import json
from datetime import datetime
from pathlib import Path

import pytest
import pytz

from prosimos.multiprocess.organization.catalogue.checks import checked_catalogue
from prosimos.multiprocess.organization.catalogue.model import CataloguePool, CatalogueObject, Reference, outside_id
from prosimos.multiprocess.organization.catalogue.picks import drawn_catalogues
from prosimos.multiprocess.organization.settings import Organization, ProcessSpec
from prosimos.multiprocess.organization.setup import set_up
from prosimos.multiprocess.runner.config import SimulationConfig
from prosimos.multiprocess.runner.run import run_multiprocess_simulation
from testing_scripts.multiprocess.examples.test_order_management import CONFIG, order_management_config
from testing_scripts.multiprocess.orchestrator_settings import set_up_organizations, settings_of

START = pytz.utc.localize(datetime(2024, 1, 1, 9))


@pytest.fixture(scope="module")
def order_management(tmp_path_factory):
    """A 100-order run of the Order Management example written as OCEL, and its report."""
    path = tmp_path_factory.mktemp("catalogue") / "log.json"
    report = run_multiprocess_simulation(order_management_config(100), None, ocel_out_path=path)
    with open(path) as file:
        return json.load(file), report, path


def _of_type(ocel, object_type):
    return {obj["id"]: obj for obj in ocel["objects"] if obj["type"] == object_type}


def _customers_of_orders(report):
    """Order id -> its customer, from the run report: the OCEL file doesn't write the attribute."""
    joins = report.object_links["Sales"][0]
    customers = {join.case_id: join.object_id for join in joins if join.object_type == "customer"}
    return {join.object_id: customers[join.case_id] for join in joins if join.object_type == "order"}


def test_the_run_writes_every_customer_of_the_catalogue(order_management):
    ocel, _, _ = order_management

    customers = _of_type(ocel, "customer")

    assert sorted(customers) == sorted(f"Shop-customer-c{n}" for n in range(1, 16))
    # without attributes
    assert all(customer["attributes"] == [] for customer in customers.values())
    assert {"name": "customer", "attributes": []} in ocel["objectTypes"]


def test_every_customer_places_exactly_its_orders(order_management):
    # "reverse": true turns the link around: from the customer to the order
    ocel, report, _ = order_management
    orders = _of_type(ocel, "order")
    customer_of = _customers_of_orders(report)

    for customer_id, customer in _of_type(ocel, "customer").items():
        assert sorted(link["objectId"] for link in customer["relationships"]) == sorted(
            order_id for order_id in orders if customer_of[order_id] == customer_id)
        assert {link["qualifier"] for link in customer["relationships"]} <= {"places"}
    assert sum(len(customer["relationships"]) for customer in _of_type(ocel, "customer").values()) == 100
    assert not any(link["objectId"].startswith("c") for order in orders.values() for link in order["relationships"])


def test_place_and_confirm_order_link_their_customer_and_pay_order_does_not(order_management):
    ocel, report, _ = order_management
    customer_of = _customers_of_orders(report)

    def customers_of(event):
        return [link for link in event["relationships"] if link["objectId"] in _of_type(ocel, "customer")]

    linked = {"place order": 0, "confirm order": 0}
    for event in ocel["events"]:
        if event["type"] in linked:
            order = next(link["objectId"] for link in event["relationships"] if link["qualifier"] == "order")
            assert customers_of(event) == [{"objectId": customer_of[order], "qualifier": "customer"}]
            linked[event["type"]] += 1
        elif event["type"] == "pay order":
            assert customers_of(event) == []
    assert linked == {"place order": 100, "confirm order": 100}


def test_pm4py_reads_the_customers(order_management):
    pm4py = pytest.importorskip("pm4py")
    _, _, path = order_management

    read = pm4py.read_ocel2_json(str(path))

    assert (read.objects["ocel:type"] == "customer").sum() == 15
    assert (read.o2o["ocel:qualifier"] == "places").sum() == 100
    assert (read.relations["ocel:qualifier"] == "customer").sum() == 200


# organizations: the processes of one organization share its catalogues

def test_two_processes_of_one_organization_pick_from_its_one_catalogue(tmp_path):
    folder = Path("testing_scripts/assets/messaging")
    settings = json.loads((folder / "sales.json").read_text())
    processes = []
    for name, kind in (("Sales", "order"), ("Returns", "return")):
        settings["objects"] = {
            kind: {"created_by": "Start", "single": True, "o2o": {"customer": {"qualifier": "placed by"}}},
            "customer": {"single": True},
        }
        settings["messages"]["publish"][0]["attributes"] = [kind, "city"]
        settings["messages"]["consume"][0]["condition"][0][0]["case_attribute"] = kind
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(settings))
        processes.append(ProcessSpec(name, str(folder / "sales.bpmn"), str(path), 10,
                                     references=(Reference("customer", "uniform"),)))
    shop = Organization("Shop", processes,
                        {"customer": [CatalogueObject(customer) for customer in ("c1", "c2", "c3")]})
    report = run_multiprocess_simulation(SimulationConfig([shop], START, 1), None,
                                         ocel_out_path=tmp_path / "log.json")
    with open(tmp_path / "log.json") as file:
        ocel = json.load(file)

    picked = {name: {join.object_id for join in report.object_links[name][0] if join.object_type == "customer"}
              for name in ("Sales", "Returns")}
    assert all(values and values <= {"Shop-customer-c1", "Shop-customer-c2", "Shop-customer-c3"}
               for values in picked.values())
    # each customer is written once, linked from the objects of both processes
    assert sorted(obj["id"] for obj in ocel["objects"] if obj["type"] == "customer") == [
        "Shop-customer-c1", "Shop-customer-c2", "Shop-customer-c3"]
    assert {obj["type"] for obj in ocel["objects"]
            if any(link["qualifier"] == "placed by" for link in obj["relationships"])} == {"order", "return"}


# load errors

def management(tmp_path, catalogues=None, references=None, **changes):
    """Order Management with optional replacements for Shop's catalogues and process references."""
    source = Path(CONFIG).resolve()
    data = json.loads(source.read_text())
    data.update(changes)
    if catalogues is not None:
        data["organizations"][0]["catalogues"] = catalogues
        data["organizations"][0].pop("catalogue_changes", None)
    for process in data["organizations"][0]["processes"]:  # the paths are relative to the configuration's folder
        process["bpmn_path"], process["json_path"] = (str(source.parent / process[key]) for key in ("bpmn_path", "json_path"))
        if references is not None:
            process.pop("references", None)
            if process["name"] in references:
                process["references"] = references[process["name"]]
    path = tmp_path / "simulation.json"
    path.write_text(json.dumps(data))
    return path


def test_a_reference_to_an_unknown_catalogue_is_rejected(tmp_path):
    path = management(tmp_path, references={"Sales": [{"catalogue": "clients", "pick": "uniform"}]})

    with pytest.raises(ValueError, match=r"processes\[0\].references\[0\] names unknown catalogue 'clients'"):
        set_up_organizations(SimulationConfig.from_json(path))


def with_partner(path, process, catalogues=None):
    """The configuration at path with process moved out of Shop into a second organization, Partner, with the given
    catalogues."""
    data = json.loads(path.read_text())
    shop = data["organizations"][0]
    moved = next(entry for entry in shop["processes"] if entry["name"] == process)
    shop["processes"].remove(moved)
    data["organizations"].append({"name": "Partner", "catalogues": catalogues or {}, "processes": [moved]})
    path.write_text(json.dumps(data))
    return path


def test_a_reference_to_another_organizations_catalogue_names_an_unknown_catalogue(tmp_path):
    # the Warehouse, now a partner's, picks from Shop's products; its organization's setup sees only its own
    # catalogues, and between organizations only messages pass
    path = management(tmp_path, references={"Warehouse": [{"catalogue": "product", "pick": "uniform"}]})
    config = SimulationConfig.from_json(with_partner(path, "Warehouse"))

    with pytest.raises(ValueError, match=r"organizations\[1\].processes\[0\].references\[0\] names unknown catalogue "
                                         r"'product'"):
        set_up(config.organizations[1], config.start_datetime, 1)


def test_two_organizations_may_declare_catalogues_of_the_same_name(tmp_path):
    # each organization's setup reads only its own settings, so neither knows the other's catalogues
    config = SimulationConfig.from_json(with_partner(management(tmp_path), "Packaging", {"customer": [{"id": "p1"}]}))
    shop, partner = set_up_organizations(config)

    assert [obj.id for obj in partner["Packaging"]._catalogues["customer"]] == ["p1"]
    assert "p1" not in [obj.id for obj in shop["Sales"]._catalogues["customer"]]


def test_duplicate_ids_in_one_catalogue_are_rejected(tmp_path):
    path = management(tmp_path, catalogues={"customer": [{"id": "c1"}, {"id": "x"}, {"id": "x"}],
                                            "product": [{"id": "p1"}]}, references={})

    with pytest.raises(ValueError, match=r"catalogue 'customer': ids are repeated: \['x'\]"):
        set_up_organizations(SimulationConfig.from_json(path))


def test_two_catalogues_of_one_organization_may_share_an_id_which_their_catalogues_tell_apart(tmp_path):
    # two pools number their objects alike; outside Shop, each id carries its catalogue
    shop = Organization("Shop", [], {"customer": CataloguePool(2), "supplier": CataloguePool(2)})

    drawn = drawn_catalogues(shop, 1)

    assert [obj.id for obj in drawn["customer"]] == [obj.id for obj in drawn["supplier"]] == ["1", "2"]
    assert outside_id("Shop", "customer", "1") != outside_id("Shop", "supplier", "1")
    checked_catalogue(shop)


def test_a_catalogue_object_without_an_id_is_rejected(tmp_path):
    path = management(tmp_path, catalogues={"customer": [{"attributes": {"segment": "retail"}}]}, references={})

    with pytest.raises(ValueError, match=r"organizations\[0\].catalogues.customer\[0\]: 'id' must be a non-empty "
                                         r"string"):
        set_up_organizations(SimulationConfig.from_json(path))


@pytest.mark.parametrize("reference, missing", [({"catalogue": "customer"}, "'pick'"),
                                                ({"pick": "uniform"}, "'catalogue'")])
def test_a_reference_missing_a_key_is_rejected(tmp_path, reference, missing):
    path = management(tmp_path, references={"Sales": [reference]})

    with pytest.raises(ValueError, match=rf"processes\[0\].references\[0\] is missing \[{missing}\]$"):
        set_up_organizations(SimulationConfig.from_json(path))


# catalogue_access: which processes of the organization may use a catalogue

def _with_access(tmp_path, access, packaging_picks_customers=False):
    """The Order Management configuration with Shop's catalogue_access; Sales picks customers and products, and the
    Warehouse a product. packaging_picks_customers gives Packaging a reference that picks a customer."""
    path = management(tmp_path)
    data = json.loads(path.read_text())
    shop = data["organizations"][0]
    shop["catalogue_access"] = access
    _, warehouse, packaging = shop["processes"]
    warehouse["references"] = [{"catalogue": "product", "pick": "uniform"}]
    if packaging_picks_customers:
        packaging["references"] = [{"catalogue": "customer", "pick": "uniform"}]
    path.write_text(json.dumps(data))
    return path


@pytest.mark.parametrize("access, packaging_picks_customers", [
    ({"customer": ["Sales"]}, False), ({"customer": ["Sales", "Packaging"]}, True),
    ({"product": ["Sales", "Warehouse"]}, False)], ids=["Sales", "Packaging", "Warehouse"])
def test_a_process_listed_in_catalogue_access_may_use_the_catalogue(tmp_path, access, packaging_picks_customers):
    config = SimulationConfig.from_json(_with_access(tmp_path, access, packaging_picks_customers))

    assert settings_of(config)[0].catalogue_access == access


@pytest.mark.parametrize("access, packaging_picks_customers, refused", [
    ({"customer": ["Warehouse"]}, False, r"processes\[0\].references\[0\]: Sales can't use catalogue 'customer': "
                                         r"Shop allows only Warehouse"),
    ({"customer": ["Sales"]}, True, r"processes\[2\].references\[0\]: Packaging can't use catalogue 'customer': Shop "
                                    r"allows only Sales"),
    ({"product": ["Sales"]}, False, r"processes\[1\].references\[0\]: Warehouse can't use catalogue 'product': "
                                    r"Shop allows only Sales")], ids=["Sales", "Packaging", "Warehouse"])
def test_a_process_not_listed_in_catalogue_access_may_not_use_the_catalogue(tmp_path, access,
                                                                            packaging_picks_customers, refused):
    with pytest.raises(ValueError, match=refused):
        set_up_organizations(SimulationConfig.from_json(_with_access(tmp_path, access, packaging_picks_customers)))


def test_a_catalogue_not_listed_in_catalogue_access_stays_open_to_every_process(tmp_path):
    # only customers are restricted; Sales and the Warehouse both use the products
    SimulationConfig.from_json(_with_access(tmp_path, {"customer": ["Sales"]}))


@pytest.mark.parametrize("access, error", [
    ({"clients": ["Sales"]}, r"organizations\[0\].catalogue_access names unknown catalogue 'clients'"),
    ({"customer": ["Sales", "Billing"]}, r"organizations\[0\].catalogue_access.customer names \['Billing'\], which are "
                                         r"no processes of organization Shop"),
    ({"customer": []}, r"organizations\[0\].catalogue_access.customer is empty; leave catalogue 'customer' out to "
                       r"open it to every process"),
    ({"customer": "Sales"}, r"organizations\[0\].catalogue_access.customer must be a list of process names, got "
                            r"'Sales'")], ids=["unknown catalogue", "unknown process", "empty list", "not a list"])
def test_a_wrong_catalogue_access_is_rejected(tmp_path, access, error):
    with pytest.raises(ValueError, match=error):
        set_up_organizations(SimulationConfig.from_json(_with_access(tmp_path, access)))


def test_catalogue_access_that_isnt_an_object_is_rejected(tmp_path):
    with pytest.raises(ValueError, match=r"organizations\[0\]: 'catalogue_access' must be an object, catalogue name -> "
                                         r"process names, got \['customer'\]"):
        set_up_organizations(SimulationConfig.from_json(_with_access(tmp_path, ["customer"])))
