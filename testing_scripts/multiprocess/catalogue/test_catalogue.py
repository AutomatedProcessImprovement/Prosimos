"""
The catalogue of objects with no events of their own, and the references that link to it (docs/catalogue.md):
a reference says a case attribute's value is the id of a catalogue object, or a list of such ids, each linked as a
single value is, and the OCEL output links the case's object and the events named in link_events to it, and, with
tag_along, every event of another case that links the case's object.
"""
import dataclasses
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import pytz

from prosimos.orchestration.catalogue.model import CatalogueObject, Reference
from prosimos.orchestration.config import Organization, ProcessSpec, SimulationConfig
from prosimos.orchestration.ocel_writer import MessageEvent, OcelProcess, write_ocel
from prosimos.orchestration.output import reference_links, tag_along
from prosimos.orchestration.protocol import CaseObject
from prosimos.orchestration.simulation import run_multiprocess_simulation
from testing_scripts.multiprocess.examples.test_order_management import CONFIG, order_management_config
from testing_scripts.multiprocess.order_management_old_form import CONFIG as OLD_CONFIG
from testing_scripts.multiprocess.messaging.test_collect import ORDERS, at, settings_with
from testing_scripts.multiprocess.orchestrator_settings import one_organization
from testing_scripts.multiprocess.scripted_engine import ScriptedEngine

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
    customers = {join.case: join.object_id for join in joins if join.object_type == "customer"}
    return {join.object_id: customers[join.case] for join in joins if join.object_type == "order"}


def test_the_run_writes_every_customer_of_the_catalogue(order_management):
    ocel, _, _ = order_management

    customers = _of_type(ocel, "customer")

    assert sorted(customers) == sorted(f"c{n}" for n in range(1, 16))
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


# the join on its own, with one process P, the Sales model, whose cases are objects of type p

SALES = str(Path(OLD_CONFIG).parent / "sales.bpmn")
SETTINGS = None  # the path of P's JSON settings, {}: the configuration's checks read them, nothing runs them


@pytest.fixture(autouse=True)
def _empty_settings(tmp_path, monkeypatch):
    path = tmp_path / "p.json"
    path.write_text("{}")
    monkeypatch.setattr(f"{__name__}.SETTINGS", str(path))


def _links(references, objects, rows, processes=None, catalogues=None, message_events=()):
    config = SimulationConfig(one_organization(
        [ProcessSpec("P", SALES, SETTINGS, 1, references=tuple(references))],
        catalogues or {"customer": [CatalogueObject("c1"), CatalogueObject("c2")]}), START)
    warnings = []
    static_objects, object_links, event_links = reference_links(
        config, config.catalogue, processes or {"P": OcelProcess("p")}, objects, rows, {"P": ["Place_Order", "Confirm_Order"]},
        warnings.append, message_events=message_events)
    return static_objects, object_links, event_links, warnings


def _row(case, activity, minutes):
    return "P", {"case_id": case, "activity": activity, "end_time": START + timedelta(minutes=minutes)}


ONE_CASE = [("P", CaseObject("p-0", START, [("customer", "c1", START)]))]
TWO_ROWS = [_row(0, "place order", 10), _row(0, "confirm order", 20)]


def test_without_link_events_every_event_of_the_case_links_its_object():
    _, _, event_links, _ = _links([Reference("customer", "customer")], ONE_CASE, TWO_ROWS)

    assert event_links == {("P", 0): [("c1", "customer")], ("P", 1): [("c1", "customer")]}


def test_link_events_may_name_a_task_by_its_id():
    _, _, event_links, _ = _links([Reference("customer", "customer", link_events=("Confirm_Order",))], ONE_CASE,
                                  TWO_ROWS)

    assert event_links == {("P", 1): [("c1", "customer")]}


def _items_ordered(qualifier):
    """P's settings get an entry for its throw event place order, with the qualifier or none; and that event of
    case 0 at 09:15, after the customer changed from c1 to c2 at 09:12."""
    entry = {"event_id": "Throw_ItemOrdered", "type": "ItemOrdered", **({"qualifier": qualifier} if qualifier else {})}
    Path(SETTINGS).write_text(json.dumps({"messages": {"publish": [entry]}}))
    at = START + timedelta(minutes=15)
    return [MessageEvent("P", "p-0", "Throw_ItemOrdered", "place order", at, at)]


@pytest.mark.parametrize("link_events", [None, ("place order",), ("Throw_ItemOrdered",)])
def test_link_events_may_name_a_message_event_and_it_links_the_value_at_its_time(link_events):
    objects = [("P", CaseObject("p-0", START, [("customer", "c1", START),
                                               ("customer", "c2", START + timedelta(minutes=12))]))]

    _, _, event_links, _ = _links([Reference("customer", "customer", link_events=link_events)], objects, TWO_ROWS,
                                  message_events=_items_ordered("item"))

    assert event_links[("message", 0)] == [("c2", "customer")]
    assert (("P", 1) in event_links) == (link_events is None)


def test_link_events_naming_only_a_task_leaves_the_message_events_out():
    _, _, event_links, _ = _links([Reference("customer", "customer", link_events=("confirm order",))], ONE_CASE,
                                  TWO_ROWS, message_events=_items_ordered("item"))

    assert event_links == {("P", 1): [("c1", "customer")]}


def test_a_reference_links_only_its_own_processs_message_events():
    # P and Q share a model, and each case has a customer: Q's place order comes first, but only P has a reference
    [ordered] = _items_ordered("item")
    config = SimulationConfig(one_organization(
        [ProcessSpec("P", SALES, SETTINGS, 1, references=(Reference("customer", "customer"),)),
         ProcessSpec("Q", SALES, SETTINGS, 1)], {"customer": [CatalogueObject("c1"), CatalogueObject("c2")]}), START)
    objects = [("P", CaseObject("p-0", START, [("customer", "c1", START)])),
               ("Q", CaseObject("q-0", START, [("customer", "c2", START)]))]
    events = [dataclasses.replace(ordered, process="Q", object_id="q-0"), ordered]

    _, _, event_links = reference_links(config, config.catalogue, {"P": OcelProcess("p"), "Q": OcelProcess("q")},
                                        objects, [], {}, [].append, message_events=events)

    assert event_links == {("message", 1): [("c1", "customer")]}


def test_link_events_naming_a_message_event_without_a_qualifier_is_rejected():
    # it writes no event, so the link would never appear
    with pytest.raises(ValueError, match=r"processes\[0\].references\[0\] link_events names place order, which "
                                         r"writes no event: its entry has no qualifier"):
        _links([Reference("customer", "customer", link_events=("place order",))], ONE_CASE, TWO_ROWS,
               message_events=_items_ordered(None))


def test_without_reverse_the_link_goes_from_the_case_object_to_the_catalogue_object():
    _, object_links, _, _ = _links([Reference("customer", "customer", o2o="placed by", link_events=())],
                                   ONE_CASE, TWO_ROWS)

    assert object_links == {("P", "p-0"): [("c1", "placed by")]}


def test_an_event_links_the_value_the_attribute_had_when_it_completed():
    # the customer changes from c1 to c2 between the two events; the o2o link goes to both
    objects = [("P", CaseObject("p-0", START, [("customer", "c1", START),
                                               ("customer", "c2", START + timedelta(minutes=15))]))]

    _, object_links, event_links, _ = _links([Reference("customer", "customer", o2o="placed by")], objects, TWO_ROWS)

    assert event_links == {("P", 0): [("c1", "customer")], ("P", 1): [("c2", "customer")]}
    assert object_links == {("P", "p-0"): [("c1", "placed by"), ("c2", "placed by")]}


def test_a_value_not_in_the_catalogue_gets_no_link_and_one_warning_per_attribute_and_value():
    objects = [("P", CaseObject(f"p-{case}", START, [("customer", "c9", START)])) for case in range(2)]
    rows = [_row(0, "place order", 10), _row(1, "place order", 10)]

    _, object_links, event_links, warnings = _links([Reference("customer", "customer", o2o="placed by")],
                                                    objects, rows)

    assert object_links == {} and event_links == {}
    assert warnings == ["case attribute customer has the value 'c9', which is not in catalogue customer; "
                        "no OCEL link is written for it"]


def test_an_empty_link_events_list_and_no_o2o_link_nothing_but_the_catalogue_is_still_written():
    static_objects, object_links, event_links, warnings = _links(
        [Reference("customer", "customer", link_events=())], ONE_CASE, TWO_ROWS)

    assert object_links == {} and event_links == {} and warnings == []
    assert [object_id for _, object_id, _ in static_objects] == ["c1", "c2"]


def test_a_process_without_objects_links_nothing_but_the_catalogue_is_still_written():
    static_objects, object_links, event_links, _ = _links(
        [Reference("customer", "customer", o2o="placed by")], ONE_CASE, TWO_ROWS, processes={"P": OcelProcess(None)},
        catalogues={"customer": [CatalogueObject("c1", (("segment", "retail"),))]})

    assert object_links == {} and event_links == {}
    assert static_objects == [("customer", "c1", [("segment", "retail", START)])]


# a list of ids: each entry links as a single value does

THREE = {"customer": [CatalogueObject("c1"), CatalogueObject("c2"), CatalogueObject("c3")]}


def test_a_list_links_each_of_its_ids_on_the_events_and_between_the_objects():
    objects = [("P", CaseObject("p-0", START, [("customer", ["c1", "c2", "c3"], START)]))]

    _, object_links, event_links, warnings = _links([Reference("customer", "customer", o2o="placed by")], objects,
                                                    TWO_ROWS, catalogues=THREE)

    assert event_links == {("P", n): [("c1", "customer"), ("c2", "customer"), ("c3", "customer")] for n in (0, 1)}
    assert object_links == {("P", "p-0"): [("c1", "placed by"), ("c2", "placed by"), ("c3", "placed by")]}
    assert warnings == []


def test_an_id_a_list_repeats_is_linked_once_per_event_and_once_between_the_objects():
    objects = [("P", CaseObject("p-0", START, [("customer", ["c2", "c1", "c2"], START)]))]

    _, object_links, event_links, _ = _links([Reference("customer", "customer", o2o="placed by", reverse=True)],
                                             objects, TWO_ROWS, catalogues=THREE)

    assert event_links == {("P", n): [("c2", "customer"), ("c1", "customer")] for n in (0, 1)}
    assert object_links == {"c2": [(("P", "p-0"), "placed by")], "c1": [(("P", "p-0"), "placed by")]}


def test_an_event_links_the_ids_of_the_list_the_attribute_held_when_it_completed():
    # the list grows from [c1] to [c1, c2] between the two events, as append grows it; an empty list links nothing
    objects = [("P", CaseObject("p-0", START, [("customer", [], START), ("customer", ["c1"], START + timedelta(minutes=5)),
                                               ("customer", ["c1", "c2"], START + timedelta(minutes=15))]))]

    _, object_links, event_links, _ = _links([Reference("customer", "customer", o2o="placed by")], objects,
                                             [_row(0, "place order", 2), *TWO_ROWS], catalogues=THREE)

    assert event_links == {("P", 1): [("c1", "customer")], ("P", 2): [("c1", "customer"), ("c2", "customer")]}
    assert object_links == {("P", "p-0"): [("c1", "placed by"), ("c2", "placed by")]}


def test_an_id_of_a_list_not_in_the_catalogue_gets_no_link_and_one_warning_and_the_others_are_linked():
    objects = [("P", CaseObject("p-0", START, [("customer", ["c1", "c9"], START)]))]

    _, object_links, event_links, warnings = _links([Reference("customer", "customer", o2o="placed by")], objects,
                                                    TWO_ROWS)

    assert event_links == {("P", n): [("c1", "customer")] for n in (0, 1)}
    assert object_links == {("P", "p-0"): [("c1", "placed by")]}
    assert warnings == ["case attribute customer has the value 'c9', which is not in catalogue customer; "
                        "no OCEL link is written for it"]


def test_a_list_appended_from_messages_links_each_item_it_collected(tmp_path):
    # an order collects three ItemReady messages and appends their item ids to item_ids, which a reference ties to
    # a catalogue of items: Pick runs before any item came, Pack after the third
    def appending(settings):
        settings["messages"]["consume"][0]["append"] = {"item_ids": "item_id"}

    picking = ScriptedEngine("Picking")
    for minutes, item in zip((20, 30, 40), ("i17", "i23", "i12")):
        picking.publish_at(at(f"09:{minutes}"), "ItemReady", order_id="order-0", item_id=item)
    config = SimulationConfig(one_organization([ProcessSpec(
        "Orders", ORDERS, settings_with(tmp_path, appending), 1, "order",
        references=(Reference("item_ids", "item", o2o="contains"),))],
        {"item": [CatalogueObject(item) for item in ("i12", "i17", "i23", "i99")]}),
        START, 1, extra_processes=["Picking"])
    run_multiprocess_simulation(config, None, {"Picking": picking}, ocel_out_path=tmp_path / "log.json")
    with open(tmp_path / "log.json") as file:
        ocel = json.load(file)

    order = next(obj for obj in ocel["objects"] if obj["id"] == "order-0")
    assert [(link["objectId"], link["qualifier"]) for link in order["relationships"]] == [
        ("i17", "contains"), ("i23", "contains"), ("i12", "contains")]
    linked = {event["type"]: [link["objectId"] for link in event["relationships"] if link["qualifier"] == "item_ids"]
              for event in ocel["events"]}
    assert linked == {"Pick": [], "Pack": ["i17", "i23", "i12"]}


def _instant_row(process, activity, at):
    """A logged task of the process's case 0, enabled, started and completed at at."""
    return process, {"case_id": 0, "activity": activity, "resource": "R", "enable_time": at, "start_time": at,
                     "end_time": at}


# tag_along: P's object p-0 names a product (tag_along, none of its own events) and a colour (every own event);
# Q's case q-0 links p-0 through a message, at the message's event and, its entry carrying it, at its task after

def _message_event(carry):
    """q-0's message event at 09:10, linking p-0 as its item."""
    at = START + timedelta(minutes=10)
    return MessageEvent("Q", "q-0", "Catch", "a", at, at, [(("P", "p-0"), "item", carry)])


def test_with_tag_along_every_event_of_another_case_that_links_the_object_links_its_catalogue_object(tmp_path):
    config = SimulationConfig(one_organization([
        ProcessSpec("P", SALES, SETTINGS, 1,
                    references=(Reference("product", "product", link_events=(), tag_along=True),
                                                 Reference("colour", "colour"))),
        ProcessSpec("Q", SALES, "q.json", 1)],
        {"product": [CatalogueObject("phone"), CatalogueObject("tablet")], "colour": [CatalogueObject("red")]}), START)
    processes = {"P": OcelProcess("p"), "Q": OcelProcess("q")}
    # the product changes from phone to tablet between Q's two events
    objects = [("P", CaseObject("p-0", START, [("product", "phone", START), ("colour", "red", START),
                                               ("product", "tablet", START + timedelta(minutes=15))])),
               ("Q", CaseObject("q-0", START))]
    rows = [_instant_row(process, activity, START + timedelta(minutes=end))
            for process, activity, end in (("P", "place order", 5), ("Q", "b", 20))]
    _, _, event_links = reference_links(config, config.catalogue, processes, objects, rows, {}, [].append)

    write_ocel(tmp_path / "log.json", processes, objects, rows, None, [_message_event(True)], None, None,
               event_links, tag_along(config, config.catalogue, objects))
    with open(tmp_path / "log.json") as file:
        events = [[(link["objectId"], link["qualifier"]) for link in event["relationships"]]
                  for event in json.load(file)["events"]]

    assert events == [
        [("p-0", "p"), ("red", "colour")],  # its own event: link_events decides, not tag_along
        [("q-0", "q"), ("p-0", "item"), ("phone", "product")],  # the product p-0 named when the event completed
        [("q-0", "q"), ("p-0", "item"), ("tablet", "product")]]  # no colour: its reference has no tag_along


def test_with_tag_along_an_event_links_each_id_of_the_list_the_object_held_once(tmp_path):
    config = SimulationConfig(one_organization([
        ProcessSpec("P", SALES, SETTINGS, 1,
                    references=(Reference("products", "product", link_events=(), tag_along=True),)),
        ProcessSpec("Q", SALES, "q.json", 1)],
        {"product": [CatalogueObject("phone"), CatalogueObject("tablet")]}), START)
    processes = {"P": OcelProcess("p"), "Q": OcelProcess("q")}
    objects = [("P", CaseObject("p-0", START, [("products", ["phone", "tablet", "phone"], START)])),
               ("Q", CaseObject("q-0", START))]
    rows = [_instant_row("P", "place order", START + timedelta(minutes=5))]

    write_ocel(tmp_path / "log.json", processes, objects, rows, None, [_message_event(False)], None, None, None,
               tag_along(config, config.catalogue, objects))
    with open(tmp_path / "log.json") as file:
        events = [[(link["objectId"], link["qualifier"]) for link in event["relationships"]]
                  for event in json.load(file)["events"]]

    assert events[1] == [("q-0", "q"), ("p-0", "item"), ("phone", "products"), ("tablet", "products")]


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
                                     references=(Reference(None, "customer", pick="uniform"),)))
    shop = Organization("Shop", processes,
                        {"customer": [CatalogueObject(customer) for customer in ("c1", "c2", "c3")]})
    report = run_multiprocess_simulation(SimulationConfig([shop], START, 1), None,
                                         ocel_out_path=tmp_path / "log.json")
    with open(tmp_path / "log.json") as file:
        ocel = json.load(file)

    picked = {name: {join.object_id for join in report.object_links[name][0] if join.object_type == "customer"}
              for name in ("Sales", "Returns")}
    assert all(values and values <= {"c1", "c2", "c3"} for values in picked.values())
    # each customer is written once, linked from the objects of both processes
    assert sorted(obj["id"] for obj in ocel["objects"] if obj["type"] == "customer") == ["c1", "c2", "c3"]
    assert {obj["type"] for obj in ocel["objects"]
            if any(link["qualifier"] == "placed by" for link in obj["relationships"])} == {"order", "return"}


# load errors

def config_with(tmp_path, catalogues=None, references=None, **changes):
    """Old-form configuration for tests of removed keys and growing catalogues."""
    return _configured(tmp_path, OLD_CONFIG, catalogues, references, changes)


def management(tmp_path, catalogues=None, references=None, **changes):
    """Order Management with optional replacements for Shop's catalogues and process references."""
    return _configured(tmp_path, CONFIG, catalogues, references, changes)


def _configured(tmp_path, config, catalogues, references, changes):
    source = Path(config).resolve()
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
        if references is not None and config == OLD_CONFIG:
            process.pop("ocel_attributes", None)  # they name attributes the references bring
    path = tmp_path / "simulation.json"
    path.write_text(json.dumps(data))
    return path


def test_a_reference_to_an_unknown_catalogue_is_rejected(tmp_path):
    path = management(tmp_path, references={"Sales": [{"catalogue": "clients", "pick": "uniform"}]})

    with pytest.raises(ValueError, match=r"processes\[0\].references\[0\] names unknown catalogue 'clients'"):
        SimulationConfig.from_json(path)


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


def test_a_reference_to_another_organizations_catalogue_is_rejected(tmp_path):
    # the Warehouse, now a partner's, picks from Shop's products; between organizations only messages pass
    path = management(tmp_path, references={"Warehouse": [{"catalogue": "product", "pick": "uniform"}]})
    with_partner(path, "Warehouse")

    with pytest.raises(ValueError, match=r"organizations\[1\].processes\[0\].references\[0\] names catalogue "
                                         r"'product' of organization Shop; a reference names a catalogue of its own "
                                         r"organization"):
        SimulationConfig.from_json(path)


def test_a_catalogue_declared_by_two_organizations_is_rejected(tmp_path):
    # its name is an object type of the OCEL output
    path = with_partner(management(tmp_path, catalogues={"customer": [{"id": "c1"}]}, references={}), "Warehouse",
                         {"customer": [{"id": "c2"}]})

    with pytest.raises(ValueError, match=r"catalogue 'customer' is declared by more than one organization: Shop, "
                                         r"Partner"):
        SimulationConfig.from_json(path)


def test_duplicate_ids_are_rejected_across_all_catalogues(tmp_path):
    path = management(tmp_path, catalogues={"customer": [{"id": "c1"}, {"id": "x"}], "product": [{"id": "x"}]},
                       references={})

    with pytest.raises(ValueError, match=r"catalogue ids are repeated: \['x'\]"):
        SimulationConfig.from_json(path)


def test_a_catalogue_object_without_an_id_is_rejected(tmp_path):
    path = management(tmp_path, catalogues={"customer": [{"attributes": {"segment": "retail"}}]}, references={})

    with pytest.raises(ValueError, match=r"organizations\[0\].catalogues.customer\[0\]: 'id' must be a non-empty "
                                         r"string"):
        SimulationConfig.from_json(path)


def test_a_reference_missing_a_key_is_rejected(tmp_path):
    path = config_with(tmp_path, references={"Sales": [{"catalogue": "customer"}]})

    with pytest.raises(ValueError, match=r"processes\[0\].references\[0\] is missing \['object_attribute'\]"):
        SimulationConfig.from_json(path)


def test_a_link_events_name_that_is_no_task_or_message_event_of_the_process_is_rejected(tmp_path):
    # a typo would otherwise silently link nothing; Throw_ItemOrdered's entry has a qualifier
    path = config_with(tmp_path, references={"Sales": [{"object_attribute": "customer", "catalogue": "customer",
                                                        "link_events": ["place order", "confrim order", "Throw_ItemOrdered"]}]})

    with pytest.raises(ValueError, match=r"processes\[0\].references\[0\] link_events names \['confrim order'\], "
                                         r"which are no tasks or message events of process Sales"):
        SimulationConfig.from_json(path)


# catalogue_access: which processes of the organization may use a catalogue

def _with_access(tmp_path, access, packaging_links_customers=False):
    """The Order Management configuration with Shop's catalogue_access; Sales picks customers and products, and the
    Warehouse brings its product's weight and price ('with' only). packaging_links_customers gives Packaging a
    reference that only links its customer."""
    path = management(tmp_path)
    data = json.loads(path.read_text())
    shop = data["organizations"][0]
    shop["catalogue_access"] = access
    _, warehouse, packaging = shop["processes"]
    warehouse["references"] = [{"catalogue": "product", "with": {"weight": "weight", "price": "price"}}]
    if packaging_links_customers:
        packaging["references"] = [{"catalogue": "customer"}]
    path.write_text(json.dumps(data))
    return path


@pytest.mark.parametrize("access, packaging_links_customers", [
    ({"customer": ["Sales"]}, False), ({"customer": ["Sales", "Packaging"]}, True),
    ({"product": ["Sales", "Warehouse"]}, False)], ids=["pick", "links only", "with only"])
def test_a_process_listed_in_catalogue_access_may_use_the_catalogue(tmp_path, access, packaging_links_customers):
    config = SimulationConfig.from_json(_with_access(tmp_path, access, packaging_links_customers))

    assert config.organizations[0].catalogue_access == access


@pytest.mark.parametrize("access, packaging_links_customers, refused", [
    ({"customer": ["Warehouse"]}, False, r"processes\[0\].references\[0\]: Sales can't use catalogue 'customer': "
                                         r"Shop allows only Warehouse"),
    ({"customer": ["Sales"]}, True, r"processes\[2\].references\[0\]: Packaging can't use catalogue 'customer': Shop "
                                    r"allows only Sales"),
    ({"product": ["Sales"]}, False, r"processes\[1\].references\[0\]: Warehouse can't use catalogue 'product': "
                                    r"Shop allows only Sales")], ids=["pick", "links only", "with only"])
def test_a_process_not_listed_in_catalogue_access_may_not_use_the_catalogue(tmp_path, access,
                                                                            packaging_links_customers, refused):
    with pytest.raises(ValueError, match=refused):
        SimulationConfig.from_json(_with_access(tmp_path, access, packaging_links_customers))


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
        SimulationConfig.from_json(_with_access(tmp_path, access))


def test_catalogue_access_that_isnt_an_object_is_rejected(tmp_path):
    with pytest.raises(ValueError, match=r"organizations\[0\]: 'catalogue_access' must be an object, catalogue name -> "
                                         r"process names, got \['customer'\]"):
        SimulationConfig.from_json(_with_access(tmp_path, ["customer"]))


def test_catalogue_ids_that_look_like_object_ids_are_rejected(tmp_path):
    # objects of the processes are named <object type>-<number>, e.g. order-1
    path = config_with(tmp_path, catalogues={"customer": [{"id": "order-1"}, {"id": "item-12"}, {"id": "order-x"},
                                                                    {"id": "Sales-1"}]},
                       references={})

    with pytest.raises(ValueError, match=r"catalogue ids look like object ids \(<object type>-<number>\): "
                                         r"\['item-12', 'order-1'\]"):
        SimulationConfig.from_json(path)


def test_a_catalogue_named_like_a_processs_object_type_is_rejected(tmp_path):
    path = config_with(tmp_path, catalogues={"order": [{"id": "o1"}]}, references={})

    with pytest.raises(ValueError, match=r"catalogue 'order' is the object type of process Sales"):
        SimulationConfig.from_json(path)
