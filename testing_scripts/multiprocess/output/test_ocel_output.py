"""
OCEL 2.0 output (docs/orchestrator.md), including the legacy case-object output path.
"""
import dataclasses
import json
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
import pytz

from prosimos.orchestration.catalogue.model import CataloguePool, Reference
from prosimos.orchestration.config import ProcessSpec, SimulationConfig
from prosimos.orchestration.ocel_writer import MessageEvent, OcelProcess, object_ids, write_ocel
from prosimos.orchestration.orchestrator import orchestrate
from prosimos.orchestration.prosimos_engine import ProsimosEngine
from prosimos.orchestration.protocol import CaseObject
from prosimos.orchestration.simulation import run_multiprocess_simulation
from testing_scripts.multiprocess.order_management_old_form import order_management_config
from testing_scripts.multiprocess.orchestrator_settings import one_organization
from testing_scripts.multiprocess.scripted_engine import ScriptedEngine

START = pytz.utc.localize(datetime(2024, 1, 1, 9))
ONE_MICROSECOND = timedelta(microseconds=1)


def _sales_settings(assets):
    settings = json.loads((assets / "sales.json").read_text())
    # No Shipment is sent in these models.
    del settings["messages"]["consume"][0]["condition"]
    settings["messages"]["publish"][0]["attributes"] = ["city"]
    return settings


@pytest.fixture(scope="module")
def created_objects_ocel(tmp_path_factory):
    return _orders_and_items_ocel(tmp_path_factory.mktemp("created_objects"), "Pick_Item")


def _orders_and_items_ocel(folder, create_items_at, qualifiers=None, o2o=None):
    """Sales places one order, whose ItemOrdered starts a Warehouse case, which receives the order and creates two
    items at create_items_at; qualifiers and o2o: Warehouse object type -> its qualifier or o2o setting."""
    assets = Path("testing_scripts/assets/messaging")
    sales = _sales_settings(assets)
    sales["objects"] = {"order": {"created_by": "Start", "single": True,
                                   "attributes": {"destination": {"copy": "city"}}}}
    sales["messages"]["publish"] = [{"event_id": "Throw_OrderPlaced", "type": "ItemOrdered",
                                     "attributes": ["order", "city"], "object_attributes": {"order": ["destination"]}}]
    warehouse = json.loads((assets / "picked_items.json").read_text())
    warehouse["objects"] = {
        "order": {"single": True, "link_events": ["Start_Item", "Put_On_Shelf"]},
        "city": {"link_events": []},
        "item": {"created_by": create_items_at, "quantity": 2,
                 "attributes": {"weight": {"copy": "weight"}}}}
    for object_type, qualifier in (qualifiers or {}).items():
        warehouse["objects"][object_type]["qualifier"] = qualifier
    for object_type, links in (o2o or {}).items():
        warehouse["objects"][object_type]["o2o"] = links
    warehouse["messages"] = {
        "consume": [{"event_id": "Start_Item", "type": "ItemOrdered", "objects": ["order", "city"],
                     "object_attributes": {"order": ["destination"]}}],
        "publish": [{"event_id": "Throw_OrderPicked", "type": "ItemsReady",
                     "attributes": ["item", "weight"]}]}
    processes = []
    for name, model, settings, arrivals in (("Sales", "sales", sales, 1),
                                            ("Warehouse", "picked_items", warehouse, None)):
        path = folder / f"{name}.json"
        path.write_text(json.dumps(settings))
        processes.append(ProcessSpec(name, str(assets / f"{model}.bpmn"), str(path), arrivals))
    config = SimulationConfig(one_organization(processes), START, seed=1)
    path = folder / "ocel.json"
    report = run_multiprocess_simulation(config, ocel_out_path=path)
    ordered, ready = report.published
    return json.loads(path.read_text()), ordered, ready


def test_ocel_writes_created_ids_once_and_omits_received_copies(created_objects_ocel):
    ocel, ordered, ready = created_objects_ocel
    first, second = ready.attributes["item"]
    assert first != second
    assert sorted((obj["type"], obj["id"]) for obj in ocel["objects"]) == sorted([
        ("order", ordered.attributes["order"]), ("item", first), ("item", second)])


def test_events_link_objects_from_creation_and_receipt_with_the_type_as_qualifier(created_objects_ocel):
    ocel, ordered, ready = created_objects_ocel
    order = {"objectId": ordered.attributes["order"], "qualifier": "order"}
    items = [{"objectId": item, "qualifier": "item"} for item in ready.attributes["item"]]
    assert {event["type"]: event["relationships"] for event in ocel["events"]} == {
        "Take order": [order], "Order placed": [order], "Item ordered": [order], "Pick item": items,
        "Order picked": items, "Put on shelf": [order, *items]}


def _relationships(ocel, ordered, ready):
    """Activity -> (object, qualifier) of each of its event's links, objects named order, item 1 and item 2."""
    names = {ordered.attributes["order"]: "order", **{item: f"item {number}"
                                                      for number, item in enumerate(ready.attributes["item"], 1)}}
    return {event["type"]: [(names[link["objectId"]], link["qualifier"]) for link in event["relationships"]]
            for event in ocel["events"]}


def test_a_type_s_qualifier_string_names_all_its_event_links(tmp_path):
    links = _relationships(*_orders_and_items_ocel(tmp_path, "Pick_Item", {"item": "picked item"}))

    assert links["Pick item"] == [("item 1", "picked item"), ("item 2", "picked item")]
    assert links["Put on shelf"] == [("order", "order"), ("item 1", "picked item"), ("item 2", "picked item")]


def test_a_type_s_default_and_by_activity_qualify_its_links_per_element(tmp_path):
    qualifiers = {"order": {"default": "for order", "by_activity": {"Put_On_Shelf": "shelved order"}},
                  "item": {"by_activity": {"Throw_OrderPicked": "ready item"}}}
    links = _relationships(*_orders_and_items_ocel(tmp_path, "Pick_Item", qualifiers))

    # the Sales order keeps its type's name; by_activity alone keeps the type's name elsewhere, message events too
    assert links["Take order"] == [("order", "order")]
    assert links["Item ordered"] == [("order", "for order")]
    assert links["Pick item"] == [("item 1", "item"), ("item 2", "item")]
    assert links["Order picked"] == [("item 1", "ready item"), ("item 2", "ready item")]
    assert links["Put on shelf"] == [("order", "shelved order"), ("item 1", "item"), ("item 2", "item")]


def test_o2o_links_go_to_the_source_object_s_row_written_by_its_creator_in_another_process(tmp_path):
    o2o = {"item": {"order": {"qualifier": "part of"}, "city": {"qualifier": "sent to"}},
           "order": {"item": {"qualifier": "contains"}}}
    ocel, ordered, ready = _orders_and_items_ocel(tmp_path, "Pick_Item", o2o=o2o)

    order = ordered.attributes["order"]
    relationships = {obj["id"]: obj["relationships"] for obj in ocel["objects"]}
    for item in ready.attributes["item"]:
        # the city a message brought is no object of the file, but the link is the item's
        assert relationships[item] == [{"objectId": order, "qualifier": "part of"},
                                       {"objectId": ordered.attributes["city"], "qualifier": "sent to"}]
    # the order joined the Warehouse case before its items, so its own line links nothing; Sales writes its row
    assert relationships[order] == []


def test_a_reverse_o2o_link_goes_to_the_row_of_the_order_another_process_created(tmp_path):
    o2o = {"item": {"order": {"qualifier": "contains", "reverse": True}}}
    ocel, ordered, ready = _orders_and_items_ocel(tmp_path, "Pick_Item", o2o=o2o)

    [order] = [obj for obj in ocel["objects"] if obj["id"] == ordered.attributes["order"]]
    assert order["relationships"] == [{"objectId": item, "qualifier": "contains"} for item in ready.attributes["item"]]


def test_a_picked_catalogue_object_s_row_gets_the_o2o_links_to_it_made_by_reverse(tmp_path):
    assets = Path("testing_scripts/assets/messaging")
    sales = _sales_settings(assets)
    sales["objects"] = {"order": {"created_by": "Start", "single": True,
                                  "o2o": {"customer": {"qualifier": "places", "reverse": True}}}, "customer": {}}
    sales["messages"]["publish"][0]["attributes"] = ["order"]
    path = tmp_path / "sales.json"
    path.write_text(json.dumps(sales))
    picks = (Reference(None, "customer", pick="uniform"),)
    spec = ProcessSpec("Sales", str(assets / "sales.bpmn"), str(path), 2, references=picks)
    config = SimulationConfig(one_organization([spec], {"customer": CataloguePool(1)}), START, seed=1)
    path = tmp_path / "ocel.json"
    report = run_multiprocess_simulation(config, ocel_out_path=path)

    [customer] = [obj for obj in json.loads(path.read_text())["objects"] if obj["type"] == "customer"]
    # in the order the orders were created, not published
    assert sorted(link["objectId"] for link in customer["relationships"]) == sorted(
        message.attributes["order"] for message in report.published)
    assert {link["qualifier"] for link in customer["relationships"]} == {"places"}


def test_a_link_two_processes_both_make_is_written_once(tmp_path):
    assets = Path("testing_scripts/assets/messaging")
    sales = _sales_settings(assets)
    sales["objects"] = {"customer": {"single": True},
                        "product": {"single": True, "o2o": {"customer": {"qualifier": "bought by"}}}}
    sales["messages"]["publish"][0]["attributes"] = ["customer", "product"]
    path = tmp_path / "sales.json"
    path.write_text(json.dumps(sales))
    picks = (Reference(None, "customer", pick="uniform"), Reference(None, "product", pick="uniform"))
    specs = [ProcessSpec(name, str(assets / "sales.bpmn"), str(path), 1, references=picks)
             for name in ("Shop", "Webshop")]
    catalogues = {"customer": CataloguePool(1), "product": CataloguePool(1)}
    config = SimulationConfig(one_organization(specs, catalogues), START, seed=1)
    path = tmp_path / "ocel.json"
    report = run_multiprocess_simulation(config, ocel_out_path=path)

    objects = json.loads(path.read_text())["objects"]
    [product] = [obj for obj in objects if obj["type"] == "product"]
    [customer] = [obj["id"] for obj in objects if obj["type"] == "customer"]
    assert report.o2o_links == [(product["id"], customer, "bought by")] * 2
    assert product["relationships"] == [{"objectId": customer, "qualifier": "bought by"}]


def test_a_message_entry_with_only_a_type_writes_its_throw_and_start_events(tmp_path):
    assets = Path("testing_scripts/assets/messaging")
    sales = _sales_settings(assets)
    sales["objects"] = {"order": {"created_by": "Start", "single": True}}
    sales["messages"] = {"publish": [{"event_id": "Throw_OrderPlaced", "type": "ItemOrdered"}],
                         "consume": [{"event_id": "Catch_Shipment", "type": "Shipment"}]}
    warehouse = json.loads((assets / "picked_items.json").read_text())
    warehouse["objects"] = {"item": {"created_by": "Start_Item"}}
    warehouse["messages"] = {"consume": [{"event_id": "Start_Item", "type": "ItemOrdered"}]}
    processes = []
    for name, model, settings, arrivals in (("Sales", "sales", sales, 1),
                                            ("Warehouse", "picked_items", warehouse, None)):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(settings))
        processes.append(ProcessSpec(name, str(assets / f"{model}.bpmn"), str(path), arrivals))
    path = tmp_path / "ocel.json"
    run_multiprocess_simulation(SimulationConfig(one_organization(processes), START, seed=1), ocel_out_path=path)

    events = {event["type"]: event for event in json.loads(path.read_text())["events"]}
    [order] = [link["objectId"] for link in events["Order placed"]["relationships"]]
    [item] = [link["objectId"] for link in events["Item ordered"]["relationships"]]
    assert (order.split("-")[0], item.split("-")[0]) == ("order", "item")
    # a throw writes when it sends, a start event when it takes the message
    assert events["Item ordered"]["time"] >= events["Order placed"]["time"]


def test_a_fan_out_without_a_qualifier_writes_one_event_for_its_messages(tmp_path):
    assets = Path("testing_scripts/assets/messaging")
    sales = _sales_settings(assets)
    sales["objects"] = {"item": {"created_by": "Start", "quantity": 3}}
    sales["messages"]["publish"] = [{"event_id": "Throw_OrderPlaced", "type": "ItemOrdered",
                                     "fan_out": {"list": "item", "as": "item_id"}}]
    path = tmp_path / "sales.json"
    path.write_text(json.dumps(sales))
    spec = ProcessSpec("Sales", str(assets / "sales.bpmn"), str(path), 1)
    ocel_path = tmp_path / "ocel.json"
    report = run_multiprocess_simulation(SimulationConfig(one_organization([spec]), START, seed=1),
                                         ocel_out_path=ocel_path)

    assert len(report.published) == 3
    [placed] = [event for event in json.loads(ocel_path.read_text())["events"] if event["type"] == "Order placed"]
    assert [link["objectId"] for link in placed["relationships"]] == [
        message.attributes["item_id"] for message in report.published]


def test_task_preceding_a_creating_throw_at_the_same_time_has_no_link(tmp_path):
    ocel, _, ready = _orders_and_items_ocel(tmp_path, "Throw_OrderPicked")
    events = {event["type"]: event for event in ocel["events"]}
    assert events["Pick item"]["time"] == events["Order picked"]["time"]
    assert events["Pick item"]["relationships"] == []
    assert events["Order picked"]["relationships"] == [
        {"objectId": item, "qualifier": "item"} for item in ready.attributes["item"]]


def test_empty_objects_section_writes_the_task_without_relationships(tmp_path):
    assets = Path("testing_scripts/assets/messaging")
    settings = _sales_settings(assets)
    settings["objects"] = {}
    path = tmp_path / "sales.json"
    path.write_text(json.dumps(settings))
    spec = ProcessSpec("Sales", str(assets / "sales.bpmn"), str(path), 1)
    ocel_path = tmp_path / "ocel.json"
    run_multiprocess_simulation(SimulationConfig(one_organization([spec]), START, seed=1), ocel_out_path=ocel_path)
    events = json.loads(ocel_path.read_text())["events"]
    assert [(event["type"], event["relationships"]) for event in events] == [("Take order", []), ("Order placed", [])]


def test_each_case_links_its_own_order_and_its_repeated_pool_pick_once(tmp_path):
    assets = Path("testing_scripts/assets/messaging")
    sales = _sales_settings(assets)
    sales["objects"] = {"order": {"created_by": "Start", "single": True}, "customer": {}}
    sales["messages"]["publish"][0]["attributes"] = ["order", "customer"]
    path = tmp_path / "sales.json"
    path.write_text(json.dumps(sales))
    picks = (Reference(None, "customer", pick="uniform", quantity=2),)
    spec = ProcessSpec("Sales", str(assets / "sales.bpmn"), str(path), 2, references=picks)
    config = SimulationConfig(one_organization([spec], {"customer": CataloguePool(1)}), START, seed=1)
    path = tmp_path / "ocel.json"
    report = run_multiprocess_simulation(config, ocel_out_path=path)
    ocel = json.loads(path.read_text())
    [customer] = [obj["id"] for obj in ocel["objects"] if obj["type"] == "customer"]
    for activity in ("Take order", "Order placed"):
        events = [event for event in ocel["events"] if event["type"] == activity]
        assert len(report.published) == len(events) == 2
        for event, message in zip(events, report.published):
            assert message.attributes["customer"] == [customer, customer]
            assert event["relationships"] == [{"objectId": customer, "qualifier": "customer"},
                                              {"objectId": message.attributes["order"], "qualifier": "order"}]


def test_ocel_declares_created_object_attributes_and_writes_the_creators_timed_values(created_objects_ocel):
    ocel, ordered, ready = created_objects_ocel
    assert ocel["objectTypes"] == [
        {"name": "item", "attributes": [{"name": "weight", "type": "float"}]},
        {"name": "order", "attributes": [{"name": "destination", "type": "string"}]}]
    attributes = {obj["id"]: obj["attributes"] for obj in ocel["objects"]}
    assert START < ordered.time < ready.time
    assert attributes[ordered.attributes["order"]] == [
        {"name": "destination", "value": ordered.attributes["city"], "time": "2024-01-01T09:00:00.000000Z"}]
    for item in ready.attributes["item"]:
        assert attributes[item] == [{"name": "weight", "value": ready.attributes["weight"],
                                     "time": ready.time.strftime("%Y-%m-%dT%H:%M:%S.%fZ")}]


def test_orders_items_and_packages_are_objects_one_per_case(management_run):
    _, log, ocel, _ = management_run

    objects = Counter(obj["type"] for obj in ocel["objects"])
    cases_in_log = log.groupby("process")["case_id"].nunique()
    # A packing round that never took an item creates no package.
    assert objects == Counter({"order": cases_in_log["Sales"], "item": cases_in_log["Warehouse"],
                               "package": cases_in_log["Packaging"], "customer": 15, "product": 20})
    assert not any(obj["id"].startswith("Customer-") for obj in ocel["objects"])


def _task_events(ocel):
    """The events of tasks: those performed by a resource."""
    return [event for event in ocel["events"] if event["attributes"][0]["name"] == "resource"]


_TYPES = {"Sales": "order", "Warehouse": "item", "Packaging": "package"}


def _task_objects(report):
    """Match CSV case numbers and OCEL task links through the object created by each process."""
    return {(process, int(join.case.rsplit("-", 1)[1])): join.object_id
            for process, kind in _TYPES.items() for join in report.object_links[process][0]
            if join.object_type == kind}


def _task_owners(log, ocel):
    # The activities of the three processes have distinct names. Packaging tasks link items as well as a package.
    owner_type = {row.activity: _TYPES[row.process] for row in log.itertuples()}
    kinds = {obj["id"]: obj["type"] for obj in ocel["objects"]}
    for event in _task_events(ocel):
        [owner] = [link["objectId"] for link in event["relationships"]
                   if kinds[link["objectId"]] == owner_type[event["type"]]]
        yield event, owner


def test_there_is_one_event_per_task_linked_to_its_case(management_run):
    report, log, ocel, _ = management_run
    by_case = _task_objects(report)
    events = Counter((event["type"], event["time"], event["attributes"][0]["value"], owner)
                     for event, owner in _task_owners(log, ocel))
    rows = Counter((row.activity, row.end_time.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ"), row.resource,
                    by_case[row.process, row.case_id]) for row in log.itertuples())
    assert events == rows
    assert [event["id"] for event in ocel["events"]] == [f"e{n}" for n in range(1, len(ocel["events"]) + 1)]
    assert [event["time"] for event in ocel["events"]] == sorted(event["time"] for event in ocel["events"])


def test_object_and_event_types_are_listed_with_their_attributes(management_run):
    _, _, ocel, _ = management_run

    # Only the declared object attributes, including the product copied onto each item.
    assert {t["name"]: t["attributes"] for t in ocel["objectTypes"]} == {
        "item": [{"name": "price", "type": "float"}, {"name": "product", "type": "string"},
                 {"name": "weight", "type": "float"}],
        "order": [{"name": "price", "type": "float"}],
        "package": [{"name": "weight", "type": "float"}],
        "customer": [],
        "product": [{"name": "price", "type": "float"}, {"name": "weight", "type": "float"}],
    }
    times = [{"name": "start_time", "type": "time"}, {"name": "enable_time", "type": "time"}]
    tasks = {"confirm order", "payment reminder", "pay order", "item out of stock", "reorder item", "pick item",
             "create package", "send package", "failed delivery", "package delivered"}
    # Message events have times and no resource.
    assert {t["name"]: t["attributes"] for t in ocel["eventTypes"]} == {
        **{task: [{"name": "resource", "type": "string"}, *times] for task in tasks},
        "place order": times, "item ordered": times, "item picked": times, "items received": times}


def test_pm4py_reads_the_file(management_run):
    pm4py = pytest.importorskip("pm4py")  # not a dependency of Prosimos
    _, log, ocel, path = management_run

    read = pm4py.read_ocel2_json(str(path))

    assert len(read.events) == len(ocel["events"]) > len(log)
    assert set(read.objects["ocel:type"]) == {"order", "item", "package", "customer", "product"}


# start_time and enable_time: an extension of OCEL, whose events have one time, the completion

def _times(event):
    """An event's time, start_time and enable_time, as the file writes them."""
    attributes = {attribute["name"]: attribute["value"] for attribute in event["attributes"]}
    return event["time"], attributes["start_time"], attributes["enable_time"]


def test_every_event_has_the_start_and_enable_time_of_its_log_row(management_run):
    report, log, ocel, _ = management_run

    def utc(column):
        return pd.to_datetime(log[column], format="ISO8601").dt.tz_convert("UTC").dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    by_case = _task_objects(report)
    owners = [by_case[row.process, row.case_id] for row in log.itertuples()]
    rows = Counter(zip(log["activity"], log["resource"], owners, utc("end_time"), utc("start_time"), utc("enable_time")))
    events = Counter((event["type"], event["attributes"][0]["value"], owner, *_times(event))
                     for event, owner in _task_owners(log, ocel))
    assert events == rows


def test_an_event_is_enabled_before_it_starts_and_starts_before_it_completes(management_run):
    _, _, ocel, _ = management_run

    times = [tuple(map(datetime.fromisoformat, _times(event))) for event in ocel["events"]]
    assert all(start <= time for time, start, _ in times)
    # Prosimos computes a task's start from seconds, so one that starts the moment it is enabled may show an
    # enable_time 1 µs after its start_time; the file copies the log's values (docs/orchestrator.md, "Output")
    assert all(enable <= start + ONE_MICROSECOND for _, start, enable in times)
    assert any(enable < start < time for time, start, enable in times)


def test_an_instant_task_has_all_three_times_equal(management_run):
    _, _, ocel, _ = management_run

    # recording a delivery takes no time, and System is there around the clock
    instant = [event for event in ocel["events"] if event["type"] in ("failed delivery", "package delivered")]
    assert instant and all(len(set(_times(event))) == 1 for event in instant)


def test_pm4py_reads_start_time_and_enable_time_as_times(management_run):
    pm4py = pytest.importorskip("pm4py")
    _, _, ocel, path = management_run

    events = pm4py.read_ocel2_json(str(path)).events

    assert {"start_time", "enable_time"} <= set(events.columns)
    assert all(str(events[column].dtype) == "datetime64[ns, UTC]" for column in ("start_time", "enable_time"))
    assert (events["start_time"] <= events["ocel:timestamp"]).all()
    assert (events["enable_time"] <= events["start_time"] + ONE_MICROSECOND).all()


def test_a_process_has_an_object_type_only_where_it_is_given(tmp_path):
    config_path = tmp_path / "simulation.json"
    processes = [{"name": "Sales", "bpmn_path": "s.bpmn", "json_path": "s.json", "arrivals": 1},
                 {"name": "Warehouse", "bpmn_path": "w.bpmn", "json_path": "w.json", "object_type": "item"}]
    config_path.write_text(json.dumps({"start_time": "2024-01-01T09:00:00+00:00",
                                       "organizations": [{"name": "Organization", "processes": processes}]}))

    assert [spec.object_type for spec in SimulationConfig.from_json(config_path).processes] == [None, "item"]

    processes[0]["object_type"] = None
    config_path.write_text(json.dumps({"start_time": "2024-01-01T09:00:00+00:00",
                                       "organizations": [{"name": "Organization", "processes": processes}]}))
    with pytest.raises(ValueError, match=r"processes\[0\]: 'object_type' must be a non-empty string, got None"):
        SimulationConfig.from_json(config_path)


@pytest.mark.parametrize("object_type, object_id", [("order", "order-0"), (None, "Sales-0")])
def test_an_object_is_named_after_its_type_or_without_one_after_its_process(object_type, object_id):
    # Sales announces each order with OrderPlaced{object_id, city}
    sales = ProsimosEngine(ProcessSpec("Sales", "testing_scripts/assets/messaging/sales.bpmn",
                                       "testing_scripts/assets/messaging/sales.json", 1, object_type), START, seed=1)
    published = []
    while sales.next_event_time() is not None:
        published.extend(sales.step())

    assert [message.attributes["object_id"] for message in published] == [object_id]


def test_processes_of_one_object_type_get_ids_numbered_across_them_by_creation_time(tmp_path):
    # Sales and Returns both make orders and each numbers its own from order-0; the output numbers them together
    config = SimulationConfig(one_organization([ProcessSpec(name, "testing_scripts/assets/messaging/sales.bpmn",
                                                            "testing_scripts/assets/messaging/sales.json", 4, "order")
                                                for name in ("Sales", "Returns")]), START, 1)
    report = run_multiprocess_simulation(config, tmp_path / "log.csv", ocel_out_path=tmp_path / "log.json")

    assert sorted(case.object_id for _, case in report.objects) == [f"order-{case}" for case in range(4) for _ in "SR"]
    in_creation_order = sorted(report.objects, key=lambda pair: (pair[1].created, pair[0] != "Sales"))
    ids = {(process, case.object_id): f"order-{number}" for number, (process, case) in enumerate(in_creation_order)}
    assert [process for process, _ in in_creation_order] != ["Sales"] * 4 + ["Returns"] * 4  # the processes interleave
    with open(tmp_path / "log.json") as file:
        ocel = json.load(file)
    assert sorted(obj["id"] for obj in ocel["objects"]) == sorted(f"order-{number}" for number in range(8))
    # each object's events are its case's rows of the log
    events = Counter((event["relationships"][0]["objectId"], event["type"], event["time"]) for event in ocel["events"])
    log = pd.read_csv(tmp_path / "log.csv", parse_dates=["end_time"])
    rows = Counter((ids[(process, f"order-{case}")], activity, end.strftime("%Y-%m-%dT%H:%M:%S.%fZ"))
                   for process, case, activity, end
                   in log[["process", "case_id", "activity", "end_time"]].itertuples(index=False))
    assert events == rows


def test_objects_created_at_the_same_moment_go_by_process_order_then_case_number():
    later = START.replace(minute=1)
    objects = [("A", CaseObject("x-0", later)), ("A", CaseObject("x-1", later)),
               ("B", CaseObject("x-0", later)), ("B", CaseObject("x-1", START))]

    assert object_ids({"B": OcelProcess("x"), "A": OcelProcess("x"), "C": OcelProcess(None)}, objects) == {
        ("B", "x-1"): "x-0", ("B", "x-0"): "x-1", ("A", "x-0"): "x-2", ("A", "x-1"): "x-3"}


def _row(process, case, end):
    """A logged task of the case, so that the writer writes its object: an instant one, enabled, started and
    completed at end."""
    return process, {"case_id": case, "activity": "a", "resource": "R", "enable_time": end, "start_time": end,
                     "end_time": end}


def test_a_value_copied_at_a_catch_event_is_a_later_attribute_value(tmp_path):
    # orders wait at the dock; a truck at 09:30 takes the first two and copies its id into them
    orders = ProsimosEngine(ProcessSpec("Orders", "testing_scripts/assets/messaging/orders_and_trucks.bpmn",
                                        "testing_scripts/assets/messaging/orders_and_trucks.json", 2, "order"),
                            START, None, seed=1)
    carrier = ScriptedEngine("Carrier")
    carrier.publish_at(START.replace(minute=30), "Truck", dock="Tartu", object_id="Carrier-0")
    report = orchestrate({"Orders": orders, "Carrier": carrier}, None, 1)

    write_ocel(tmp_path / "log.json", {"Orders": OcelProcess("order", attributes=("truck_id",))}, report.objects,
               [_row("Orders", 0, START.replace(minute=30))])

    with open(tmp_path / "log.json") as file:
        objects = {obj["id"]: obj["attributes"] for obj in json.load(file)["objects"]}
    assert objects["order-0"] == [{"name": "truck_id", "value": "Carrier-0", "time": "2024-01-01T09:30:00.000000Z"}]



# objects without events

def test_an_object_no_event_refers_to_is_left_out_with_its_links_but_catalogue_objects_are_written(tmp_path):
    # p-0 has a task and a message event, which links q-1; p-1 and q-0 have no event and no message links them
    objects = [("P", CaseObject(f"p-{case}", START)) for case in range(2)] + [
        ("Q", CaseObject(f"q-{case}", START.replace(minute=case))) for case in range(2)]
    sent = START.replace(minute=5)
    write_ocel(tmp_path / "log.json", {"P": OcelProcess("p"), "Q": OcelProcess("q")}, objects,
               [_row("P", 0, sent)], None, [MessageEvent("P", "p-0", "Throw", "item sent", sent, sent,
                                                         [(("Q", "q-1"), "item", False)])],
               {("P", "p-0"): [(("Q", "q-0"), "waits for"), (("Q", "q-1"), "ships")],
                ("P", "p-1"): [("c1", "placed by")], "c1": [(("P", "p-0"), "places"), (("P", "p-1"), "places")]},
               [("customer", "c1", []), ("customer", "c2", [])])

    with open(tmp_path / "log.json") as file:
        ocel = json.load(file)
    # the objects written are numbered without gaps: Q's case 1 is q-0
    assert {obj["id"]: [(link["objectId"], link["qualifier"]) for link in obj["relationships"]]
            for obj in ocel["objects"]} == {"p-0": [("q-0", "ships")], "q-0": [], "c1": [("p-0", "places")], "c2": []}
    assert [[link["objectId"] for link in event["relationships"]] for event in ocel["events"]] == [
        ["p-0"], ["p-0", "q-0"]]


# one value per attribute and moment

def test_of_several_values_at_one_moment_only_the_last_is_written_and_a_starting_0_is_left_out(tmp_path):
    later = START.replace(minute=30)
    # weight starts at 0 and takes 3 messages at 09:00 and one at 09:30; total is a real 0, written by a message
    package = CaseObject("package-0", START, [
        ("weight", 0, START), ("total", 0, START), ("weight", 0.5, START), ("weight", 1.2, START),
        ("weight", 2.0, START), ("weight", 2.7, later)], only_started=("weight",))

    write_ocel(tmp_path / "log.json", {"Packaging": OcelProcess("package", attributes=("weight", "total"))},
               [("Packaging", package)], [_row("Packaging", 0, later)])

    with open(tmp_path / "log.json") as file:
        [written] = json.load(file)["objects"]
    assert [(value["name"], value["value"], value["time"][11:16]) for value in written["attributes"]] == [
        ("total", 0, "09:00"), ("weight", 2.0, "09:00"), ("weight", 2.7, "09:30")]


# a value cleared: back to None after a value was written

def _cleared_truck(tmp_path):
    """The OCEL file of one order waiting at the dock, its truck_id drawn as "none yet" when it is created, at 09:00;
    a truck at 09:30 whose object_id is None copies None into it."""
    with open("testing_scripts/assets/messaging/orders_and_trucks.json") as file:
        settings = json.load(file)
    settings["case_attributes"] = [{"name": "truck_id", "type": "discrete", "values": [{"key": "none yet",
                                                                                           "value": 1.0}]}]
    (tmp_path / "orders.json").write_text(json.dumps(settings))
    orders = ProsimosEngine(ProcessSpec("Orders", "testing_scripts/assets/messaging/orders_and_trucks.bpmn",
                                        str(tmp_path / "orders.json"), 1, "order"), START, None, seed=1)
    carrier = ScriptedEngine("Carrier")
    carrier.publish_at(START.replace(minute=30), "Truck", dock="Tartu", object_id=None)
    report = orchestrate({"Orders": orders, "Carrier": carrier}, None, 1)
    write_ocel(tmp_path / "log.json", {"Orders": OcelProcess("order", attributes=("truck_id",))}, report.objects,
               [_row("Orders", 0, START.replace(minute=30))])
    return tmp_path / "log.json"


def test_a_message_that_copies_none_over_a_value_writes_a_clearing_at_that_moment(tmp_path):
    with open(_cleared_truck(tmp_path)) as file:
        [order] = json.load(file)["objects"]

    assert order["attributes"] == [{"name": "truck_id", "value": "none yet", "time": "2024-01-01T09:00:00.000000Z"},
                                   {"name": "truck_id", "value": None, "time": "2024-01-01T09:30:00.000000Z"}]


def test_pm4py_reads_a_clearing_as_a_change_to_no_value(tmp_path):
    pm4py = pytest.importorskip("pm4py")  # not a dependency of Prosimos

    read = pm4py.read_ocel2_json(str(_cleared_truck(tmp_path)))

    assert read.objects[["ocel:oid", "truck_id"]].to_dict("records") == [{"ocel:oid": "order-0",
                                                                         "truck_id": "none yet"}]
    [change] = read.object_changes.to_dict("records")
    assert (change["ocel:field"], change["truck_id"], change["ocel:timestamp"]) == ("truck_id", None, START.replace(
        minute=30))


def test_only_a_value_written_before_is_cleared(tmp_path):
    # note never has a value; color is set at 09:00, set again and cleared at 09:30 (only the clearing is the last),
    # cleared again at 09:45 (nothing more to clear); size is set and cleared at 09:00 alone, so the file never
    # showed it
    at = [START.replace(minute=minute) for minute in (0, 30, 45)]
    order = CaseObject("order-0", START, [
        ("note", None, at[0]), ("note", None, at[1]), ("color", "red", at[0]), ("color", "blue", at[1]),
        ("color", None, at[1]), ("color", None, at[2]), ("size", "L", at[0]), ("size", None, at[0])])

    write_ocel(tmp_path / "log.json", {"Sales": OcelProcess("order", attributes=("note", "color", "size"))},
               [("Sales", order)], [_row("Sales", 0, at[2])])

    with open(tmp_path / "log.json") as file:
        [written] = json.load(file)["objects"]
    assert [(value["name"], value["value"], value["time"][11:16]) for value in written["attributes"]] == [
        ("color", "red", "09:00"), ("color", None, "09:30")]


def test_every_order_management_package_with_items_has_one_weight_the_sum_of_its_items(management_run):
    _, _, ocel, _ = management_run
    weights = {obj["id"]: [value["value"] for value in obj["attributes"] if value["name"] == "weight"]
               for obj in ocel["objects"]}
    packages = [obj for obj in ocel["objects"] if obj["type"] == "package" and obj["relationships"]]

    assert packages
    for package in packages:
        items = [link["objectId"] for link in package["relationships"] if link["qualifier"] == "contains"]
        assert weights[package["id"]] == [pytest.approx(sum(weights[item][0] for item in items))]


# ocel_attributes

@pytest.mark.parametrize("listed, written", [(("city",), {"city"}), ((), set())])
def test_only_the_listed_attributes_become_object_attributes(tmp_path, listed, written):
    # Sales draws a city for every order; its objects carry it only if ocel_attributes lists it
    config = SimulationConfig(one_organization([ProcessSpec("Sales", "testing_scripts/assets/messaging/sales.bpmn",
                                                            "testing_scripts/assets/messaging/sales.json", 3, "order",
                                                            ocel_attributes=listed)]), START, 1)
    run_multiprocess_simulation(config, None, ocel_out_path=tmp_path / "log.json")

    with open(tmp_path / "log.json") as file:
        orders = [obj for obj in json.load(file)["objects"] if obj["type"] == "order"]
    assert len(orders) == 3 and all({attribute["name"] for attribute in obj["attributes"]} == written for obj in orders)


@pytest.mark.parametrize("process, name", [
    ("Sales", "items"),  # drawn in case_attributes
    ("Sales", "customer"),  # picked
    ("Warehouse", "price"),  # brought with with
    ("Warehouse", "order_id"),  # copied
    ("Packaging", "item_ids"),  # appended
    ("Packaging", "weight"),  # aggregated
])
def test_ocel_attributes_may_name_every_attribute_the_objects_have(process, name):
    config = order_management_config(10)
    config = SimulationConfig(one_organization([dataclasses.replace(spec, ocel_attributes=(name,))
                                                if spec.name == process else spec for spec in config.processes],
                                               config.catalogue),
                              config.start_datetime, config.seed)

    assert next(spec for spec in config.processes if spec.name == process).ocel_attributes == (name,)


def test_ocel_attributes_naming_an_attribute_the_objects_never_have_are_rejected():
    config = order_management_config(10)
    processes = [dataclasses.replace(spec, ocel_attributes=("weight", "colour")) if spec.name == "Warehouse" else spec
                 for spec in config.processes]

    with pytest.raises(ValueError, match=r"Invalid ocel_attributes: organizations\[0\].processes\[1\].ocel_attributes "
                                         r"names \['colour'\], which the objects of process Warehouse never have"):
        SimulationConfig(one_organization(processes, config.catalogue), config.start_datetime, config.seed)


def test_ocel_attributes_that_arent_a_list_of_names_are_rejected(tmp_path):
    config_path = tmp_path / "simulation.json"
    config_path.write_text(json.dumps({"start_time": "2024-01-01T09:00:00+00:00", "organizations": [
        {"name": "Organization", "processes": [
            {"name": "Sales", "bpmn_path": "s.bpmn", "json_path": "s.json", "arrivals": 1, "ocel_attributes": "city"}]}]}))

    with pytest.raises(ValueError, match=r"processes\[0\]: 'ocel_attributes' must be a list of attribute names, got 'city'"):
        SimulationConfig.from_json(config_path)
