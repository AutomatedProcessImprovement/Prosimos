"""
OCEL 2.0 output (docs/orchestrator.md).
"""
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest
import pytz

from prosimos.multiprocess.organization.catalogue.model import CataloguePool, Reference
from prosimos.multiprocess.organization.settings import ProcessSpec
from prosimos.multiprocess.runner.config import SimulationConfig
from prosimos.multiprocess.runner.run import run_multiprocess_simulation
from testing_scripts.multiprocess.orchestrator_settings import one_organization

START = pytz.utc.localize(datetime(2024, 1, 1, 9))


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
    picks = (Reference("customer", "uniform"),)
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
    picks = (Reference("customer", "uniform"), Reference("product", "uniform"))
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

    ocel = json.loads(path.read_text())
    events = {event["type"]: event for event in ocel["events"]}
    ids = {obj["type"]: obj["id"] for obj in ocel["objects"]}
    assert [link["objectId"] for link in events["Order placed"]["relationships"]] == [ids["order"]]
    assert [link["objectId"] for link in events["Item ordered"]["relationships"]] == [ids["item"]]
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
    assert [(event["type"], event["relationships"]) for event in events] == [
        ("Take order", []), ("Take order", []), ("Order placed", [])]


def test_each_case_links_its_own_order_and_its_repeated_pool_pick_once(tmp_path):
    assets = Path("testing_scripts/assets/messaging")
    sales = _sales_settings(assets)
    sales["objects"] = {"order": {"created_by": "Start", "single": True}, "customer": {}}
    sales["messages"]["publish"][0]["attributes"] = ["order", "customer"]
    path = tmp_path / "sales.json"
    path.write_text(json.dumps(sales))
    picks = (Reference("customer", "uniform", quantity=2),)
    spec = ProcessSpec("Sales", str(assets / "sales.bpmn"), str(path), 2, references=picks)
    config = SimulationConfig(one_organization([spec], {"customer": CataloguePool(1)}), START, seed=1)
    path = tmp_path / "ocel.json"
    report = run_multiprocess_simulation(config, ocel_out_path=path)
    ocel = json.loads(path.read_text())
    [customer] = [obj["id"] for obj in ocel["objects"] if obj["type"] == "customer"]
    assert len(report.published) == 2
    assert all(message.attributes["customer"] == [customer, customer] for message in report.published)
    links = [[{"objectId": customer, "qualifier": "customer"},
              {"objectId": message.attributes["order"], "qualifier": "order"}] for message in report.published]
    # Take order's start and complete events both link what the case holds from its start on
    for activity, events_per_case in (("Take order", 2), ("Order placed", 1)):
        events = [event for event in ocel["events"] if event["type"] == activity]
        assert sorted(json.dumps(event["relationships"]) for event in events) == sorted(
            json.dumps(case_links) for case_links in links * events_per_case)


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


def _attributes(event):
    return {attribute["name"]: attribute["value"] for attribute in event["attributes"]}


def _task_events(ocel):
    """The events of tasks: those with a lifecycle."""
    return [event for event in ocel["events"] if "lifecycle" in _attributes(event)]


_TYPES = {"Sales": "order", "Warehouse": "item", "Packaging": "package"}


def _task_objects(report):
    """Match CSV case numbers and OCEL task links through the object created by each process."""
    return {(process, join.case_id): join.object_id
            for process, kind in _TYPES.items() for join in report.object_links[process][0]
            if join.object_type == kind}


def _task_owners(log, ocel):
    # The activities of the three processes have distinct names. Packaging tasks link items as well as a package,
    # which "create package" creates: its start doesn't link it yet, so a pair's owner comes from its completion.
    owner_type = {row.activity: _TYPES[row.process] for row in log.itertuples()}
    kinds = {obj["id"]: obj["type"] for obj in ocel["objects"]}
    owners = {}
    for event in _task_events(ocel):
        if _attributes(event)["lifecycle"] == "complete":
            [owners[_attributes(event)["instance_id"]]] = [link["objectId"] for link in event["relationships"]
                                                          if kinds[link["objectId"]] == owner_type[event["type"]]]
    for event in _task_events(ocel):
        yield event, owners[_attributes(event)["instance_id"]]


def _utc(column):
    return pd.to_datetime(column, format="ISO8601").dt.tz_convert("UTC").dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def test_each_task_writes_a_start_and_a_complete_event_at_its_log_row_s_times_linked_to_its_case(management_run):
    report, log, ocel, _ = management_run
    by_case = _task_objects(report)
    owners = [by_case[row.process, row.case_id] for row in log.itertuples()]
    events = Counter((event["type"], _attributes(event)["lifecycle"], event["time"], _attributes(event)["resource"],
                      owner) for event, owner in _task_owners(log, ocel))
    rows = Counter((activity, lifecycle, time, resource, owner)
                   for lifecycle, column in (("start", "start_time"), ("complete", "end_time"))
                   for activity, time, resource, owner in zip(log["activity"], _utc(log[column]), log["resource"],
                                                              owners))
    assert events == rows
    assert [event["id"] for event in ocel["events"]] == [f"e{n}" for n in range(1, len(ocel["events"]) + 1)]
    assert [event["time"] for event in ocel["events"]] == sorted(event["time"] for event in ocel["events"])


def test_a_task_s_two_events_share_an_instance_id_of_its_process_case_and_run_and_the_start_comes_first(
        management_run):
    report, log, ocel, _ = management_run
    pairs = {}
    for number, event in enumerate(_task_events(ocel)):
        attributes = _attributes(event)
        assert [attribute["name"] for attribute in event["attributes"]] == ["lifecycle", "instance_id", "resource"]
        pairs.setdefault(attributes["instance_id"], []).append((attributes["lifecycle"], number, event))
    assert len(pairs) == len(log)
    for instance_id, pair in pairs.items():
        assert [lifecycle for lifecycle, _, _ in pair] == ["start", "complete"]
        (_, _, start), (_, _, complete) = pair
        assert (start["type"], _attributes(start)["resource"]) == (complete["type"], _attributes(complete)["resource"])
    # the runs of a case are numbered from 1 in the order they start
    case_of = {(process, case_id): f"{process}-{case_id}" for process, case_id in zip(log["process"], log["case_id"])}
    for prefix in case_of.values():
        runs = [instance_id for instance_id in pairs if instance_id.rsplit("-", 1)[0] == prefix]
        assert sorted(int(instance_id.rsplit("-", 1)[1]) for instance_id in runs) == list(range(1, len(runs) + 1))
        starts = [pairs[f"{prefix}-{run}"][0][2]["time"] for run in range(1, len(runs) + 1)]
        assert starts == sorted(starts)
    assert len(case_of) == sum(1 for instance_id in pairs if instance_id.endswith("-1"))


def test_an_instant_task_writes_both_events_at_the_same_time_its_start_first(management_run):
    _, _, ocel, _ = management_run

    # recording a delivery takes no time, and System is there around the clock
    pairs = {}
    for number, event in enumerate(ocel["events"]):
        if event["type"] in ("failed delivery", "package delivered"):
            pairs.setdefault(_attributes(event)["instance_id"], []).append(
                (number, event["time"], _attributes(event)["lifecycle"]))
    assert pairs
    for (first, start_time, start), (second, complete_time, complete) in pairs.values():
        assert (start, complete) == ("start", "complete") and first < second and start_time == complete_time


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
    tasks = {"confirm order", "payment reminder", "pay order", "item out of stock", "reorder item", "pick item",
             "create package", "send package", "failed delivery", "package delivered"}
    messages = {"place order", "item ordered", "item picked", "items received"}
    assert {t["name"]: t["attributes"] for t in ocel["eventTypes"]} == {
        **{task: [{"name": "lifecycle", "type": "string"}, {"name": "instance_id", "type": "string"},
                  {"name": "resource", "type": "string"}] for task in tasks},
        **{end: [{"name": "message", "type": "string"}, {"name": "message_type", "type": "string"},
                 {"name": "message_id", "type": "string"}] for end in messages}}


def test_pm4py_reads_the_file(management_run):
    pm4py = pytest.importorskip("pm4py")  # not a dependency of Prosimos
    _, log, ocel, path = management_run

    read = pm4py.read_ocel2_json(str(path))

    assert len(read.events) == len(ocel["events"]) > 2 * len(log)
    assert set(read.objects["ocel:type"]) == {"order", "item", "package", "customer", "product"}
    assert {"lifecycle", "instance_id", "resource"} <= set(read.events.columns)
    assert (read.events["lifecycle"] == "start").sum() == (read.events["lifecycle"] == "complete").sum() == len(log)


def test_every_order_management_package_with_items_has_one_weight_the_sum_of_its_items(management_run):
    _, _, ocel, _ = management_run
    weights = {obj["id"]: [value["value"] for value in obj["attributes"] if value["name"] == "weight"]
               for obj in ocel["objects"]}
    packages = [obj for obj in ocel["objects"] if obj["type"] == "package" and obj["relationships"]]

    assert packages
    for package in packages:
        items = [link["objectId"] for link in package["relationships"] if link["qualifier"] == "contains"]
        assert weights[package["id"]] == [pytest.approx(sum(weights[item][0] for item in items))]
