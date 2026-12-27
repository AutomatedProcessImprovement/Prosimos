"""
The Order Management example (docs/order-management.md): orders, items and packages, three processes run
together on 100 orders with a fixed seed, by seven people on one calendar.
"""
import dataclasses
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime, time, timedelta
from pathlib import Path

import pandas as pd
import pm4py
import pytest
from click.testing import CliRunner

from cli.diff_res_bpsim import cli
from prosimos.multiprocess.runner.config import SimulationConfig
from prosimos.multiprocess.runner.run import run_multiprocess_simulation
from testing_scripts.multiprocess.orchestrator_settings import settings_of, short
CONFIG = "testing_scripts/assets/order_management/simulation.json"  # seed 1
SHOP = "testing_scripts/assets/order_management/shop.json"  # 2,000 orders, 1,450 packing rounds
ORDERS = 100
# enough rounds to pack every item: restocked items are picked up to a week after the last order
ROUNDS = 100
# a reminder is due 20 days on the clock after the confirmation or the previous reminder
REMINDER_GAP = timedelta(days=20)
# the staff, each pool on the one staff calendar, Monday to Friday 9:00-17:00; the instant tasks are recorded by
# System, around the clock
STAFF = {"Sales clerk": 1, "Warehouse worker": 2, "Packer": 1, "Courier": 3}
OPENS, CLOSES = time(9), time(17)
# each task's work time, in minutes
WORK = {"confirm order": (5, 15), "payment reminder": (2, 5), "pay order": (2, 5), "item out of stock": (1, 3),
        "reorder item": (5, 10), "pick item": (3, 10), "create package": (10, 20), "send package": (60, 240),
        "failed delivery": (0, 0), "package delivered": (0, 0)}


def order_management_config(orders=ORDERS, rounds=ROUNDS):
    config = SimulationConfig.from_json(CONFIG)
    cases = {"Sales": orders, "Packaging": rounds}
    [shop] = settings_of(config)  # with its catalogues and their changes
    return dataclasses.replace(config, organizations=[dataclasses.replace(shop, processes=[
        dataclasses.replace(spec, arrivals=cases.get(spec.name, spec.arrivals)) for spec in shop.processes])])


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """One 100-order run: the report, the merged log, and the path of the OCEL file."""
    folder = tmp_path_factory.mktemp("order_management")
    report = run_multiprocess_simulation(order_management_config(), folder / "log.csv",
                                         ocel_out_path=folder / "log.json")
    log = pd.read_csv(folder / "log.csv", parse_dates=["enable_time", "start_time", "end_time"])
    return report, log, folder / "log.json"


def _packages(report):
    """Package case id -> the ItemPicked messages it claimed, in the order it claimed them, with when."""
    picked = {message.id: message for message in report.published if message.type == "ItemPicked"}
    claimer = {record.message_id: record.claimers[0].case_id for record in report.message_records if record.claimers}
    packages = defaultdict(list)
    for message_id, process, time in report.claims:
        if process == "Packaging":
            packages[claimer[message_id]].append((picked[message_id], time))
    return packages


def package_items(report):
    """Package case id -> the ids of the items it took, in the order it claimed them."""
    return {package: [message.attributes["item"] for message, _ in claimed]
            for package, claimed in _packages(report).items()}


def _joined(report, process):
    """Case id -> object type -> the ids of the objects that joined the case, in order."""
    joined = defaultdict(lambda: defaultdict(list))
    for join in report.object_links[process][0]:
        joined[join.case_id][join.object_type].append(join.object_id)
    return joined


def _placed(report):
    """Order id -> when it was placed: when place order created it and sent its ProductOrdered messages."""
    return {message.attributes["order"]: message.time for message in report.published
            if message.type == "ProductOrdered"}


def _ocel(written):
    """The OCEL file, given as its path or already read."""
    return written if isinstance(written, dict) else json.loads(Path(written).read_text())


def _attributes(obj):
    """An object's latest value of each attribute."""
    return {attribute["name"]: attribute["value"] for attribute in obj["attributes"]}


def _rows(log, process, activity=None):
    rows = log[log["process"] == process]
    return rows if activity is None else rows[rows["activity"] == activity]


def _work_seconds(start, end):
    """The seconds from start to end that fall in the staff's hours."""
    total, day = 0.0, start.date()
    while day <= end.date():
        if day.weekday() < 5:
            opens, closes = (datetime.combine(day, moment, tzinfo=start.tzinfo) for moment in (OPENS, CLOSES))
            total += max((min(end, closes) - max(start, opens)).total_seconds(), 0)
        day += timedelta(days=1)
    return total


def _in_staff_hours(moment):
    return moment.weekday() < 5 and OPENS <= moment.time() <= CLOSES


def _sales_cases(log):
    return set(_rows(log, "Sales")["case_id"])


def _products(report):
    """Order id -> its products, one per item, as its ProductOrdered messages name them: a product picked twice is
    one object that joined the order's case once, and two entries of its list."""
    products = defaultdict(list)
    for message in report.published:
        if message.type == "ProductOrdered":
            products[message.attributes["order"]].append(message.attributes["product"])
    return products


def _orders(report):
    """Order id -> (its Sales case number, its customer, its products)."""
    orders = {}
    for case, joined in _joined(report, "Sales").items():
        [order], [customer] = joined["order"], joined["customer"]
        orders[order] = (case, customer, _products(report)[order])
    return orders


def test_every_order_publishes_one_product_ordered_per_item_with_its_customer(run):
    report, log, _ = run

    item_counts = _rows(log, "Sales").groupby("case_id")["item_count"].first()
    orders = _orders(report)
    assert len(orders) == len(item_counts) == ORDERS
    for order, (case, customer, products) in orders.items():
        assert len(products) == item_counts[case]
        # the products picked, each object once in the order they were picked
        assert list(dict.fromkeys(products)) == _joined(report, "Sales")[case]["product"]
    customers = {order: customer for order, (_, customer, _) in orders.items()}
    assert all(message.attributes["customer"] == customers[message.attributes["order"]]
               for message in report.published if message.type == "ProductOrdered")


def test_every_item_case_receives_one_product_and_its_order_and_copies_the_customer(run):
    report, log, _ = run

    ordered = sorted((order, product) for order, (_, _, products) in _orders(report).items() for product in products)
    customers = {order: customer for order, (_, customer, _) in _orders(report).items()}
    logged = _rows(log, "Warehouse").groupby("case_id")["customer"].first()
    received = []
    for case, joined in _joined(report, "Warehouse").items():
        [order], [product] = joined["order"], joined["product"]
        received.append((order, product))
        assert logged[case] == customers[order]
    assert sorted(received) == ordered


def test_every_package_holds_all_of_one_customer_s_waiting_items_oldest_first(run):
    report, _, _ = run

    position = {message.id: index for index, message in enumerate(report.published)}  # in the order published
    picked = [message for message in report.published if message.type == "ItemPicked"]
    packages = _packages(report)
    taken = set()
    # the packages in the order they claimed their first item
    for package in sorted(packages, key=lambda package: report.claims.index(
            next(claim for claim in report.claims if claim[0] == packages[package][0][0].id))):
        claimed = [message for message, _ in packages[package]]
        [time] = {time for _, time in packages[package]}  # a round takes its items at once
        waiting = [message for message in picked if message.time <= time and message.id not in taken]
        oldest = waiting[0]
        same_customer = [message for message in waiting if message.attributes["customer"] == oldest.attributes["customer"]]
        assert [message.id for message in claimed] == sorted((message.id for message in same_customer), key=position.get)
        taken.update(message.id for message in claimed)
    assert taken == {message.id for message in picked}  # every item is in a package, and in one only


def test_an_item_weighs_what_its_product_weighs_and_a_package_the_sum_of_its_items(run):
    report, _, ocel_path = run

    objects = {obj["id"]: obj for obj in _ocel(ocel_path)["objects"]}
    items = [obj for obj in objects.values() if obj["type"] == "item"]
    for item in items:
        [product] = [relation["objectId"] for relation in item["relationships"] if relation["qualifier"] == "is a"]
        assert _attributes(item)["product"] == product
        assert {key: _attributes(item)[key] for key in ("weight", "price")} == _attributes(objects[product])
    weight = {item["id"]: _attributes(item)["weight"] for item in items}
    picked = [message for message in report.published if message.type == "ItemPicked"]
    # what ItemPicked carries in its objects part
    assert all(message.objects == {message.attributes["item"]: {"weight": weight[message.attributes["item"]]}}
               for message in picked)
    packages = _joined(report, "Packaging")
    for case, contents in package_items(report).items():
        [package] = packages[case]["package"]
        assert [link["objectId"] for link in objects[package]["relationships"]] == contents  # contains
        assert _attributes(objects[package])["weight"] == pytest.approx(sum(weight[item] for item in contents))


def test_product_weights_are_written_only_in_the_catalogue():
    folder = Path(CONFIG).parent
    products = [product["id"] for product in json.loads(Path(SHOP).read_text())["catalogues"]["product"]]
    for settings in folder.glob("*.json"):
        if settings.name not in ("simulation.json", "shop.json"):
            assert not any(product in settings.read_text() for product in products), settings.name


def test_only_warehouse_events_link_a_product_and_only_place_and_confirm_order_link_a_customer(run):
    # the Warehouse's item case holds its one product; Sales' products have link_events [], Packaging holds none, and
    # the customer's link_events name place order and confirm order
    _, log, ocel_path = run

    ocel = _ocel(ocel_path)
    warehouse = set(_rows(log, "Warehouse")["activity"]) | {"item ordered", "item picked"}
    object_type = {obj["id"]: obj["type"] for obj in ocel["objects"]}
    product_of = {obj["id"]: _attributes(obj)["product"] for obj in ocel["objects"] if obj["type"] == "item"}
    with_customer = set()
    for event in ocel["events"]:
        linked = [(link["objectId"], link["qualifier"]) for link in event["relationships"]]
        items = {object_id for object_id, _ in linked if object_type[object_id] == "item"}
        products = {(object_id, qualifier) for object_id, qualifier in linked if object_type[object_id] == "product"}
        if event["type"] in warehouse:
            [item] = items
            assert products == {(product_of[item], "product")}
        else:
            assert products == set()
        if any(object_type[object_id] == "customer" for object_id, _ in linked):
            with_customer.add(event["type"])
    assert with_customer == {"place order", "confirm order"}


# the order chooses its products: Sales picks one per item, prices the order, and names each product in its
# ProductOrdered; the Warehouse's item copies it, with the product's weight and price from the catalogue

PRODUCT_PRICE = {product["id"]: product["attributes"]["price"]
                 for product in json.loads(Path(SHOP).read_text())["catalogues"]["product"]}
START = datetime.fromisoformat(json.loads(Path(CONFIG).read_text())["start_time"])
# inflation: every product's price rises by 3% every 60 days from the start of the run, rounded to cents
RISE_EVERY = timedelta(days=60)


def _price_at(product, moment):
    """A product's price at moment, by its id outside Shop."""
    price = PRODUCT_PRICE[short(product)]
    for _ in range((moment - START) // RISE_EVERY):
        price = round(price * 1.03, 2)
    return price


def _order_products(report, log):
    """Order id -> (its products, its price as Sales logs it)."""
    prices = _rows(log, "Sales").groupby("case_id")["price"].first()
    return {order: (products, prices[case]) for order, (case, _, products) in _orders(report).items()}


@pytest.fixture(scope="module")
def inflation_run(tmp_path_factory):
    """One 1,000-order run, placed over about six and a half months, through three price rises: the report, the
    merged log, and the OCEL file."""
    folder = tmp_path_factory.mktemp("inflation")
    report = run_multiprocess_simulation(order_management_config(1000), folder / "log.csv",
                                         ocel_out_path=folder / "log.json")
    with open(folder / "log.json") as file:
        return report, pd.read_csv(folder / "log.csv"), json.load(file)


@pytest.mark.parametrize("which, orders", [("run", ORDERS), ("inflation_run", 1000)])
def test_every_order_costs_5_plus_its_items_prices_when_it_is_placed(request, which, orders):
    report, log, written = request.getfixturevalue(which)

    placed = _placed(report)
    item_prices = defaultdict(float)
    for item in (obj for obj in _ocel(written)["objects"] if obj["type"] == "item"):
        [order] = [link["objectId"] for link in item["relationships"] if link["qualifier"] == "part of"]
        item_prices[order] += _attributes(item)["price"]
    prices = _order_products(report, log)
    assert len(prices) == orders
    assert all(price == pytest.approx(5.00 + sum(_price_at(product, placed[order]) for product in products))
               and price == pytest.approx(5.00 + item_prices[order]) for order, (products, price) in prices.items())


def test_orders_for_the_same_product_placed_months_apart_have_different_prices(inflation_run):
    report, log, _ = inflation_run
    placed = _placed(report)

    # orders of one item, by product: (rises before it was placed, its price)
    single = defaultdict(set)
    for order, (products, price) in _order_products(report, log).items():
        if len(products) == 1:
            single[products[0]].add(((placed[order] - START) // RISE_EVERY, price))

    rises = {rise for priced in single.values() for rise, _ in priced}
    assert rises == {0, 1, 2, 3}
    # one price per product between two rises, a higher one after each
    for priced in single.values():
        assert len({price for _, price in priced}) == len({rise for rise, _ in priced})
        assert sorted(priced) == sorted(priced, key=lambda found: found[1])


def test_the_ocel_file_shows_each_product_s_price_history(inflation_run):
    _, _, ocel = inflation_run
    end = max(datetime.fromisoformat(event["time"].replace("Z", "+00:00")) for event in ocel["events"])
    rises = (end - START) // RISE_EVERY

    for product in (obj for obj in ocel["objects"] if obj["type"] == "product"):
        moments = [START + rise * RISE_EVERY for rise in range(rises + 1)]
        assert [(value["name"], value["value"], value["time"]) for value in product["attributes"]
                if value["name"] == "price"] == [
            ("price", _price_at(product["id"], moment), moment.strftime("%Y-%m-%dT%H:%M:%S.%fZ")) for moment in moments]


def test_each_item_is_part_of_its_order_and_its_products_are_the_order_s_as_often_as_the_list_holds_them(run):
    report, log, ocel_path = run

    products = defaultdict(list)
    for item in (obj for obj in _ocel(ocel_path)["objects"] if obj["type"] == "item"):
        [order] = [link["objectId"] for link in item["relationships"] if link["qualifier"] == "part of"]
        products[order].append(_attributes(item)["product"])
    assert {order: Counter(listed) for order, listed in products.items()} == {
        order: Counter(listed) for order, (listed, _) in _order_products(report, log).items()}


def test_each_product_object_appears_once_and_each_pick_item_links_its_item_s_product(run):
    _, _, ocel_path = run

    ocel = _ocel(ocel_path)
    assert sorted(obj["id"] for obj in ocel["objects"] if obj["type"] == "product") == sorted(
        f"Shop-product-{product}" for product in PRODUCT_PRICE)
    object_type = {obj["id"]: obj["type"] for obj in ocel["objects"]}
    product_of = {obj["id"]: _attributes(obj)["product"] for obj in ocel["objects"] if obj["type"] == "item"}
    picks = [event for event in ocel["events"] if event["type"] == "pick item"]
    assert len(picks) == 2 * len(product_of)  # each pick's start and complete events
    for event in picks:
        linked = {object_type[link["objectId"]]: link["objectId"] for link in event["relationships"]}
        assert linked == {"item": linked["item"], "product": product_of[linked["item"]]}


def test_the_order_s_price_is_written_as_an_object_attribute(run):
    report, log, ocel_path = run

    orders = {obj["id"]: obj for obj in _ocel(ocel_path)["objects"] if obj["type"] == "order"}
    assert all([(value["name"], value["value"]) for value in orders[order]["attributes"]]
               == [("price", pytest.approx(price))] for order, (_, price) in _order_products(report, log).items())


def test_pm4py_reads_the_simulated_file(run):
    _, _, ocel_path = run

    with open(ocel_path) as file:
        written = json.load(file)
    ocel = pm4py.read_ocel2_json(str(ocel_path))

    assert len(ocel.events) == len(written["events"])
    # pm4py leaves out objects that no event refers to; the file has none, so both count the same objects
    assert sorted(ocel.objects["ocel:oid"]) == sorted(obj["id"] for obj in written["objects"])


def test_every_order_ends_paid(run):
    report, log, _ = run

    assert set(_rows(log, "Sales", "pay order")["case_id"]) == _sales_cases(log)
    assert len(_sales_cases(log)) == ORDERS
    assert not any(process == "Sales" for process, _ in report.stalled)


def test_after_confirmation_and_each_reminder_an_order_waits_for_the_customer_or_is_reminded_20_days_later(run):
    _, log, _ = run

    confirmed = _rows(log, "Sales", "confirm order").groupby("case_id")["end_time"].first()
    paying = _rows(log, "Sales", "pay order").groupby("case_id")["enable_time"].first()
    reminders = _rows(log, "Sales", "payment reminder").groupby("case_id")
    due = reminders["enable_time"].apply(sorted)
    done = reminders["end_time"].apply(sorted)
    assert 0 < len(due) < len(confirmed)  # some orders were reminded, not all
    waited = []
    for order in _sales_cases(log):
        # each choice is made when the confirmation or the previous reminder is done
        chosen = [confirmed[order]] + done.get(order, [])
        assert [earlier + REMINDER_GAP for earlier in chosen[:-1]] == due.get(order, [])
        # paying: the customer's timer, then pay order
        assert paying[order] > chosen[-1]
        waited.append((paying[order] - chosen[-1]).total_seconds())
    assert 2 * 86400 < statistics.mean(waited) < 4 * 86400  # the customer pays after 3 days on average


def test_at_the_end_the_only_stalled_cases_are_packing_rounds_that_never_took_an_item(run):
    report, _, _ = run

    assert report.stalled  # with this seed, the last few rounds find no items left
    assert all(process == "Packaging" and case.event_id == "Catch_Items" for process, case in report.stalled)
    assert not {case.case_id for _, case in report.stalled} & set(_packages(report))
    assert len(report.stalled) + len(_packages(report)) == ROUNDS
    assert report.unclaimed == [] and report.discards == []


def test_seven_people_work_monday_to_friday_9_to_17_and_system_records_the_instant_tasks():
    folder = Path(CONFIG).parent
    staff, system_tasks = {}, set()
    for name in ("sales.json", "warehouse.json", "packaging.json"):
        settings = json.loads((folder / name).read_text())
        calendars = {calendar["id"]: calendar["time_periods"] for calendar in settings["resource_calendars"]}
        durations = {task["task_id"]: task["resources"][0] for task in settings["task_resource_distribution"]}
        for profile in settings["resource_profiles"]:
            for resource in profile["resource_list"]:
                if resource["id"] == "System":
                    system_tasks.update(resource["assigned_tasks"])
                    assert all(durations[task]["distribution_params"] == [{"value": 0}] for task in resource["assigned_tasks"])
                else:
                    staff[resource["id"]] = resource["amount"]
                    assert calendars[resource["calendar"]] == [
                        {"from": "MONDAY", "to": "FRIDAY", "beginTime": "09:00:00", "endTime": "17:00:00"}]

    assert staff == STAFF
    assert system_tasks == {"Failed_Delivery", "Package_Delivered"}


def test_no_staff_task_starts_or_ends_outside_the_staff_s_hours(run):
    _, log, _ = run

    staff = log[log["resource"].str.rsplit("_", n=1).str[0].isin(STAFF)]
    assert set(staff["resource"].str.rsplit("_", n=1).str[0]) == set(STAFF)
    assert all(_in_staff_hours(moment.to_pydatetime()) for moment in [*staff["start_time"], *staff["end_time"]])
    # the instant tasks happen when they are due, at any hour
    instant = log[log["resource"] == "System"]
    assert (instant["start_time"] == instant["end_time"]).all() and set(instant["activity"]) == {
        "failed delivery", "package delivered"}


def test_every_task_s_work_time_is_within_its_range(run):
    _, log, _ = run

    for activity, rows in log.groupby("activity"):
        low, high = WORK[activity]
        work = [_work_seconds(start.to_pydatetime(), end.to_pydatetime()) / 60
                for start, end in zip(rows["start_time"], rows["end_time"])]
        assert low - 1e-6 <= min(work) and max(work) <= high + 1e-6, activity
    assert set(log["activity"]) == set(WORK)


def test_the_same_seed_gives_the_same_run(tmp_path):
    first = run_multiprocess_simulation(order_management_config(), tmp_path / "first.csv")
    second = run_multiprocess_simulation(order_management_config(), tmp_path / "second.csv")

    assert first.to_dict() == second.to_dict()
    assert (tmp_path / "first.csv").read_text() == (tmp_path / "second.csv").read_text()


def test_the_same_seed_gives_the_same_run_through_start_orchestration(tmp_path):
    # the committed Shop has 2,000 orders; this copy has 100, with the models' absolute paths
    shop = json.loads(Path(SHOP).read_text())
    folder = Path(SHOP).parent.resolve()
    for process in shop["processes"]:
        process["bpmn_path"] = str(folder / process["bpmn_path"])
        process["json_path"] = str(folder / process["json_path"])
        if process["name"] in ("Sales", "Packaging"):
            process["arrivals"] = ORDERS if process["name"] == "Sales" else ROUNDS
    (tmp_path / "shop.json").write_text(json.dumps(shop))
    config_path = tmp_path / "simulation.json"
    config_path.write_text(Path(CONFIG).read_text())

    for name in ("first", "second"):
        result = CliRunner().invoke(cli, ["start-orchestration", "--config", str(config_path),
                                          "--log_out_path", str(tmp_path / f"{name}.csv"),
                                          "--report_out_path", str(tmp_path / f"{name}.json")])
        assert result.exit_code == 0, result.output
    run_multiprocess_simulation(order_management_config(), tmp_path / "python.csv")

    assert (tmp_path / "first.csv").read_text() == (tmp_path / "second.csv").read_text()
    assert (tmp_path / "first.json").read_text() == (tmp_path / "second.json").read_text()
    assert (tmp_path / "first.csv").read_text() == (tmp_path / "python.csv").read_text()
