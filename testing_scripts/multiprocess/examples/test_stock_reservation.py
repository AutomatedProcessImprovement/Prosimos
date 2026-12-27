"""
The Stock Reservation example (docs/stock-reservation.md): Sales quotes the products of each order to the two
warehouses, which make items and ship each order's portion as one Shipment. The stories of the base run, seed 1,
and the one it doesn't tell, an order that gives up too late, of the first seed that does, 2.
"""
import csv
import dataclasses
import json
from datetime import datetime, timedelta

import pytest
import pytz

from prosimos.multiprocess.runner.config import SimulationConfig
from prosimos.multiprocess.runner.run import run_multiprocess_simulation
from testing_scripts.multiprocess.examples.stock_reservation_runs import created, item_cases
from testing_scripts.multiprocess.orchestrator_settings import short

CONFIG = "testing_scripts/assets/stock_reservation/simulation.json"  # seed 1, 20 orders


def at(day, clock):
    """2024-01-<day> at clock, UTC."""
    return pytz.utc.localize(datetime.fromisoformat(f"2024-01-{day:02d}T{clock}"))


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return tmp_path_factory.mktemp("stock_reservation")


@pytest.fixture(scope="module")
def run(folder):
    """The report of the base run, and its log rows; its OCEL file is written to the folder."""
    report = run_multiprocess_simulation(SimulationConfig.from_json(CONFIG), folder / "log.csv",
                                         ocel_out_path=folder / "ocel.json")
    with open(folder / "log.csv") as file:
        return report, list(csv.DictReader(file))


@pytest.fixture(scope="module")
def run_2(folder):
    """The report of the base run with seed 2, and its log rows."""
    config = dataclasses.replace(SimulationConfig.from_json(CONFIG), seed=2)
    report = run_multiprocess_simulation(config, folder / "log_2.csv")
    with open(folder / "log_2.csv") as file:
        return report, list(csv.DictReader(file))


@pytest.fixture(scope="module")
def ocel(run, folder):
    with open(folder / "ocel.json") as file:
        return json.load(file)


def _order(report, case):
    """The order the Sales case, (process, case id), created."""
    return created(report, "Sales", "order")[case]


def _asked(report, case):
    """The quote and modify messages of the Sales case's order, by id: (time, products by their short ids)."""
    return {message.id: (message.time, [short(line.attributes["product"]) for line in message.quote.lines])
            for message in report.published
            if message.source == "Sales" and message.type in ("ItemQuote", "QuoteModified")
            and message.attributes["order"] == _order(report, case)}


def _replies(report, case):
    """The orchestrator's replies to the Sales case's order: (time, type, ready_by or earliest, portions)."""
    return [(message.time, message.type, message.attributes.get("ready_by", message.attributes.get("earliest")),
             message.attributes.get("portions")) for message in report.published
            if message.source == "orchestrator" and message.attributes["request"] == _order(report, case)]


def _taken(report, message_ids):
    """Which items took the lines the messages reserved, and when: (warehouse, item's case id, time), in time
    order."""
    return sorted(((claimer.process, claimer.case_id, claimer.at) for record in report.message_records
                   if record.message_id in message_ids for claimer in record.claimers), key=lambda taken: taken[2])


def _shipments(report, case):
    """The Shipments of the Sales case's order: (time, warehouse, its items' cases)."""
    made_by = item_cases(report)
    return [(message.time, message.source, [made_by[item] for item in message.attributes["item"]])
            for message in report.published
            if message.type == "Shipment" and message.attributes["order"] == _order(report, case)]


def _activities(rows, process, case):
    """The case's tasks: (activity, end time)."""
    return [(row["activity"], datetime.fromisoformat(row["end_time"])) for row in rows
            if row["process"] == process and row["case_id"] == case]


def test_the_run_quotes_twenty_orders_with_every_outcome(run):
    report, _ = run

    assert report.quotes == {"ItemQuote": {"accepted": 14, "declined": 6, "canceled": 0, "cancel_too_late": 0,
                                           "modified_accepted": 1, "modified_declined": 1, "declined_as_second": 0}}
    assert report.engine_warnings == [] and report.warnings == []


def test_a_quote_split_over_two_warehouses_ships_one_shipment_from_each(run):
    # Sales-1 asks two iPads and a MacBook at 09:26: Tartu promises an iPad, Tallinn the other iPad and the MacBook
    report, rows = run
    asked = _asked(report, ("Sales", 1))

    assert list(asked.values()) == [(at(1, "09:26:27.404228"), ["iPad", "iPad", "MacBook"])]
    assert _replies(report, ("Sales", 1)) == [(at(1, "09:26:27.404228"), "QuoteAccepted", at(1, "22:00"), 2)]
    assert _taken(report, asked) == [("TartuWarehouse", 2, at(1, "14:00")),
                                     ("TallinnWarehouse", 1, at(1, "16:00")),
                                     ("TallinnWarehouse", 2, at(1, "16:00"))]
    # each portion is one Shipment, picked in 15 minutes; Sales closes the order once both came, before 22:00
    assert _shipments(report, ("Sales", 1)) == [
        (at(1, "14:15"), "TartuWarehouse", [("TartuWarehouse", 2)]),
        (at(1, "16:15"), "TallinnWarehouse", [("TallinnWarehouse", 1), ("TallinnWarehouse", 2)])]
    assert ("Close order", at(1, "16:20")) in _activities(rows, "Sales", "1")


def _declined(report):
    """Sales case -> its first reply, of the cases whose quote was declined."""
    return {case: replies[0] for case, replies in ((("Sales", number), _replies(report, ("Sales", number)))
                                                   for number in range(20)) if replies[0][1] == "QuoteDeclined"}


def test_the_impatient_order_is_declined_with_an_earliest(run):
    # Sales-8, patient for 1 day, asks two iPhones and an iPad at 01:36 on day 2: they could be ready at 08:00 the
    # next day, past its limit; nothing is reserved, and the customer is told
    report, rows = run
    [(asked, products)] = _asked(report, ("Sales", 8)).values()

    assert products == ["iPhone", "iPhone", "iPad"]
    assert _declined(report)[("Sales", 8)] == (asked, "QuoteDeclined", at(3, "08:00"), None)
    assert asked == at(2, "01:36:19.644694") and at(3, "08:00") > asked + timedelta(days=1)
    assert ("Tell the customer", asked + timedelta(minutes=5)) in _activities(rows, "Sales", "8")
    assert _taken(report, _asked(report, ("Sales", 8))) == [] and _shipments(report, ("Sales", 8)) == []


def test_quotes_no_item_is_left_for_are_declined_without_an_earliest(run):
    # every item of some product of theirs that the warehouses will make is promised already
    report, rows = run
    declined = _declined(report)

    assert list(declined) == [("Sales", 8), ("Sales", 15), ("Sales", 16), ("Sales", 17), ("Sales", 18), ("Sales", 19)]
    for case in (("Sales", 15), ("Sales", 16), ("Sales", 17), ("Sales", 18), ("Sales", 19)):
        [(asked, _)] = _asked(report, case).values()
        assert declined[case] == (asked, "QuoteDeclined", None, None)
        assert ("Tell the customer", asked + timedelta(minutes=5)) in _activities(rows, "Sales", str(case[1]))
        assert _shipments(report, case) == []


def test_an_accepted_change_keeps_the_iphone_in_place_and_ships_it_with_the_added_macbook(run):
    # Sales-6 asks an iPhone at 15:17 and adds a MacBook 5 minutes later: accepted, still for 04:00 on day 3
    report, rows = run
    [(quote, (asked, _)), (modify, (changed, products))] = _asked(report, ("Sales", 6)).items()

    assert asked == at(1, "15:17:02.524453") and changed == asked + timedelta(minutes=5)
    assert products == ["iPhone", "MacBook"]
    assert _replies(report, ("Sales", 6)) == [(asked, "QuoteAccepted", at(3, "04:00"), 1),
                                              (changed, "QuoteAccepted", at(3, "04:00"), 1)]
    # the MacBook, on Tartu's shelf from 04:00 on day 2, takes the added line and waits for the iPhone, done at
    # 02:00 on day 3, which takes the first quote's line
    assert ("Make item", at(2, "04:00")) in _activities(rows, "TartuWarehouse", "9")
    assert ("Make item", at(3, "02:00")) in _activities(rows, "TartuWarehouse", "20")
    assert _taken(report, [quote]) == [("TartuWarehouse", 20, at(3, "02:00"))]
    assert _taken(report, [modify]) == [("TartuWarehouse", 9, at(3, "02:00"))]
    assert _shipments(report, ("Sales", 6)) == [(at(3, "02:15"), "TartuWarehouse",
                                                 [("TartuWarehouse", 9), ("TartuWarehouse", 20)])]


def test_a_change_writes_its_own_event_and_the_item_that_takes_its_added_line_is_reserved_for_the_order(run, ocel):
    # Sales-6's change links its order; the MacBook that takes the added line (TartuWarehouse-9's) is reserved for
    # the order on the shelf. Sales-9's change, declined, links its order too
    report, _ = run
    made = {case: item for item, case in item_cases(report).items()}

    def events(activity, linking):
        return [event for event in ocel["events"] if event["type"] == activity
                and linking in [link["objectId"] for link in event["relationships"]]]

    def links(event):
        return [(link["objectId"], link["qualifier"]) for link in event["relationships"]]

    for case in (("Sales", 6), ("Sales", 9)):
        [change] = events("Change asked", _order(report, case))
        assert links(change) == [(_order(report, case), "order")]
    assert change["time"] == "2024-01-02T04:06:56.917503Z"  # Sales-9's
    [shelf] = events("On the shelf", made[("TartuWarehouse", 9)])
    assert (shelf["time"], sorted(links(shelf))) == ("2024-01-03T02:00:00.000000Z", sorted([
        (made[("TartuWarehouse", 9)], "item"), ("Shop-product-MacBook", "product"),
        (_order(report, ("Sales", 6)), "reserved for")]))


def test_an_order_contains_the_items_delivered_for_its_quote_and_its_change(run, ocel):
    # Sales-6's iPhone took its quote's line and the MacBook its change's (o2o "contains" on the warehouses' order)
    report, _ = run
    made_by = item_cases(report)
    [order] = [obj for obj in ocel["objects"] if obj["id"] == _order(report, ("Sales", 6))]

    assert sorted((made_by[link["objectId"]], link["qualifier"]) for link in order["relationships"]) == [
        (("TartuWarehouse", 9), "contains"), (("TartuWarehouse", 20), "contains")]


def test_a_change_after_the_portion_moved_on_is_declined_and_the_ipad_still_ships(run):
    # Sales-9's iPad is on Tartu's shelf when it asks: the item takes the line at once and moves on, so the quote
    # is locked when the order adds a MacBook 5 minutes later
    report, _ = run
    [(quote, (asked, _)), (modify, (changed, products))] = _asked(report, ("Sales", 9)).items()

    assert products == ["iPad", "MacBook"] and changed == asked + timedelta(minutes=5)
    assert _taken(report, [quote]) == [("TartuWarehouse", 5, asked)]
    assert _replies(report, ("Sales", 9)) == [(asked, "QuoteAccepted", asked, 1),
                                              (changed, "QuoteDeclined", None, None)]
    assert _taken(report, [modify]) == []
    assert _shipments(report, ("Sales", 9)) == [(asked + timedelta(minutes=15), "TartuWarehouse",
                                                 [("TartuWarehouse", 5)])]


def test_an_order_that_gives_up_cancels_too_late_and_its_other_portion_is_undelivered(run_2):
    # seed 2: Sales-17 is accepted for two iPhones and an iPad, split: Tartu's iPhones move on at 06:00 on day 3, and
    # Tallinn promises the iPad for 19:00. Tallinn's iPad done at 16:00 is scrapped, so the one done at 19:00 takes
    # the older line, Sales-16's, 3 hours late, and Tallinn makes no other. After 7 days Sales-17 gives up
    report, rows = run_2
    [(asked, products)] = _asked(report, ("Sales", 17)).values()

    assert report.quotes["ItemQuote"]["cancel_too_late"] == 1
    assert asked == at(3, "00:35:13.657510") and products == ["iPhone", "iPad", "iPhone"]
    assert _replies(report, ("Sales", 17)) == [(asked, "QuoteAccepted", at(3, "19:00"), 2)]
    assert _shipments(report, ("Sales", 17)) == [(at(3, "06:15"), "TartuWarehouse",
                                                  [("TartuWarehouse", 21), ("TartuWarehouse", 22)])]
    assert ("Scrap item", at(3, "16:10")) in _activities(rows, "TallinnWarehouse", "18")
    assert _replies(report, ("Sales", 16))[0][2] == at(3, "16:00")
    assert _shipments(report, ("Sales", 16)) == [(at(3, "19:15"), "TallinnWarehouse", [("TallinnWarehouse", 19)])]
    [cancel] = [message for message in report.published
                if message.type == "QuoteCanceled" and message.attributes["order"] == _order(report, ("Sales", 17))]
    assert cancel.time == asked + timedelta(days=7, microseconds=1)  # a race timer's branch goes on 1 µs late
    # the give-up is the run's last event, so Tallinn's portion is overdue from 19:00 on day 3 until then
    assert report.executed[-1] == (cancel.time, "Sales")
    late = timedelta(hours=3)
    assert report.broken_promises == {"ItemQuote": {"count": 1, "average_late": late, "most_late": late,
                                                    "undelivered": 1, "most_overdue": cancel.time - at(3, "19:00")}}
