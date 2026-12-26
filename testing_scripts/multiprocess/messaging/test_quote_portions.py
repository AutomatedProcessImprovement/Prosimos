"""
Portions (docs/messaging.md): when a supplier's portion of a quote moves on, each of its items claims its line with
portion_size, how many items the portion holds there, which a fan-in can wait for to send one message per portion;
the requester learns how many portions to expect from the accepted reply's portions.
"""
from datetime import datetime, timedelta

import pandas as pd
import pytz

from prosimos.multiprocess.orchestrator.protocol import Line, Message, Quote, QuoteKind, Verdict
from prosimos.multiprocess.organization.settings import Organization, ProcessSpec
from prosimos.multiprocess.runner.config import SimulationConfig
from prosimos.multiprocess.runner.run import run_multiprocess_simulation
from testing_scripts.multiprocess.scripted_engine import ScriptedEngine, scripted_id

START = pytz.utc.localize(datetime(2024, 1, 1, 9))
MINUTE = timedelta(minutes=1)
ASSETS = "testing_scripts/assets/quotes"
# sales_portions: an order is placed (10 minutes) and quotes 3 items, copies portions from the accepted reply, and
# collects that many Shipments. portion_warehouse: an item waits on the shelf for a line, copying order_id and
# portion_size, and is shipped (10 minutes); a fan-in of portion_size items with the same order_id sends one
# Shipment. Tartu (tartu.json) has an item at 09:00 and one at 09:40, Tallinn (tallinn.json) one at 09:00
GROUPS = {"Sales": ["Sales"], "Warehouses": ["Tartu", "Tallinn"]}


def _warehouse(name, items):
    return ProcessSpec(name, f"{ASSETS}/portion_warehouse.bpmn", f"{ASSETS}/{name.lower()}.json", items)


def _items(report, process):
    return [join.object_id for join in report.object_links[process][0] if join.object_type == "item"]


def _portion_sizes(log, process):
    """The portion_size of each item in case order, at its last row of the CSV log."""
    rows = log[log["process"] == process]
    return [int(size) for size in rows.groupby("case_id")["portion_size"].last()]


def test_one_shipment_per_portion_and_the_order_collects_as_many_as_its_portions(tmp_path):
    # lines at 09:00 Tartu, 09:00 Tallinn, and 09:40 Tartu: Tallinn's portion moves on at once, Tartu's at 09:40
    sales = ProcessSpec("Sales", f"{ASSETS}/sales_portions.bpmn", f"{ASSETS}/sales_portions.json", 1)
    report = run_multiprocess_simulation(SimulationConfig(
        [Organization("Shop", [sales, _warehouse("Tartu", 2), _warehouse("Tallinn", 1)])], START, 1, GROUPS),
        tmp_path / "log.csv")
    log = pd.read_csv(tmp_path / "log.csv")

    [accepted] = [message for message in report.published if message.type == "QuoteAccepted"]
    assert accepted.attributes["portions"] == 2
    assert _portion_sizes(log, "Tartu") == [2, 2]
    assert _portion_sizes(log, "Tallinn") == [1]
    shipments = [message for message in report.published if message.type == "Shipment"]
    assert [(message.source, message.time, message.attributes["item_ids"]) for message in shipments] == [
        ("Tallinn", START + 20 * MINUTE, _items(report, "Tallinn")), ("Tartu", START + 50 * MINUTE, _items(report, "Tartu"))]
    # the order collects both and goes on to cancel its quote, delivered in full
    assert [message_id for message_id, process, _ in report.claims if process == "Sales"] == [
        accepted.id, *(message.id for message in shipments)]
    assert [message.time for message in report.published if message.type == "QuoteCanceled"] == [
        START + 50 * MINUTE]


def test_a_modify_that_adds_a_line_at_the_same_supplier_gives_the_new_size(tmp_path):
    # Tartu alone, with items at 09:00, 09:40, and 10:20: the quote at 09:10 takes the first two; at 09:20 a modify
    # asks a third line, which item-2 takes at 10:20, and the three move on with portion_size 3
    order = scripted_id("order", 7)

    def asked(kind, lines):
        return Message("ItemQuote" if kind is QuoteKind.QUOTE else "QuoteModified", {"order": order},
                       quote=Quote(kind, "ItemQuote", order, [Line({"order": order}) for _ in range(lines)],
                                   timedelta(days=3), "QuoteAccepted", "QuoteDeclined"))

    sales = ScriptedEngine("Sales")
    for reply in ("QuoteAccepted", "QuoteDeclined", "Shipment"):
        sales.consume(reply, lambda message, now: Verdict.CLAIMED)
    sales.at(START + 10 * MINUTE, lambda now: [asked(QuoteKind.QUOTE, 2)])
    sales.at(START + 20 * MINUTE, lambda now: [asked(QuoteKind.MODIFY, 3)])
    report = run_multiprocess_simulation(SimulationConfig(
        [Organization("Shop", [_warehouse("Tartu", 3)])], START, 1, {"Sales": ["Sales"], "Warehouses": ["Tartu"]},
        extra_processes=("Sales",)), tmp_path / "log.csv", extra_engines={"Sales": sales})

    assert [message.type for message in report.published if message.source == "orchestrator"] == [
        "QuoteAccepted", "QuoteAccepted"]
    assert _portion_sizes(pd.read_csv(tmp_path / "log.csv"), "Tartu") == [3, 3, 3]
    assert [(message.time, message.attributes["item_ids"]) for message in report.published
            if message.type == "Shipment"] == [(START + 90 * MINUTE, _items(report, "Tartu"))]
