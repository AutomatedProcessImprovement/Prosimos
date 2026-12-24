"""
Quotes in the message records (docs/orchestrator.md, "Output"): a reply has the orchestrator as publisher and the
case that caught it as claimer; an item that took a line claims the quote (or modify) message that reserved it, like
a regular message; and the automatic cancel of an ended case attaches where the case ended, not at the cancel's own
event, which the case never passed.
"""
from datetime import datetime, timedelta

import pytest
import pytz

from prosimos.orchestration.config import Organization, ProcessSpec, SimulationConfig
from prosimos.orchestration.protocol import ORCHESTRATOR, CaseElement
from prosimos.orchestration.simulation import run_multiprocess_simulation
from testing_scripts.multiprocess.messaging.object_helpers import quote_settings

START = pytz.utc.localize(datetime(2024, 1, 1, 9))
ASSETS = "testing_scripts/assets/quotes"
# sales_quote: an order every hour from 09:00 is placed (10 minutes) and quotes one item, catches the reply, and then
# races a Shipped message against giving up after 2 hours; shipped, it is received (10 minutes) and cancels the quote.
# shelf_and_ship: an item every 4 hours waits on the shelf for a line, and is shipped (10 minutes). Sales-0 takes
# Warehouse-0 at 09:10; Sales-1 gives up at 12:10, before Warehouse-1 arrives
SALES_MODEL = f"{ASSETS}/sales_quote.bpmn"


def _run(tmp_path, sales_model=SALES_MODEL):
    """The report of a run of two orders and two items."""
    sales = ProcessSpec("Sales", str(sales_model), f"{ASSETS}/sales_quote.json", 2)
    warehouse = ProcessSpec("Warehouse", f"{ASSETS}/shelf_and_ship.bpmn", f"{ASSETS}/shelf_and_ship.json", 2)
    config = SimulationConfig([Organization("Shop", [sales, warehouse])], START, 1)
    return run_multiprocess_simulation(config, str(tmp_path / "log.csv"))


def _records(report, message_type):
    return [record for record in report.message_records if record.type == message_type]


def test_a_reply_is_published_by_the_orchestrator_and_claimed_by_the_case_that_caught_it(tmp_path):
    sales = ProcessSpec("Sales", SALES_MODEL, quote_settings(tmp_path, "sales_quote"), 2)
    warehouse = ProcessSpec("Warehouse", f"{ASSETS}/shelf_and_ship.bpmn", quote_settings(tmp_path, "shelf_and_ship"), 2)
    config = SimulationConfig([Organization("Shop", [sales, warehouse])], START, 1)
    report = run_multiprocess_simulation(config, tmp_path / "log.csv", ocel_out_path=tmp_path / "ocel.json")
    first, second = [join.case for join in report.object_links["Sales"][0] if join.object_type == "order"]

    assert [(record.publishers, [(claimer.object_id, claimer.element_id) for claimer in record.claimers])
            for record in _records(report, "QuoteAccepted")] == [
        ([CaseElement("", "", process=ORCHESTRATOR)], [(first, "Catch_Reply")]),
        ([CaseElement("", "", process=ORCHESTRATOR)], [(second, "Catch_Reply")])]


def test_an_item_that_took_a_line_claims_the_quote(tmp_path):
    report = _run(tmp_path)

    first_quote = _records(report, "ItemQuote")[0]
    assert [(claimer.process, claimer.object_id, claimer.element_id) for claimer in first_quote.claimers] == [
        ("Warehouse", "Warehouse-0", "Shelf")]


@pytest.mark.parametrize("terminate", [False, True])
def test_the_automatic_cancel_attaches_where_the_case_ended(tmp_path, terminate):
    # Sales-1 ends at End_Gave_Up, where its cancel's event is written; the cancel's own throw event comes after
    # Receive, which Sales-1 never did
    sales_model = SALES_MODEL
    if terminate:
        with open(SALES_MODEL) as file:
            model = file.read()
        sales_model = tmp_path / "sales.bpmn"
        sales_model.write_text(model.replace('<bpmn:incoming>F8</bpmn:incoming></bpmn:endEvent>',
                                             '<bpmn:incoming>F8</bpmn:incoming><bpmn:terminateEventDefinition/>'
                                             '</bpmn:endEvent>'))
    report = _run(tmp_path, sales_model)

    [_, automatic] = _records(report, "QuoteCanceled")
    [publisher] = automatic.publishers
    assert (publisher.object_id, publisher.element_id, publisher.qualifier) == ("Sales-1", "End_Gave_Up", "cancels")
    gave_up = START + timedelta(hours=3, minutes=10, microseconds=1)  # a race timer's branch goes on 1 µs late
    assert (publisher.activity, publisher.at, publisher.enabled) == ("End_Gave_Up", gave_up, gave_up)
    assert report.engine_warnings == []
