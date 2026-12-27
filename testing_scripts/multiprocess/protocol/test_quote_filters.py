"""
Filters for quotes (docs/orchestrator.md, "Quotes"): a member is asked for an estimate, and can be reserved at, only
if its filter for the quote type passes for at least one line of the quote, each line read as engines estimate it,
its attributes with source the requester. Its estimate still decides line by line. A modify checks only the lines
it adds; the members holding lines are asked whether they moved on and released as before, whatever their filter.
If no member passes, the quote is declined as when no member can serve it.
"""
from datetime import datetime, timedelta

import pytz

from prosimos.multiprocess.orchestrator.protocol import Filter, FixedTerm, Line, Message, Quote, QuoteKind, Verdict
from prosimos.multiprocess.orchestrator.run_loop import orchestrate
from testing_scripts.multiprocess.scripted_engine import ScriptedEngine, scripted_id

START = pytz.utc.localize(datetime(2024, 1, 1, 9))
HOUR = timedelta(hours=1)
ORDER = scripted_id("order", 7)
# what each warehouse has, and when it would be ready
SHELVES = {"Tartu": {"iPhone": [START + HOUR], "iPad": [START + 4 * HOUR]},
           "Tallinn": {"iPad": [START + 2 * HOUR], "MacBook": [START + 3 * HOUR]},
           "Narva": {"Kindle": [START + HOUR]}}


def _products(*products):
    return Filter(tuple((FixedTerm("product", "=", product),) for product in products))


def _message(kind, products):
    message_type = "ItemQuote" if kind is QuoteKind.QUOTE else "QuoteModified"
    return Message(message_type, {"order": ORDER}, quote=Quote(
        kind, "ItemQuote", ORDER, [Line({"product": product}) for product in products], timedelta(days=3),
        "QuoteAccepted", "QuoteDeclined"))


def _run(script, filters, shelves=SHELVES):
    """Sales publishes the quote or modify of each (time, kind, products) in script and takes the replies; each
    warehouse subscribes to ItemQuote with its filter in filters (Filter() without one) and answers each line from
    its shelf. The engines and the replies, (time, type, attributes but request)."""
    sales = ScriptedEngine("Sales")
    for reply in ("QuoteAccepted", "QuoteDeclined"):
        sales.consume(reply, lambda message, now: Verdict.CLAIMED)
    for time, kind, products in script:
        sales.at(time, lambda now, kind=kind, products=products: [_message(kind, products)])
    engines = {"Sales": sales}
    for name, shelf in shelves.items():
        engine = engines[name] = ScriptedEngine(name)
        engine.slots("ItemQuote", lambda line, now, shelf=shelf: shelf.get(line.attributes["product"], []))
        if name in filters:
            engine.filters["ItemQuote"] = filters[name]
    report = orchestrate(engines, {"Sales": ["Sales"], "Warehouses": list(shelves)}, 1)
    replies = [(message.time, message.type, {key: value for key, value in message.attributes.items()
                                             if key != "request"})
               for message in report.published if message.source == "orchestrator"]
    return engines, replies


def _reserved(engine):
    return [(message.id, [line_id for line_id in line_ids]) for message, line_ids, _ in engine.reserved]


FILTERS = {"Tartu": _products("iPhone", "iPad"), "Tallinn": _products("iPad", "MacBook"), "Narva": _products("Kindle")}


def test_a_member_whose_filter_fails_for_every_line_is_neither_asked_nor_reserved_at():
    engines, replies = _run([(START, QuoteKind.QUOTE, ("iPhone", "MacBook"))], FILTERS)

    assert [message.id for message, _ in engines["Tartu"].estimated] == ["m1"]
    assert [message.id for message, _ in engines["Tallinn"].estimated] == ["m1"]
    assert engines["Narva"].estimated == [] and engines["Narva"].reserved == []
    assert _reserved(engines["Tartu"]) == [("m1", ["l1"])] and _reserved(engines["Tallinn"]) == [("m1", ["l2"])]
    assert replies == [(START, "QuoteAccepted", {"ready_by": START + 3 * HOUR, "portions": 2})]


def test_a_member_asked_gets_the_whole_quote_and_its_estimate_decides_each_line():
    # Tartu's filter passes only for the iPhone, but it is asked about both lines, and its iPad is the later one
    engines, replies = _run([(START, QuoteKind.QUOTE, ("iPhone", "iPad"))], FILTERS)

    (asked, _), = engines["Tartu"].estimated
    assert [line.attributes["product"] for line in asked.quote.lines] == ["iPhone", "iPad"]
    assert _reserved(engines["Tartu"]) == [("m1", ["l1"])] and _reserved(engines["Tallinn"]) == [("m1", ["l2"])]
    assert engines["Narva"].estimated == []
    # without filters, the plan is the same: a member whose filter fails for every line has no slot for any
    assert _run([(START, QuoteKind.QUOTE, ("iPhone", "iPad"))], {})[1] == replies


def test_a_line_is_read_with_source_the_requester():
    from_sales = Filter(((FixedTerm("source", "=", "Sales"),),))
    from_billing = Filter(((FixedTerm("source", "=", "Billing"),),))

    engines, _ = _run([(START, QuoteKind.QUOTE, ("iPad",))], {"Tartu": from_sales, "Tallinn": from_billing,
                                                               "Narva": from_billing})

    assert [name for name in SHELVES if engines[name].estimated] == ["Tartu"]


def test_if_no_member_passes_the_quote_is_declined_as_when_no_member_can_serve_it():
    engines, replies = _run([(START, QuoteKind.QUOTE, ("Pixel",))], FILTERS)

    assert all(engines[name].estimated == [] for name in SHELVES)
    assert replies == [(START, "QuoteDeclined", {"earliest": None})]
    # asked without filters, no member has a slot for it, and the reply is the same
    unfiltered, unfiltered_replies = _run([(START, QuoteKind.QUOTE, ("Pixel",))], {})
    assert all(unfiltered[name].estimated for name in SHELVES) and unfiltered_replies == replies


def test_a_modify_asks_only_about_the_lines_it_adds_and_the_holders_are_still_checked_and_released():
    # Tartu holds the iPhone; the modify drops it and adds a MacBook, for which only Tallinn's filter passes
    engines, replies = _run([(START, QuoteKind.QUOTE, ("iPhone",)), (START + HOUR, QuoteKind.MODIFY, ("MacBook",))],
                            FILTERS)
    tartu, tallinn = engines["Tartu"], engines["Tallinn"]

    # the quote is asked of Tartu only, and the modify of Tallinn only
    assert [message.id for message, _ in tartu.estimated] == ["m1"]
    assert [message.id for message, _ in tallinn.estimated] == ["m3"]
    # Tartu, holding the iPhone, is asked whether it moved on and releases it, though its filter fails for the MacBook
    assert [(message.id, now) for message, now in tartu.moved_checks] == [("m1", START + HOUR)]
    assert [(message.id, line_ids) for message, line_ids, _ in tartu.released] == [("m1", ["l1"])]
    assert _reserved(tallinn) == [("m3", ["l2"])]
    assert replies[-1] == (START + HOUR, "QuoteAccepted", {"ready_by": START + 3 * HOUR, "portions": 1})


def test_a_modify_whose_added_lines_no_member_passes_is_declined_and_changes_nothing():
    engines, replies = _run([(START, QuoteKind.QUOTE, ("iPhone",)),
                             (START + HOUR, QuoteKind.MODIFY, ("iPhone", "Pixel"))], FILTERS)

    assert [message.id for message, _ in engines["Tartu"].estimated] == ["m1"]
    assert all(engines[name].estimated == [] for name in ("Tallinn", "Narva"))
    assert engines["Tartu"].released == []
    assert replies[-1] == (START + HOUR, "QuoteDeclined", {"earliest": None})
