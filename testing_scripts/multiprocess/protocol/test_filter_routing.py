"""
A member whose filter a message fails is never offered it (docs/orchestrator.md, "Message routing"). The group's
policy orders every member first, as without filters, so the random draws stay the same; a member whose filter fails
is then skipped, as if it had discarded the copy unasked, and no discard is recorded. If no member passes, the copy
is dropped at once, with the usual warning. Engines still check their full condition, and a quote is asked of every
subscribed member, whatever its filter.
"""
import random
from datetime import datetime, timedelta

import pytest
import pytz

from prosimos.multiprocess.messaging.model import ConditionTerm, ConsumePoint, MessagingModel
from prosimos.multiprocess.orchestrator.filters import passes
from prosimos.multiprocess.orchestrator.protocol import Filter, FixedTerm, Line, Message, Quote, QuoteKind, Verdict
from prosimos.multiprocess.orchestrator.run_loop import orchestrate
from testing_scripts.multiprocess.scripted_engine import ScriptedEngine, scripted_id

START = pytz.utc.localize(datetime(2024, 1, 1, 9))
CITIES = {"Tartu": ("Tartu", "Tapa"), "Tallinn": ("Tallinn", "Tapa"), "Narva": ("Narva",)}


def _city_filter(*cities):
    return Filter(tuple((FixedTerm("city", "=", city),) for city in cities))


def _run(orders, *, filtered=True, policy=None, seed=1):
    """Shop publishes one OrderPlaced per city in orders, a minute apart, to the Warehouses Tartu, Tallinn, and Narva,
    each of which claims the orders of its cities and discards the others; with filtered, each subscribes with a
    filter of its cities."""
    shop = ScriptedEngine("Shop")
    for minute, city in enumerate(orders):
        shop.publish_at(START + timedelta(minutes=minute), "OrderPlaced", order=scripted_id("order", minute),
                        city=city)
    engines = {"Shop": shop}
    for name, cities in CITIES.items():
        engine = engines[name] = ScriptedEngine(name)
        engine.consume("OrderPlaced", lambda message, now, cities=cities:
                       Verdict.CLAIMED if message.attributes["city"] in cities else Verdict.DISCARDED)
        if filtered:
            engine.filters["OrderPlaced"] = _city_filter(*cities)
    report = orchestrate(engines, {"Shop": ["Shop"], "Warehouses": list(CITIES)}, seed,
                         policy and {"Warehouses": policy})
    return report, engines


def _offered(engines):
    return sorted((message.id, name) for name in CITIES for message, _ in engines[name].offered)


def test_of_three_warehouses_only_narva_is_offered_a_narva_order():
    for seed in range(10):
        report, engines = _run(["Narva"], seed=seed)

        assert _offered(engines) == [("m1", "Narva")]
        assert report.claims == [("m1", "Narva", START)]
        assert report.discards == [] and report.warnings == []


@pytest.mark.parametrize("policy", [None, {"weighted": {"Tartu": 5, "Tallinn": 3, "Narva": 2}},
                                    {"preferred": ["Narva", "Tallinn", "Tartu"]}])
def test_the_policy_draws_stay_those_of_a_run_without_filters(policy):
    orders = random.Random(7).choices(["Tartu", "Tallinn", "Tapa", "Narva", "Pärnu"], k=40)

    filtered, filtered_engines = _run(orders, policy=policy)
    unfiltered, unfiltered_engines = _run(orders, filtered=False, policy=policy)

    # the same member claims every order, and of the offers made without filters, only those a filter fails are gone
    assert len(unfiltered.discards) > 10
    assert filtered.claims == unfiltered.claims
    assert filtered.discards == []
    assert _offered(filtered_engines) == [(message_id, name) for message_id, name in _offered(unfiltered_engines)
                                          if (message_id, name) not in {(m, p) for m, p, _ in unfiltered.discards}]
    assert filtered.warnings == unfiltered.warnings


def test_no_member_passes_the_message_is_dropped_at_once_with_the_usual_warning():
    report, engines = _run(["Pärnu"])

    assert _offered(engines) == []
    assert report.discards == [] and report.claims == [] and report.unclaimed == []
    assert report.warnings == ["OrderPlaced m1 from Shop was discarded by every recipient"]
    # the same warning a run without filters gives, once every warehouse has discarded it
    assert _run(["Pärnu"], filtered=False)[0].warnings == report.warnings


def test_with_a_mixed_condition_the_filter_holds_its_fixed_term_and_the_engine_checks_the_rest():
    # Narva takes an OrderPlaced for Narva about the order its case holds: the city goes into its filter, and the
    # order stays with the engine, which has no case for order 1 yet
    condition = ((ConditionTerm("city", "=", "Narva"), ConditionTerm("order", "=", case_attribute="order")),)
    narva_filter = MessagingModel(consume=(ConsumePoint("Catch", "OrderPlaced", condition),)).subscriptions()
    assert narva_filter == {"OrderPlaced": _city_filter("Narva")}

    shop, narva, tartu = ScriptedEngine("Shop"), ScriptedEngine("Narva"), ScriptedEngine("Tartu")
    shop.publish_at(START, "OrderPlaced", order=scripted_id("order", 1), city="Narva")
    shop.publish_at(START + timedelta(minutes=1), "OrderPlaced", order=scripted_id("order", 2), city="Tartu")
    narva.consume("OrderPlaced", lambda message, now: Verdict.PENDING)
    narva.filters = dict(narva_filter)
    tartu.consume("OrderPlaced", lambda message, now: Verdict.CLAIMED)
    tartu.filters["OrderPlaced"] = _city_filter("Tartu")

    report = orchestrate({"Shop": shop, "Narva": narva, "Tartu": tartu},
                         {"Shop": ["Shop"], "Warehouses": ["Narva", "Tartu"]}, 1)

    # the Narva order passes Narva's filter and is offered; Narva's own check leaves it pending; the Tartu order fails
    # Narva's filter and isn't offered to it
    assert [(message.id, now) for message, now in narva.offered] == [("m1", START)]
    assert [(message.id, now) for message, now in tartu.offered] == [("m2", START + timedelta(minutes=1))]
    assert [(group, message.id) for group, message in report.unclaimed] == [("Warehouses", "m1")]


def test_the_orchestrator_reads_only_the_attributes_its_filters_name_and_the_source():
    class Watched(dict):
        """Message attributes that record which ones were read."""

        def __init__(self, *args):
            super().__init__(*args)
            self.read = set()

        def __getitem__(self, key):
            self.read.add(key)
            return super().__getitem__(key)

    attributes = Watched({"city": "Narva", "price": 99, "customer": "c1"})
    message = Message("OrderPlaced", attributes, source="Shop")
    assert passes(Filter(((FixedTerm("city", "=", "Narva"), FixedTerm("source", "=", "Shop")),)), message)
    assert attributes.read == {"city"}


def test_a_quote_is_still_asked_of_a_member_whose_filter_it_fails():
    sales = ScriptedEngine("Sales")
    sales.consume("QuoteAccepted", lambda message, now: Verdict.CLAIMED)
    sales.consume("QuoteDeclined", lambda message, now: Verdict.CLAIMED)
    sales.at(START, lambda now: [Message("ItemQuote", {"order": scripted_id("order", 7), "city": "Pärnu"},
                                         quote=Quote(QuoteKind.QUOTE, "ItemQuote", scripted_id("order", 7),
                                                     [Line({"product": "iPad"})], timedelta(days=3),
                                                     "QuoteAccepted", "QuoteDeclined"))])
    tartu = ScriptedEngine("Tartu")
    tartu.slots("ItemQuote", lambda line, now: [now])
    tartu.filters["ItemQuote"] = _city_filter("Tartu")

    orchestrate({"Sales": sales, "Tartu": tartu}, {"Sales": ["Sales"], "Warehouses": ["Tartu"]}, 1)

    assert [(message.id, now) for message, now in tartu.estimated] == [("m1", START)]
