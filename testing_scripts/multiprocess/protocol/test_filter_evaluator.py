"""
The orchestrator checks filters with its own copy of the comparisons of Prosimos's branch rules
(orchestrator/filters.py), so that it imports nothing outside its package. It agrees with Prosimos's
(BranchConditionRule, which a Prosimos engine's conditions use) for every comparison: on the message's attributes
plus its source, as the engine reads them (messaging/engine/receiving.py), a missing attribute failing the term.
Where branch rules raise, e.g. comparing a text with a number, the filter lets the message through, and the engine
decides.
"""
import itertools

import pytest

from prosimos.branch_condition_rules import BranchConditionRule
from prosimos.multiprocess.messaging.model import COMPARISONS as PROSIMOS_COMPARISONS
from prosimos.multiprocess.orchestrator.filters import COMPARISONS, checked_filters, line_passes, passes
from prosimos.multiprocess.orchestrator.protocol import Filter, FixedTerm, Line, Message

MISSING = object()
# 1e19 is above the bound branch rules give "inf" (sys.maxsize)
VALUES = [5, 5.0, 7, -1, 1e19, "5", "7", "abc", "Tartu", "", True, None, [1, 2], MISSING]
FIXED = {"in": [[0, 10], [5, "inf"], ["1", "6"], [7, 7]]}
FIXED_OTHERWISE = [5, "5", 6.5, "Tartu", "abc", None]


def _prosimos(attributes, source, term):
    """What a Prosimos engine's condition says of the term: True, False, or 'raises'."""
    values = dict(attributes, source=source)  # as the engine reads a message
    try:
        return BranchConditionRule(term.attribute, term.comparison, term.value).is_rule_true(values)
    except (TypeError, ValueError, OverflowError):
        return "raises"


def _orchestrator(attributes, source, term):
    return passes(Filter(((term,),)), Message("OrderPlaced", attributes, source=source))


def _cases():
    for comparison in COMPARISONS:
        for value, fixed in itertools.product(VALUES, FIXED.get(comparison, FIXED_OTHERWISE)):
            attributes = {} if value is MISSING else {"weight": value}
            yield attributes, FixedTerm("weight", comparison, fixed)


def test_the_comparisons_are_those_of_prosimos():
    assert COMPARISONS == PROSIMOS_COMPARISONS


@pytest.mark.parametrize("comparison", COMPARISONS)
def test_the_filter_agrees_with_prosimos_for_each_comparison(comparison):
    decided = raised = 0
    for attributes, term in _cases():
        if term.comparison != comparison:
            continue
        prosimos = _prosimos(attributes, "Sales", term)
        if prosimos == "raises":
            raised += 1
            assert _orchestrator(attributes, "Sales", term) is True, (attributes, term)
        else:
            decided += 1
            assert _orchestrator(attributes, "Sales", term) == prosimos, (attributes, term)
    # values it decides occur for each comparison, and values of the wrong type for each but =, which compares any two
    assert decided > 0 and (raised > 0) == (comparison != "=")


def test_a_missing_attribute_fails_the_term_for_each_comparison():
    for comparison in COMPARISONS:
        term = FixedTerm("weight", comparison, FIXED.get(comparison, FIXED_OTHERWISE)[0])
        assert _prosimos({"city": "Tartu"}, "Sales", term) is False
        assert _orchestrator({"city": "Tartu"}, "Sales", term) is False


@pytest.mark.parametrize("attributes", [{}, {"source": "TallinnWarehouse"}])
def test_source_is_the_publisher_even_when_the_message_has_an_attribute_of_that_name(attributes):
    for comparison, fixed in [("=", "TartuWarehouse"), ("=", "TallinnWarehouse"), ("!=", "TartuWarehouse"),
                              (">", "Sales")]:
        term = FixedTerm("source", comparison, fixed)
        assert _orchestrator(attributes, "TartuWarehouse", term) == _prosimos(attributes, "TartuWarehouse", term)
    assert _orchestrator(attributes, "TartuWarehouse", FixedTerm("source", "=", "TartuWarehouse"))


@pytest.mark.parametrize("attributes", [{"product": "iPad"}, {"product": "iPad", "source": "Billing"}])
def test_a_quote_line_is_read_as_engines_estimate_it_its_attributes_with_source_the_requester(attributes):
    # a Prosimos engine matches a line against dict(attributes, source=requester) (messaging/engine/estimate.py)
    for term in [FixedTerm("product", "=", "iPad"), FixedTerm("product", "!=", "iPad"),
                 FixedTerm("source", "=", "Sales"), FixedTerm("source", "=", "Billing"), FixedTerm("weight", ">", 1)]:
        assert line_passes(Filter(((term,),)), Line(attributes), "Sales") == _prosimos(attributes, "Sales", term)
    assert line_passes(Filter(((FixedTerm("source", "=", "Sales"),),)), Line(attributes), "Sales")


def test_a_message_passes_when_it_meets_every_term_of_one_alternative():
    tartu, heavy = FixedTerm("city", "=", "Tartu"), FixedTerm("weight", ">", 10)
    narva = FixedTerm("city", "=", "Narva")
    message_filter = Filter(((tartu, heavy), (narva,)))

    assert passes(message_filter, Message("OrderPlaced", {"city": "Tartu", "weight": 12}))
    assert not passes(message_filter, Message("OrderPlaced", {"city": "Tartu", "weight": 8}))
    assert passes(message_filter, Message("OrderPlaced", {"city": "Narva"}))
    assert not passes(message_filter, Message("OrderPlaced", {"city": "Tapa", "weight": 12}))
    assert passes(Filter(), Message("OrderPlaced"))


@pytest.mark.parametrize("subscriptions, error, message", [
    (["OrderPlaced"], TypeError, r"^Tartu.subscriptions\(\) must return a dict, message type -> Filter, got "
                                 r"\['OrderPlaced'\]$"),
    ({"OrderPlaced": None}, TypeError, r"^Tartu.subscriptions\(\) must give each message type a Filter, got None for "
                                       r"OrderPlaced$"),
    ({"OrderPlaced": Filter(((FixedTerm("city", "~", "Tartu"),),))}, ValueError,
     r"^Tartu's filter for OrderPlaced has unknown comparisons \['~'\]; known: =, !=, <, <=, >, >=, in$"),
])
def test_an_engines_filters_are_checked(subscriptions, error, message):
    with pytest.raises(error, match=message):
        checked_filters("Tartu", subscriptions)
