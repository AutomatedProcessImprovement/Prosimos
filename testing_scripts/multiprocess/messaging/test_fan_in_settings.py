"""
Fan-in settings (docs/messaging.md, "Fan-in"): a publish entry's fan_in makes one message of the parts of
several cases with the same values of 'same'. Loading and load errors only.
"""
from datetime import timedelta

import pytest

from prosimos.exceptions import InvalidSimScenarioException
from prosimos.messaging.model import PublishPoint
from prosimos.messaging.parser.reading import parse_messages
from testing_scripts.multiprocess.messaging.test_messaging_parser import (bpmn,  # noqa: F401 (bpmn is a fixture)
                                                                          consume, publish)

DECLARED = {"item", "order_id", "items", "weight"}
ORDER_PICKED = {"fan_in": {"case_attribute": "items"}, "same": ["order_id"],
                "attributes": ["order_id", {"item_ids": "item"}, {"total_weight": {"sum": "weight"}}]}


def _parsed(bpmn, **entry):
    return parse_messages(publish(**entry), bpmn, DECLARED).publish[0]


def _rejected(bpmn, message, section=None, **entry):
    with pytest.raises(InvalidSimScenarioException, match=message):
        parse_messages(section or publish(**entry), bpmn, DECLARED)


def test_the_items_of_an_order_make_one_order_picked(bpmn):
    assert _parsed(bpmn, **ORDER_PICKED) == PublishPoint(
        "Throw_OrderPlaced", "OrderPlaced", ("order_id",), fan_in_attribute="items", same=("order_id",),
        gathered=(("item_ids", "item"),), computed=(("total_weight", "sum", "weight", None),))


def test_a_fixed_size_and_a_function_with_initial(bpmn):
    point = _parsed(bpmn, **{**ORDER_PICKED, "fan_in": 3,
                             "attributes": [{"lines": {"count": "weight"}, "heaviest": {"max": "weight"}},
                                            {"total_weight": {"sum": "weight", "initial": 0.5}}]})

    assert (point.fan_in, point.fan_in_attribute, point.fans_in, point.attributes) == (3, None, True, ())
    assert point.computed == (("lines", "count", "weight", None), ("heaviest", "max", "weight", None),
                              ("total_weight", "sum", "weight", 0.5))


def test_an_entry_without_fan_in_doesnt_fan_in(bpmn):
    assert not _parsed(bpmn, attributes=["order_id"]).fans_in


@pytest.mark.parametrize("fan_in, message", [
    (0, r"'fan_in' must be a whole number of at least 1 or \{\"case_attribute\": <case attribute>\}, or "
        r"\{\"min\": <whole number>, \"max\": <whole number or case_attribute>\}, got 0"),
    (1.5, r"'fan_in' must be a whole number of at least 1 .*, got 1.5"),
    ("3", r"'fan_in' must be a whole number of at least 1 .*, got '3'"),
    ({}, r"'fan_in' must be a whole number of at least 1 .*, got \{\}"),
    ({"case_attribute": "lines"}, r"'fan_in' case_attribute 'lines' is not a declared case, global or event "
                                    r"attribute"),
    ({"case_atribute": "items"}, r"messages.publish\[0\].fan_in: unknown key 'case_atribute'; allowed: "
                                 r"case_attribute, max, min$"),
])
def test_an_invalid_fan_in_is_rejected(bpmn, fan_in, message):
    _rejected(bpmn, message, **{**ORDER_PICKED, "fan_in": fan_in})


def test_without_same_any_parts_make_a_group(bpmn):
    point = _parsed(bpmn, fan_in=5, attributes=[{"parcel_ids": "item"}, {"total_weight": {"sum": "weight"}}])

    assert (point.fan_in, point.same, point.attributes) == (5, (), ())
    assert point.gathered == (("parcel_ids", "item"),)
    assert point.computed == (("total_weight", "sum", "weight", None),)


def test_without_same_a_plain_name_is_rejected(bpmn):
    # without same, the members share no attribute that could be sent once
    _rejected(bpmn, r"messages.publish\[0\]: 'order_id' is sent by its plain name, but without 'same' the members of "
                    r"a group may differ in every attribute: send it as a list, \{<name>: \"order_id\"\}, or a "
                    r"function over the members", fan_in=5, attributes=["order_id"])


@pytest.mark.parametrize("same, message", [
    (["customer"], r"'same' names 'customer', not declared as a case, global or event attribute"),
    ([], r"'same' must be a non-empty list of case attribute names, got \[\]"),
    (["order_id", "order_id"], r"'same' lists order_id more than once"),
])
def test_an_invalid_same_is_rejected(bpmn, same, message):
    _rejected(bpmn, message, **{**ORDER_PICKED, "same": same})


def test_a_plain_name_not_in_same_is_rejected(bpmn):
    # each member has its own weight, so the message must say how to send them all
    _rejected(bpmn, r"messages.publish\[0\]: 'weight' isn't in 'same', so the members of a group may differ in it: "
                    r"send it as a list, \{<name>: \"weight\"\}, or a function over the members, "
                    r"\{<name>: \{\"sum\": \"weight\"\}\}", **{**ORDER_PICKED, "attributes": ["order_id", "weight"]})


@pytest.mark.parametrize("attributes", [["order_id", "index"], [{"numbers": "index"}]])
def test_index_is_rejected(bpmn, attributes):
    _rejected(bpmn, r"'index' numbers the messages of a fan_out, but a fan-in entry sends one message per group",
              **{**ORDER_PICKED, "attributes": attributes})


def test_object_id_by_its_name_is_rejected(bpmn):
    _rejected(bpmn, r"a fan-in message can't carry object_id: it has several publishers. Send their ids as a list, "
                    r"e.g. \{\"item_ids\": \"object_id\"\}", **{**ORDER_PICKED, "attributes": ["object_id"]})


def test_fan_in_together_with_fan_out_is_rejected(bpmn):
    _rejected(bpmn, r"messages.publish\[0\]: fan_in and fan_out can't be combined on one entry",
              **{**ORDER_PICKED, "fan_out": 2})


@pytest.mark.parametrize("attributes, message", [
    ([{"item_ids": "item_id"}], r"'item_id' not declared as a case, global or event attribute"),
    ([{"total_weight": {"avg": "weight"}}], r"messages.publish\[0\].attributes.total_weight: unknown key 'avg'; "
                                            r"allowed: count, initial, max, min, sum$"),
    ([{"total_weight": {"sum": "weight", "max": "weight"}}], r"attribute 'total_weight' must be one function and a "
                                                             r"case attribute"),
    ([{"total_weight": {"sum": "weight", "initial": "5"}}], r"attribute 'total_weight' initial must be a number, "
                                                            r"got '5'"),
    ([{"total_weight": 3}], r"attribute 'total_weight' must be a case attribute, whose values go into a list, "
                            r"or \{<function>: <case attribute>\}, got 3"),
    (["order_id", {"order_id": "item"}], r"'attributes' sends 'order_id' more than once"),
    ([3], r"'attributes' of a fan-in entry must list attribute names"),
])
def test_invalid_attributes_are_rejected(bpmn, attributes, message):
    _rejected(bpmn, message, **{**ORDER_PICKED, "attributes": attributes})


def test_same_without_fan_in_is_rejected(bpmn):
    _rejected(bpmn, r"messages.publish\[0\]: 'same' on a publish entry needs a fan_in", same=["order_id"])


def test_a_list_or_a_function_without_fan_in_is_rejected(bpmn):
    _rejected(bpmn, r"messages.publish\[0\]: a list or a function in 'attributes' needs a fan_in",
              attributes=[{"item_ids": "item"}])


def test_fan_in_on_a_consume_entry_is_rejected(bpmn):
    _rejected(bpmn, r"messages.consume\[0\]: fan_in is only for publish entries, where several cases make one "
                    r"message; to take several messages at a catch event, use collect", section=consume(fan_in=3))


@pytest.mark.parametrize("deadline, after", [({"days": 2}, timedelta(days=2)), ({"hours": 1.5}, timedelta(hours=1.5)),
                                             ({"weeks": 1}, timedelta(weeks=1))])
def test_a_deadline_is_a_period(bpmn, deadline, after):
    assert _parsed(bpmn, **{**ORDER_PICKED, "deadline": deadline}).deadline == after


@pytest.mark.parametrize("deadline, message", [
    ({"days": 0}, r"'deadline' must be \{\"weeks\" \| \"days\" \| \"hours\": n\}, n a number above 0, got "
                  r"\{'days': 0\}"),
    ({"days": "2"}, r"'deadline' must be .*, got \{'days': '2'\}"),
    ({"days": 1, "hours": 2}, r"'deadline' must be .*, got \{'days': 1, 'hours': 2\}"),
    (2, r"'deadline' must be .*, got 2"),
    ({"minutes": 30}, r"messages.publish\[0\].deadline: unknown key 'minutes'; allowed: days, hours, weeks$"),
])
def test_an_invalid_deadline_is_rejected(bpmn, deadline, message):
    _rejected(bpmn, message, **{**ORDER_PICKED, "deadline": deadline})


def test_a_deadline_without_fan_in_is_rejected(bpmn):
    _rejected(bpmn, r"messages.publish\[0\]: 'deadline' on a publish entry needs a fan_in", deadline={"days": 2})


def test_min_and_max_with_a_deadline(bpmn):
    point = _parsed(bpmn, **{**ORDER_PICKED, "fan_in": {"min": 2, "max": {"case_attribute": "items"}},
                             "deadline": {"days": 2}})

    assert (point.fan_in_min, point.fan_in, point.fan_in_attribute) == (2, None, "items")
    assert _parsed(bpmn, **{**ORDER_PICKED, "fan_in": {"min": 2, "max": 5}, "deadline": {"days": 2}}).fan_in == 5


def test_a_min_read_from_an_attribute(bpmn):
    point = _parsed(bpmn, **{**ORDER_PICKED, "fan_in": {"min": {"case_attribute": "items"}, "max": 5},
                             "deadline": {"days": 2}})

    assert (point.fan_in_min, point.fan_in_min_attribute, point.fan_in) == (None, "items", 5)


def test_a_plain_size_has_no_min_of_its_own(bpmn):
    # the engine takes 1 with a deadline, the size without one
    assert _parsed(bpmn, **{**ORDER_PICKED, "deadline": {"days": 2}}).fan_in_min is None


def test_min_without_a_deadline_is_rejected(bpmn):
    _rejected(bpmn, r"'fan_in' min needs a deadline: without one, a group is sent only once it has max parts, so min "
                    r"would never count", **{**ORDER_PICKED, "fan_in": {"min": 2, "max": 5}})


@pytest.mark.parametrize("fan_in, message", [
    ({"min": 6, "max": 5}, r"'fan_in' min 6 is above max 5"),
    ({"min": 2}, r"'fan_in' needs both min and max, e\.g\. \{\"min\": 2, \"max\": 5\}, got \{'min': 2\}"),
    ({"max": 5}, r"'fan_in' needs both min and max"),
    ({"min": 0, "max": 5}, r"'fan_in' min must be a whole number of at least 1 or \{\"case_attribute\": <case "
                           r"attribute>\}, got 0"),
    ({"min": {"case_attribute": "lines"}, "max": 5}, r"'fan_in' min case_attribute 'lines' is not a declared"),
    ({"min": {"atribute": "items"}, "max": 5}, r"messages.publish\[0\].fan_in.min: unknown key 'atribute'; allowed: "
                                              r"case_attribute$"),
    ({"min": 2, "max": 0}, r"'fan_in' max must be a whole number of at least 1 or \{\"case_attribute\": <case "
                           r"attribute>\}, got 0"),
    ({"min": 2, "max": {"case_attribute": "lines"}}, r"'fan_in' max case_attribute 'lines' is not a declared"),
    ({"min": 2, "max": {"atribute": "items"}}, r"messages.publish\[0\].fan_in.max: unknown key 'atribute'; allowed: "
                                              r"case_attribute$"),
    ({"min": 2, "max": 5, "case_attribute": "items"}, r"messages.publish\[0\].fan_in: unknown key "
                                                        r"'case_attribute'; allowed: max, min$"),
])
def test_an_invalid_min_or_max_is_rejected(bpmn, fan_in, message):
    _rejected(bpmn, message, **{**ORDER_PICKED, "fan_in": fan_in, "deadline": {"days": 2}})
