"""
The orchestrator's check of the filters engines subscribe with (docs/orchestrator.md, "Message routing"): whether a
message meets a member's filter. Its comparisons are those of Prosimos's branch rules, written again here so that the
orchestrator imports nothing outside its package; a test outside the package checks that the two agree. Of a
message, it reads only its source and the attributes the filter's terms name; of a quote's line, the attributes the
terms name.
"""
import sys
from typing import Any, Dict, Optional

from prosimos.multiprocess.orchestrator.protocol import Filter, FixedTerm, Line, Message

COMPARISONS = ("=", "!=", "<", "<=", ">", ">=", "in")
# compared as numbers when both sides read as numbers, else as they are
_NUMERIC = (">", ">=", "<", "<=", "!=")


def passes(message_filter: Filter, message: Message) -> bool:
    """Whether the message meets every term of at least one of the filter's alternatives."""
    return _passes(message_filter, message.attributes, message.source)


def line_passes(message_filter: Filter, line: Line, requester: Optional[str]) -> bool:
    """Whether a quote's line meets the filter, read as engines estimate it: its attributes, with source the
    requester."""
    return _passes(message_filter, line.attributes, requester)


def _passes(message_filter, attributes, source):
    return any(all(_holds(term, attributes, source) for term in alternative)
               for alternative in message_filter.alternatives)


def checked_filters(name: str, subscriptions) -> Dict[str, Filter]:
    """The filters an engine subscribed with, message type -> filter, checked: each a Filter, its comparisons known."""
    if not isinstance(subscriptions, dict):
        raise TypeError(f"{name}.subscriptions() must return a dict, message type -> Filter, got {subscriptions!r}")
    for message_type, message_filter in subscriptions.items():
        if not isinstance(message_filter, Filter):
            raise TypeError(f"{name}.subscriptions() must give each message type a Filter, got {message_filter!r} "
                            f"for {message_type}")
        unknown = sorted({term.comparison for alternative in message_filter.alternatives for term in alternative
                          if term.comparison not in COMPARISONS})
        if unknown:
            raise ValueError(f"{name}'s filter for {message_type} has unknown comparisons {unknown}; known: "
                             f"{', '.join(COMPARISONS)}")
    return subscriptions


def _holds(term: FixedTerm, attributes: Dict[str, Any], source: Optional[str]) -> bool:
    # 'source' is the message's publisher, even when the message has an attribute of that name, as engines read it
    if term.attribute == "source":
        value = source
    elif term.attribute in attributes:
        value = attributes[term.attribute]
    else:
        return False
    try:
        return _compares(term.comparison, value, term.value)
    except (TypeError, ValueError, OverflowError):
        # branch rules raise here, e.g. comparing a text with a number: the message goes on, and its engine, which
        # checks the full condition, meets the same error it would without the filter
        return True


def _compares(comparison, value, fixed):
    if comparison == "in":
        low, high = float(fixed[0]), sys.maxsize if fixed[1] == "inf" else float(fixed[1])
        return low <= value <= high
    if comparison in _NUMERIC:
        try:
            value, fixed = float(value), float(fixed)
        except ValueError:
            pass
    if comparison == ">":
        return value > fixed
    if comparison == ">=":
        return value >= fixed
    if comparison == "<":
        return value < fixed
    if comparison == "<=":
        return value <= fixed
    if comparison == "!=":
        return value != fixed
    return value == fixed
