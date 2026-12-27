"""A process's 'messages' section once read (docs/messaging.md): the parser builds it, the engine acts on it."""
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Dict, Optional, Tuple

from prosimos.multiprocess.orchestrator.protocol import Filter, FixedTerm

COMPARISONS = ("=", "!=", "<", "<=", ">", ">=", "in")  # the ones branch rules understand
AGGREGATE_FUNCTIONS = {"sum", "count", "min", "max"}


@dataclass(frozen=True)
class ConditionTerm:
    """Compares a message attribute (or 'source') with a fixed value or with a case attribute."""

    attribute: str
    comparison: str
    value: Any = None
    case_attribute: Optional[str] = None


@dataclass(frozen=True)
class QuoteSettings:
    """A publish entry's quote: the lines it asks for, by when, and the types of its replies, modify and cancel."""

    accepted: str
    declined: str
    cancel: str
    modify: Optional[str] = None
    # the lines, read as fan_out reads its messages: N identical ones, N from a case attribute, or one per entry of a
    # list, carried as quantity_as
    quantity: Optional[int] = None
    quantity_attribute: Optional[str] = None
    quantity_list: Optional[str] = None
    quantity_as: Optional[str] = None
    within: Optional[timedelta] = None  # None, and no within_attribute: no limit
    within_attribute: Optional[str] = None  # the case attribute holding the limit, a number of within_unit
    within_unit: Optional[str] = None  # weeks, days or hours
    request: Optional[str] = None  # the single object type whose id identifies the quote; a loaded quote has one


@dataclass(frozen=True)
class PublishPoint:
    """A 'publish' entry: the messages a case publishes when it passes event_id."""

    event_id: str
    type: str
    attributes: Tuple[str, ...]  # from the case's values; the engine fills in 'index'
    fan_out: Optional[int] = None
    fan_out_attribute: Optional[str] = None  # the case attribute holding the number
    fan_out_list: Optional[str] = None  # a case attribute holding a list: one message per entry, carried as fan_out_as
    fan_out_as: Optional[str] = None
    fan_in: Optional[int] = None  # the number of members whose parts make one message
    fan_in_attribute: Optional[str] = None  # the case attribute holding that number
    # case attributes the members of one group share, sent by their plain names; () makes one group at a time
    same: Tuple[str, ...] = ()
    gathered: Tuple[Tuple[str, str], ...] = ()  # (message attribute, case attribute): a list of the members' values
    # (message attribute, function, case attribute, initial): over the members' values
    computed: Tuple[Tuple[str, str, str, Optional[float]], ...] = ()
    deadline: Optional[timedelta] = None  # after a group's first part, it is sent with the parts it has
    # the parts a group needs to be sent at its deadline; None: 1 with a deadline (fan_in, the max, without)
    fan_in_min: Optional[int] = None
    fan_in_min_attribute: Optional[str] = None  # the case attribute holding that min
    quote: Optional[QuoteSettings] = None  # with it, the case asks a quote instead of throwing a plain message
    object_attributes: tuple[tuple[str, tuple[str, ...]], ...] = ()

    @property
    def fans_out(self):
        """Whether the entry has a fan_out (else it publishes one message, without an index)."""
        return self.fan_out is not None or self.fan_out_attribute is not None or self.fan_out_list is not None

    @property
    def fans_in(self):
        """Whether the entry has a fan_in: the parts of several cases make one message."""
        return self.fan_in is not None or self.fan_in_attribute is not None


@dataclass(frozen=True)
class ConsumePoint:
    """A 'consume' entry: the messages a case waiting at event_id takes, and what it does with them."""

    event_id: str
    type: str
    condition: Optional[Tuple[Tuple[ConditionTerm, ...], ...]]  # alternatives of terms; None takes every message
    copy: Tuple[Tuple[str, str], ...] = ()  # (case attribute, message attribute)
    starts_case: bool = False
    capacity: float = 1  # max cases one message resumes (math.inf: no limit)
    capacity_attribute: Optional[str] = None  # the message attribute holding that max
    collect: int = 1  # min messages a case claims here before it goes on
    collect_attribute: Optional[str] = None  # the case attribute holding that min
    append: Tuple[Tuple[str, str], ...] = ()  # (case attribute, message attribute): added to a list
    # (case attribute, function, message attribute, initial): over every message claimed into that case attribute
    aggregate: Tuple[Tuple[str, str, str, Optional[float]], ...] = ()
    collect_max: Optional[float] = None  # max messages a case claims here; None: the same as min (math.inf: no limit)
    collect_max_attribute: Optional[str] = None
    same: Tuple[str, ...] = ()  # message attributes every message a case claims here has the same values of
    capacity_min: int = 1  # min cases waiting before one message resumes them
    capacity_min_attribute: Optional[str] = None
    objects: tuple[str, ...] = ()
    object_attributes: tuple[tuple[str, tuple[str, ...]], ...] = ()


@dataclass(frozen=True)
class MessagingModel:
    """A process's 'publish' and 'consume' entries."""

    publish: Tuple[PublishPoint, ...] = ()
    consume: Tuple[ConsumePoint, ...] = ()

    def subscriptions(self) -> Dict[str, Filter]:
        """The message types the process consumes, in name order, each with its filter: the alternatives of all its
        consume entries of the type, each kept to its terms with a fixed value. A term against a case attribute
        stays in the process, so an entry without a condition, or an alternative without a fixed term, lets every
        message through."""
        filters = {}
        for message_type in sorted({point.type for point in self.consume}):
            alternatives = []
            for point in self.consume:
                if point.type != message_type:
                    continue
                for alternative in point.condition or ((),):
                    fixed = tuple(FixedTerm(term.attribute, term.comparison, term.value) for term in alternative
                                  if term.case_attribute is None)
                    if fixed not in alternatives:
                        alternatives.append(fixed)
            filters[message_type] = Filter() if () in alternatives else Filter(tuple(alternatives))
        return filters

    @property
    def started_by_messages(self) -> bool:
        """Whether the process's cases are started by messages instead of an arrival schedule."""
        return any(point.starts_case for point in self.consume)
