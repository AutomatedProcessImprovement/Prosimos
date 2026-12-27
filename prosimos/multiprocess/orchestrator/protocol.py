"""
The contract between the engines and the orchestrator (docs/orchestrator.md, "Engine interface"). It depends on no
particular simulator.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, NamedTuple, Optional, Tuple


ORCHESTRATOR = "orchestrator"  # the source of the replies to quotes, so no process may have this name


@dataclass(frozen=True)
class FixedTerm:
    """A message's attribute, or 'source' for the process that published it, compared with a fixed value as branch
    rules compare: comparison is one of =, !=, <, <=, >, >=, and in (value: [low, high])."""

    attribute: str
    comparison: str
    value: Any


@dataclass(frozen=True)
class Filter:
    """What a message of one type must meet for a process to possibly accept it: every term of at least one of the
    alternatives. An alternative without terms lets every message through, as the default does."""

    alternatives: Tuple[Tuple[FixedTerm, ...], ...] = ((),)

    @property
    def lets_everything_through(self) -> bool:
        return () in self.alternatives


@dataclass
class Line:
    """One line of a quote, matched by a member's consume condition for the quote type like a message of that type.
    The requester sets attributes; the orchestrator sets id when it stamps the quote."""

    attributes: Dict[str, Any] = field(default_factory=dict)
    id: Optional[str] = None


class QuoteKind(Enum):
    """What a message with a Quote asks for."""

    QUOTE = "quote"
    MODIFY = "modify"
    CANCEL = "cancel"


@dataclass
class Quote:
    """A quote, modify or cancel for the members that supply its lines. request: the id of the quote's request
    object; limit: None for no limit; accepted, declined: the reply types."""

    kind: QuoteKind
    quote_type: str
    request: str
    lines: List[Line] = field(default_factory=list)
    limit: Optional[timedelta] = None
    accepted: Optional[str] = None
    declined: Optional[str] = None


@dataclass
class Message:
    """One object passed between processes. The publishing process sets type, attributes, and objects, and a quote's
    requester its quote; the orchestrator sets id, source and time when it stamps the message, and never reads or
    changes objects."""

    type: str
    attributes: Dict[str, Any] = field(default_factory=dict)
    id: Optional[str] = None
    source: Optional[str] = None
    time: Optional[datetime] = None
    quote: Optional[Quote] = None
    # the values of the objects the message is about, grouped per object: object id -> {attribute: value}
    objects: Dict[str, Dict[str, Any]] = field(default_factory=dict)


# a member's answer to a quote: line id -> the times its matching items not yet promised would be ready, earliest first
Slots = Dict[str, List[datetime]]


class Verdict(Enum):
    """An engine's answer to one offered message."""

    CLAIMED = "claimed"
    DISCARDED = "discarded"
    PENDING = "pending"


@dataclass
class StalledCase:
    """A case still waiting for a message when the run ended; case_id is its number in its process's log."""

    case_id: int
    event_id: str
    message_types: List[str]  # the types it waits for: any one of them resumes it (several in a race)
    waiting_since: datetime
    collected: int = 0  # messages it had claimed at that event...
    needed: int = 1  # ...of the ones it needed (more than 1 with collect)


@dataclass(frozen=True)
class _Side:
    """The end of a message at a case and element, as a MessageSide and a CaseElement say it. An end of a Prosimos
    engine writes an OCEL event of its own for it, activity at time at, enabled when the case reached it (a catch
    event: when it began waiting there); an engine that writes no events leaves these None. case_id is the case's
    number in its process's log, None for the orchestrator's own messages."""

    case_id: Optional[int]
    element_id: str
    activity: Optional[str] = None
    at: Optional[datetime] = None
    enabled: Optional[datetime] = None
    # with at: its place among its engine's events at that time (see JoinedObject)
    order: Optional[int] = None


@dataclass(frozen=True)
class MessageSide(_Side):
    """One side of a message: the case and element that sent or took the message message_id, as an engine records
    it (EngineReport.published or claimed)."""

    message_id: str = field(kw_only=True)


class CreatedObject(NamedTuple):
    """An object reported by its creator, with each attribute value and the time it was set."""

    object_type: str
    id: str
    attributes: List[Tuple[str, Any, datetime]]


@dataclass(frozen=True)
class JoinedObject:
    """An object joining one of the engine's cases (case_id, its number in its process's log) at an element, at time
    at: created, received, or picked. order places it among the engine's events at the same time: an event at that
    time holds the object if its own order isn't lower."""

    case_id: int
    object_type: str
    object_id: str
    element_id: str
    at: datetime
    order: int


@dataclass
class EngineReport:
    """What one engine has to report when the run is over."""

    stalled: List[StalledCase] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)  # raised inside this engine during the run
    # which of its cases and elements published and took each message: the sending and the taking sides
    published: List[MessageSide] = field(default_factory=list)
    claimed: List[MessageSide] = field(default_factory=list)
    logged_elements: List[str] = field(default_factory=list)  # the element id of each row of its log, in order
    # the id of each quote or modify message that reserved lines here -> when the portion holding them moved on
    moved: Dict[str, datetime] = field(default_factory=dict)
    # its log, kept by the engine during the run and handed over only here: the columns, then the rows in order
    log_columns: List[str] = field(default_factory=list)
    log_rows: List[List[Any]] = field(default_factory=list)
    created_objects: List[CreatedObject] = field(default_factory=list)
    # every object of its organization's catalogues one of its cases held, with each attribute value and the time it
    # was set, from the start of the run to the engine's last event; an object of a catalogue its process may not use
    # (catalogue_access) has no values
    catalogue_objects: List[CreatedObject] = field(default_factory=list)
    # every object joining one of its cases, in order, the order of each log row's completion and of its start (see
    # JoinedObject), and each object type's link_events (None: every event); link_events is None for an engine that
    # writes no events
    joined_objects: List[JoinedObject] = field(default_factory=list)
    logged_orders: List[int] = field(default_factory=list)
    logged_start_orders: List[int] = field(default_factory=list)
    link_events: Optional[Dict[str, Optional[Tuple[str, ...]]]] = None
    # each object type's qualifiers of its event links: (default, element id -> qualifier)
    link_qualifiers: Dict[str, Tuple[str, Dict[str, str]]] = field(default_factory=dict)
    # (source object id, target object id, qualifier) of each o2o link its objects made
    o2o_links: List[Tuple[str, str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class CaseElement(_Side):
    """One element of one case of the process; for a message, also its OCEL event, as in its MessageSide."""

    process: str = field(kw_only=True)


@dataclass
class MessageRecord:
    """Who published a message and who took it, joined after the run: several publishers with fan-in, several
    claimers with capacity, none if no case took it, and no publishers if its engine keeps no records."""

    message_id: str
    type: str
    publishers: List[CaseElement] = field(default_factory=list)
    claimers: List[CaseElement] = field(default_factory=list)


class SimulationEngine(ABC):
    """The only methods the orchestrator may call on an engine; engines never call the orchestrator."""

    @abstractmethod
    def subscriptions(self) -> Dict[str, Filter]:
        """The message types this process consumes, each with its filter, from its model configuration. Called once,
        at setup."""

    @abstractmethod
    def next_event_time(self) -> Optional[datetime]:
        """When your next event is due; None when nothing is (cases waiting for a message don't count)."""

    @abstractmethod
    def step(self) -> List[Message]:
        """Perform exactly one event and return the messages it published; the only way to publish."""

    @abstractmethod
    def deliver(self, message: Message, now: datetime) -> Verdict:
        """Offers one pending message at now. CLAIMED binds it to one case at now; this copy is never offered again.
        DISCARDED: the engine will never want it, whatever happens. PENDING: not now; an engine that isn't sure
        must answer PENDING."""

    @abstractmethod
    def estimate(self, message: Message, now: datetime) -> Slots:
        """When this member could have each line of the stamped quote message (its quote in message.quote) ready at
        now; changes nothing."""

    @abstractmethod
    def moved(self, message: Message, now: datetime) -> bool:
        """Whether some line the stamped quote message reserved here has already moved on at now; changes
        nothing."""

    @abstractmethod
    def reserve(self, message: Message, line_ids: List[str], now: datetime) -> None:
        """Books the lines line_ids of the stamped quote message at now, for its requester."""

    @abstractmethod
    def release(self, message: Message, line_ids: List[str], now: datetime) -> None:
        """Frees the lines line_ids of the stamped quote message at now, which this member booked."""

    @abstractmethod
    def finish(self) -> EngineReport:
        """Called once, after the loop; returns the engine's EngineReport. Nothing is published or delivered."""
