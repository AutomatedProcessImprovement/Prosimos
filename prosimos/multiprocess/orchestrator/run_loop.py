"""The run loop: a shared clock that steps the engines and routes their messages (docs/orchestrator.md)."""
import copy
import itertools
import random
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from prosimos.multiprocess.orchestrator.consumer_groups import check_no_orchestrator, checked_consumer_groups
from prosimos.multiprocess.orchestrator.filters import checked_filters, passes
from prosimos.multiprocess.orchestrator.load_balancing import checked_load_balancing, offer_order
from prosimos.multiprocess.orchestrator.protocol import (ORCHESTRATOR, EngineReport, Message, QuoteKind,
                                                         SimulationEngine, Verdict)
from prosimos.multiprocess.orchestrator.quotes import OUTCOMES, QuoteBook, broken_promises


@dataclass
class RunReport:
    """What happened during a run, and what was left over at the end, as the orchestrator saw it; and what each
    engine reported when the run was over, for whoever started the run to join."""

    executed: List[Tuple[datetime, str]] = field(default_factory=list)  # (event time, process) per step
    published: List[Message] = field(default_factory=list)  # every message, as stamped
    copies: List[Tuple[str, str]] = field(default_factory=list)  # (message id, group) per copy made
    claims: List[Tuple[str, str, datetime]] = field(default_factory=list)  # (message id, process, time)
    discards: List[Tuple[str, str, datetime]] = field(default_factory=list)  # (message id, process, time)
    unclaimed: List[Tuple[str, Message]] = field(default_factory=list)  # (group, message) left in the pool
    warnings: List[str] = field(default_factory=list)  # the orchestrator's own: routing, and quotes
    quotes: Dict[str, Dict[str, int]] = field(default_factory=dict)  # quote type -> how often each of OUTCOMES
    # quote type -> how many portions moved on after their quote's ready_by, and how late on average and at most; and
    # how many hadn't moved on by the end of the run past their ready_by, and the longest overdue then (a lower bound)
    broken_promises: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # process -> what its engine reported when the run was over (finish()), in process name order, for the runner
    engine_reports: Dict[str, EngineReport] = field(default_factory=dict)

    @property
    def discarded_counts(self) -> Dict[Tuple[str, str], int]:
        """Discards per (message type, process)."""
        type_of = {message.id: message.type for message in self.published}
        return dict(Counter((type_of[message_id], process) for message_id, process, _ in self.discards))


@dataclass(eq=False)
class _PooledCopy:
    """A group's copy of a message, waiting to be claimed."""

    message: Message
    group: str
    discarded_by: Set[str] = field(default_factory=set)


def _check_one_group(message, groups):
    """A quote type reaches exactly one group: the members of that group answer its quotes."""
    if len(groups) > 1:
        raise ValueError(f"{message.type} {message.id} from {message.source} asks a quote of type "
                         f"{message.quote.quote_type}, which the groups {groups} subscribe to: a quote type must "
                         f"reach exactly one group")


def orchestrate(
    engines: Dict[str, SimulationEngine],
    consumer_groups: Optional[Dict[str, List[str]]] = None,
    seed: Optional[int] = None,
    load_balancing: Optional[Dict[str, Dict[str, Union[Dict[str, float], List[str]]]]] = None,
) -> RunReport:
    """Runs built engines, keyed by process name, on one clock (docs/orchestrator.md, "Message routing"). The
    order members are offered a message in follows their group's policy in load_balancing (random without one),
    drawn from the orchestrator's own generator, not the engines'."""
    names = sorted(engines)
    check_no_orchestrator(names)
    consumer_groups = checked_consumer_groups(names, consumer_groups)
    load_balancing = checked_load_balancing(consumer_groups, load_balancing)
    group_of = {member: group for group, members in consumer_groups.items() for member in members}
    # process -> message type -> the filter its engine subscribed with
    subscriptions = {name: checked_filters(name, engines[name].subscriptions()) for name in names}
    routing = {}
    for group in sorted(consumer_groups):
        for message_type in sorted({t for member in consumer_groups[group] for t in subscriptions[member]}):
            routing.setdefault(message_type, []).append(group)

    rng = random.Random(f"orchestrator-{seed}") if seed is not None else random.Random()
    report = RunReport()
    # only the requester's settings say which types are quote types, so each is checked at its first quote
    checked_quote_types: Set[str] = set()
    quote_book = QuoteBook()
    pool: List[_PooledCopy] = []
    copies_left: Dict[str, int] = {}
    claimed_ids: Set[str] = set()
    next_id = itertools.count(1)
    next_line_id = itertools.count(1)

    def warn(text):
        report.warnings.append(text)

    def recipients_of(group, message):
        return [m for m in consumer_groups[group] if message.type in subscriptions[m] and m != message.source]

    def resolve(pooled):
        pool.remove(pooled)
        copies_left[pooled.message.id] -= 1
        if copies_left[pooled.message.id] == 0 and pooled.message.id not in claimed_ids:
            message = pooled.message
            warn(f"{message.type} {message.id} from {message.source} was discarded by every recipient")

    while True:
        due = [(t, name) for name in engines if (t := engines[name].next_event_time()) is not None]
        if not due:
            break
        now, name = min(due)
        published = engines[name].step()
        report.executed.append((now, name))

        new_copies = []
        # the replies to quotes join the messages of this step, published by the orchestrator
        outgoing = [(message, name) for message in published]
        for message, source in outgoing:
            message.id, message.source, message.time = f"m{next(next_id)}", source, now
            report.published.append(message)
            if message.quote is not None:
                for line in message.quote.lines:
                    line.id = f"l{next(next_line_id)}"
                quote_type = message.quote.quote_type
                groups = routing.get(quote_type, [])
                if quote_type not in checked_quote_types:
                    _check_one_group(message, groups)
                    checked_quote_types.add(quote_type)
                # a quote isn't pooled: the members of its one group are asked at once, never the requester; each comes
                # with its filter, which the quote book checks against the lines it asks about
                members = {member: subscriptions[member][quote_type] for group in groups
                           for member in consumer_groups[group]
                           if quote_type in subscriptions[member] and member != name}
                if message.quote.kind is QuoteKind.QUOTE:
                    outgoing.append((quote_book.answer(message, members, engines.__getitem__, now, warn), ORCHESTRATOR))
                elif message.quote.kind is QuoteKind.MODIFY:
                    outgoing.append((quote_book.modify(message, members, engines.__getitem__, now, warn), ORCHESTRATOR))
                else:
                    quote_book.cancel(message, engines.__getitem__, now)
                continue
            # a message never goes back to its publisher, so a group with no other subscriber gets no copy
            groups = [group for group in routing.get(message.type, []) if recipients_of(group, message)]
            if not groups:
                if message.type in subscriptions.get(source, ()):
                    warn(f"{message.type} {message.id} from {source}: no subscriber other than its publisher")
                else:
                    warn(f"{message.type} {message.id} from {source} has no subscribers")
            copies_left[message.id] = len(groups)
            for group in groups:
                pooled = _PooledCopy(copy.deepcopy(message), group)
                pool.append(pooled)
                new_copies.append(pooled)
                report.copies.append((message.id, group))

        # the stepping engine's group, and any group whose member a cancel or modify freed items at
        offered_groups = {group_of[name], *(group_of[member] for member in quote_book.released_at)}
        quote_book.released_at.clear()
        # oldest first: the pool keeps copies in the order they were published, the new ones last
        new_ids = {id(pooled) for pooled in new_copies}
        to_offer = [pooled for pooled in pool if id(pooled) in new_ids or pooled.group in offered_groups]
        for pooled in to_offer:
            message = pooled.message
            recipients = recipients_of(pooled.group, message)
            candidates = [m for m in recipients if m not in pooled.discarded_by]
            # the policy orders every candidate, so its draws are those of a run without filters; a member whose
            # filter the message fails is then skipped, as if it had discarded it unasked: no case of its could take
            # the message, and the copy is never offered to it again
            for member in offer_order(load_balancing.get(pooled.group), candidates, rng):
                if not passes(subscriptions[member][message.type], message):
                    pooled.discarded_by.add(member)
                    continue
                verdict = engines[member].deliver(message, now)
                if not isinstance(verdict, Verdict):
                    raise TypeError(f"{member}.deliver() must return a Verdict, got {verdict!r}")
                if verdict is Verdict.CLAIMED:
                    report.claims.append((message.id, member, now))
                    claimed_ids.add(message.id)
                    resolve(pooled)
                    break
                if verdict is Verdict.DISCARDED:
                    pooled.discarded_by.add(member)
                    report.discards.append((message.id, member, now))
            else:
                if all(m in pooled.discarded_by for m in recipients):
                    resolve(pooled)

    report.unclaimed = [(pooled.group, pooled.message) for pooled in pool]
    report.quotes = {quote_type: {outcome: counts[outcome] for outcome in OUTCOMES}
                     for quote_type, counts in quote_book.outcomes.items()}
    # the run is over: each engine reports what it did, and the runner joins those reports; the orchestrator only
    # reads when quoted portions moved on, for its promises
    moved = {}
    for name in names:
        engine_report = engines[name].finish()
        if not isinstance(engine_report, EngineReport):
            raise TypeError(f"{name}.finish() must return an EngineReport, got {engine_report!r}")
        report.engine_reports[name] = engine_report
        moved.update(((name, message_id), at) for message_id, at in engine_report.moved.items())
    late, overdue = broken_promises(quote_book, moved, report.executed[-1][0] if report.executed else None)
    report.broken_promises = {quote_type: {"count": len(late.get(quote_type, [])),
                                           "average_late": _average(late.get(quote_type, [])),
                                           "most_late": max(late.get(quote_type, []), default=None),
                                           "undelivered": len(overdue.get(quote_type, [])),
                                           "most_overdue": max(overdue.get(quote_type, []), default=None)}
                              for quote_type in report.quotes}
    return report


def _average(spans):
    return sum(spans, timedelta()) / len(spans) if spans else None
