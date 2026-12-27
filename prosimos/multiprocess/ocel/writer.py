"""
Writes a multi-process run as an OCEL 2.0 JSON file (docs/orchestrator.md, "Output"). OCEL events are atomic, so a
task is two events, its start and its completion, paired by an instance id; a message end is one event. Objects
created with created_by keep their IDs and timed values even without an event.
"""
import heapq
import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from itertools import chain, groupby
from typing import Dict, List, Optional, Tuple

import pytz

from prosimos.multiprocess.orchestrator.protocol import EngineReport, JoinedObject

OCEL_TYPES = {bool: "boolean", int: "integer", float: "float", datetime: "time", str: "string"}


@dataclass
class OcelProcess:
    """How one process appears in the OCEL output: what its engine reports to link each of its events to the objects
    its case holds then. A process without an objects section is one with an empty section."""

    # each object type's link_events (None: every event)
    link_events: Dict[str, Optional[Tuple[str, ...]]] = field(default_factory=dict)
    joins: Tuple[JoinedObject, ...] = ()  # every object joining one of its cases
    row_orders: Tuple[int, ...] = ()  # the order of each of its log rows' completions
    # each object type's qualifiers of its event links: (default, element id -> qualifier); a type not listed uses its
    # name
    link_qualifiers: Dict[str, Tuple[str, Dict[str, str]]] = field(default_factory=dict)
    row_start_orders: Tuple[int, ...] = ()  # the order of each of its log rows' starts, before their completions'

    @classmethod
    def of(cls, report: EngineReport) -> "OcelProcess":
        """The process as its engine's final report describes it."""
        return cls(report.link_events, tuple(report.joined_objects), tuple(report.logged_orders),
                   report.link_qualifiers, tuple(report.logged_start_orders))


@dataclass
class MessageEvent:
    """The OCEL event of a message end: its process and case (its number in the process's log), its element and
    activity, when it sent or took its messages, whether it sent or received them, and their types and ids, in the
    order they were published."""

    process: str
    case_id: int
    element_id: str
    activity: str
    at: datetime
    order: int  # its place among its engine's events at at
    message: str  # "sent" or "received"
    message_types: List[str] = field(default_factory=list)
    message_ids: List[str] = field(default_factory=list)


def message_events(ends) -> List[MessageEvent]:
    """The OCEL events of message ends, given as (process, end, "sent" or "received", message type, message id),
    where end is the MessageSide or CaseElement of a case and element, in the order the messages were published: one
    event per process, case, element and moment, e.g. one for all the messages of a fan-out, or for those a collect
    took at once. An end without a time has no event."""
    events = {}  # (process, case, element id, moment) -> its event, in the order of their first message
    for process, end, message, message_type, message_id in ends:
        # an element either sends (a throw or end event) or receives (a catch or start event), never both
        if end.at is not None:
            event = events.setdefault((process, end.case_id, end.element_id, end.at), MessageEvent(
                process, end.case_id, end.element_id, end.activity, end.at, end.order, message))
            event.message_types.append(message_type)
            event.message_ids.append(message_id)
    return list(events.values())


def object_links(o2o_links) -> Dict[str, List[Tuple[str, str]]]:
    """Object id -> [(target object id, qualifier)] of the (source, target, qualifier) o2o links: an object's links go
    to its own row, whichever process or catalogue writes it, and a link made twice is written once."""
    links = {}
    for source, target, qualifier in o2o_links:
        made = links.setdefault(source, [])
        if (target, qualifier) not in made:
            made.append((target, qualifier))
    return links


def write_ocel(path, processes, rows, logged_elements=None, message_events=None, object_links=None,
               static_objects=None, created_objects=()):
    """Writes the OCEL file: a start and a complete event per row, and one event per MessageEvent. processes:
    process -> OcelProcess, in the configuration's order; rows and logged_elements as the merged log and the run
    report hold them; the message events and the catalogue objects (static_objects) as the runner's output.py builds
    them; object_links: object id -> [(object id, qualifier)]."""
    logged_elements = logged_elements or {}
    message_events = [event for event in message_events or [] if event.process in processes]
    object_links = object_links or {}
    ocel_objects, attribute_values = [], {}
    for object_type, object_id, object_attributes in chain(static_objects or (), created_objects):
        attributes = [{"name": name, "value": _json_value(value), "time": _time(time)}
                      for name, value, time in object_attributes]
        for attribute in attributes:
            attribute_values.setdefault(object_type, {}).setdefault(attribute["name"], []).append(attribute["value"])
        attribute_values.setdefault(object_type, {})
        ocel_objects.append({"id": object_id, "type": object_type, "attributes": attributes,
                             "relationships": [{"objectId": target, "qualifier": qualifier}
                                               for target, qualifier in object_links.get(object_id, [])]})

    # every event links each object its case holds at its time, with its type's qualifier at the event: those that
    # joined the case before it, or at its time and its order or earlier
    joins = defaultdict(list)
    for process, settings in processes.items():
        for join in settings.joins:
            joins[process, join.case_id].append(join)

    def held(process, case_id, element_id, at, order):
        link_events, qualifiers = processes[process].link_events, processes[process].link_qualifiers

        def qualifier(object_type):
            default, by_element = qualifiers.get(object_type, (object_type, {}))
            return by_element.get(element_id, default)

        return [(join.object_id, qualifier(join.object_type)) for join in joins[process, case_id]
                if (join.at, join.order) <= (at, order)
                and (link_events.get(join.object_type) is None or element_id in link_events[join.object_type])]

    tasks, rows_so_far = [], {}
    for process, row in rows:
        number = rows_so_far[process] = rows_so_far.get(process, -1) + 1  # the row's place in its process's log
        if process not in processes:
            continue
        settings = processes[process]
        tasks.append({"process": process, "case_id": int(row["case_id"]), "row": number,
                      "element_id": logged_elements[process][number] if process in logged_elements else None,
                      "activity": row["activity"], "resource": row["resource"],
                      "start": _as_datetime(row["start_time"]), "start_pass": settings.row_start_orders[number],
                      "end": _as_datetime(row["end_time"]), "end_pass": settings.row_orders[number]})
    # instance ids: a case's task runs numbered from 1 in the order they start, rows in log order on ties
    runs = defaultdict(int)
    for task in sorted(tasks, key=lambda task: (task["start"], task["row"])):
        runs[task["process"], task["case_id"]] += 1
        task["instance_id"] = f"{task['process']}-{task['case_id']}-{runs[task['process'], task['case_id']]}"

    logged = []
    for task in tasks:
        for lifecycle, at, order in (("start", task["start"], task["start_pass"]),
                                     ("complete", task["end"], task["end_pass"])):
            logged.append({"time": at, "process": task["process"], "pass": order, "activity": task["activity"],
                           "attributes": [{"name": "lifecycle", "value": lifecycle},
                                          {"name": "instance_id", "value": task["instance_id"]},
                                          {"name": "resource", "value": task["resource"]}],
                           "links": held(task["process"], task["case_id"], task["element_id"], at, order)})
    for event in message_events:
        # several messages stay one event: each type once, in the order of its first message, and every id
        logged.append({"time": event.at, "process": event.process, "pass": event.order,
                       "activity": event.activity,
                       "attributes": [{"name": "message", "value": event.message},
                                      {"name": "message_type", "value": ",".join(dict.fromkeys(event.message_types))},
                                      {"name": "message_id", "value": ",".join(event.message_ids)}],
                       "message": event.message, "message_ids": event.message_ids,
                       "links": held(event.process, event.case_id, event.element_id, event.at, event.order)})

    # events are listed in time order; the sort keeps a task's start, listed first, before its completion when both
    # have the same time and pass (a task that takes no time at an element its engine doesn't watch)
    by_time = sorted(logged, key=lambda e: (e["time"], e["process"], e["pass"]))
    ordered = [event for _, moment in groupby(by_time, key=lambda e: e["time"]) for event in _sent_first(list(moment))]
    events = []
    for number, event in enumerate(ordered, start=1):
        relationships = [{"objectId": object_id, "qualifier": qualifier}
                         for object_id, qualifier in dict.fromkeys(event["links"])]
        events.append({
            "id": f"e{number}",
            "type": event["activity"],
            "time": _time(event["time"]),
            "attributes": event["attributes"],
            "relationships": relationships,
        })

    performed = {task["activity"] for task in tasks}
    messaging = {event.activity for event in message_events}
    ocel = {
        "objectTypes": [{"name": object_type, "attributes": [{"name": name, "type": _ocel_type(values)}
                                                             for name, values in sorted(names.items())]}
                        for object_type, names in sorted(attribute_values.items())],
        "eventTypes": [{"name": activity, "attributes": [
                           {"name": name, "type": "string"}
                           for name in [*(("lifecycle", "instance_id", "resource") if activity in performed else ()),
                                        *(("message", "message_type", "message_id") if activity in messaging else ())]]}
                       for activity in sorted({event["type"] for event in events})],
        "objects": ocel_objects,
        "events": events,
    }
    with open(path, "w", encoding="utf-8") as ocel_file:
        json.dump(ocel, ocel_file, indent=1, ensure_ascii=False)


def _sent_first(moment):
    """The events of one moment, in their sorted order, except that a message's sent event comes before the events
    that received it: each event follows its process's previous event and the sent events of the messages it
    received, and of the events that may come next, the first in the sorted order does. A chain at one moment, where
    a process sends what it received, follows the messages."""
    sent = defaultdict(list)  # message id -> its sent events at this moment, several with fan_in
    for number, event in enumerate(moment):
        if event.get("message") == "sent":
            for message_id in event["message_ids"]:
                sent[message_id].append(number)
    after = defaultdict(list)  # event number -> the numbers of the events that wait for it
    waiting = [0] * len(moment)  # per event, how many events it waits for
    previous = {}  # process -> its last event so far
    for number, event in enumerate(moment):
        before = {previous[event["process"]]} if event["process"] in previous else set()
        if event.get("message") == "received":
            before |= {sender for message_id in event["message_ids"] for sender in sent.get(message_id, ())}
        for earlier in before:
            after[earlier].append(number)
        waiting[number] = len(before)
        previous[event["process"]] = number
    ready = [number for number in range(len(moment)) if not waiting[number]]
    heapq.heapify(ready)
    result = []
    while ready:
        number = heapq.heappop(ready)
        result.append(moment[number])
        for later in after[number]:
            waiting[later] -= 1
            if not waiting[later]:
                heapq.heappush(ready, later)
    if len(result) < len(moment):
        stuck = sorted({event["process"] for number, event in enumerate(moment) if waiting[number]})
        raise ValueError(f"The events of {', '.join(stuck)} at {_time(moment[0]['time'])} can't be ordered: a message "
                         f"is received before it is sent in the engines' own orders of their events")
    return result


def _json_value(value):
    if hasattr(value, "item"):  # a NumPy number, e.g. a drawn continuous case attribute
        value = value.item()
    if isinstance(value, list):  # an appended attribute: OCEL attribute values are single values, so JSON text
        return json.dumps([_json_value(element) for element in value])
    return _time(value) if isinstance(value, datetime) else value


def _ocel_type(values):
    """The OCEL type of a column of values: integers mixed with floats are floats; any other mix is a string."""
    types = {OCEL_TYPES.get(type(value), "string") for value in values if value is not None}
    if types == {"integer", "float"}:
        return "float"
    return types.pop() if len(types) == 1 else "string"


def _time(moment):
    """ISO 8601 in UTC, as OCEL files write it, e.g. 2023-04-03T10:08:18.000000Z."""
    return moment.astimezone(pytz.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _as_datetime(value):
    # timestamps come as datetimes, or as strings when they have no fractional seconds
    return value if isinstance(value, datetime) else datetime.fromisoformat(value)
