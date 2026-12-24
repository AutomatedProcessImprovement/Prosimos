"""
Writes a multi-process run as an OCEL 2.0 JSON file (docs/orchestrator.md, "Output"). Objects created with created_by
keep their IDs and timed values even without an event.
"""
import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from itertools import chain
from typing import Dict, Optional, Tuple

import pytz

from prosimos.orchestration.protocol import JoinedObject

OCEL_TYPES = {bool: "boolean", int: "integer", float: "float", datetime: "time", str: "string"}


@dataclass
class OcelProcess:
    """How one process appears in the OCEL output: what its engine reports to link each of its events to the objects
    its case holds then. A process without an objects section is one with an empty section."""

    # each object type's link_events (None: every event)
    link_events: Dict[str, Optional[Tuple[str, ...]]] = field(default_factory=dict)
    joins: Tuple[JoinedObject, ...] = ()  # every object joining one of its cases
    row_orders: Tuple[int, ...] = ()  # the order of each of its log rows' events
    # each object type's qualifiers of its event links: (default, element id -> qualifier); a type not listed uses its
    # name
    link_qualifiers: Dict[str, Tuple[str, Dict[str, str]]] = field(default_factory=dict)


@dataclass
class MessageEvent:
    """The OCEL event of a message end: its process and case (as the engine names it), its element and activity,
    when it sent or took its messages and when the case reached it."""

    process: str
    case: str
    element_id: str
    activity: str
    at: datetime
    enabled: datetime
    order: int  # its place among its engine's events at at


def write_ocel(path, processes, rows, logged_elements=None, message_events=None, object_links=None,
               static_objects=None, created_objects=()):
    """Writes the OCEL file: an event per row, and one per MessageEvent. processes: process -> OcelProcess, in the
    configuration's order; rows and logged_elements as the merged log and the run report hold them; the message
    events and the catalogue objects (static_objects) as output.py builds them; object_links: object id ->
    [(object id, qualifier)]."""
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

    # every row and message event becomes an event, linking each object its case holds then, with its type's
    # qualifier at the event: those that joined the case before it, or at its time and its order or earlier
    joins = defaultdict(list)
    for process, settings in processes.items():
        for join in settings.joins:
            joins[process, join.case].append(join)

    def held(process, case, element_id, at, order):
        link_events, qualifiers = processes[process].link_events, processes[process].link_qualifiers

        def qualifier(object_type):
            default, by_element = qualifiers.get(object_type, (object_type, {}))
            return by_element.get(element_id, default)

        return [(join.object_id, qualifier(join.object_type)) for join in joins[process, case]
                if (join.at, join.order) <= (at, order)
                and (link_events.get(join.object_type) is None or element_id in link_events[join.object_type])]

    logged, rows_so_far = [], {}
    for process, row in rows:
        number = rows_so_far[process] = rows_so_far.get(process, -1) + 1  # the row's place in its process's log
        if process not in processes:
            continue
        element_id = logged_elements[process][number] if process in logged_elements else None
        at, order = _as_datetime(row["end_time"]), processes[process].row_orders[number]
        case = f"{process}-{row['case_id']}"  # as its engine names it in its joins
        logged.append({"time": at, "process": process, "pass": order, "activity": row["activity"],
                       "resource": row["resource"], "start": _as_datetime(row["start_time"]),
                       "enabled": _as_datetime(row["enable_time"]),
                       "links": held(process, case, element_id, at, order)})
    for event in message_events:
        logged.append({"time": event.at, "process": event.process, "pass": event.order, "activity": event.activity,
                       "resource": None, "start": event.at, "enabled": event.enabled,
                       "links": held(event.process, event.case, event.element_id, event.at, event.order)})

    # events are listed in time order, a task's at its completion; the rows came in execution order
    events = []
    for number, event in enumerate(sorted(logged, key=lambda e: (e["time"], e["process"], e["pass"])), start=1):
        relationships = [{"objectId": object_id, "qualifier": qualifier}
                         for object_id, qualifier in dict.fromkeys(event["links"])]
        # an extension of OCEL, whose events are atomic: when the task started and when it was enabled; a message
        # event has no resource
        attributes = [] if event["resource"] is None else [{"name": "resource", "value": event["resource"]}]
        events.append({
            "id": f"e{number}",
            "type": event["activity"],
            "time": _time(event["time"]),
            "attributes": attributes + [{"name": "start_time", "value": _time(event["start"])},
                                        {"name": "enable_time", "value": _time(event["enabled"])}],
            "relationships": relationships,
        })

    performed = {event["type"] for event in events if event["attributes"][0]["name"] == "resource"}
    ocel = {
        "objectTypes": [{"name": object_type, "attributes": [{"name": name, "type": _ocel_type(values)}
                                                             for name, values in sorted(names.items())]}
                        for object_type, names in sorted(attribute_values.items())],
        "eventTypes": [{"name": activity, "attributes": [
                           *([{"name": "resource", "type": "string"}] if activity in performed else []),
                           {"name": "start_time", "type": "time"}, {"name": "enable_time", "type": "time"}]}
                       for activity in sorted({event["type"] for event in events})],
        "objects": ocel_objects,
        "events": events,
    }
    with open(path, "w", encoding="utf-8") as ocel_file:
        json.dump(ocel, ocel_file, indent=1, ensure_ascii=False)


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
