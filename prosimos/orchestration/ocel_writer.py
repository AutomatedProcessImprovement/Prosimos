"""
Writes a multi-process run as an OCEL 2.0 JSON file (docs/orchestrator.md, "Output"). A case's object is written
only when an event refers to it, as pm4py would leave it out on reading. Objects created with created_by keep
their IDs and timed values even without an event. Engines number their cases on their own, so the writer names
case objects <object type>-<number> per object type across its processes (object_ids).
"""
import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from itertools import chain
from typing import Dict, List, Optional, Tuple, Union

import pytz

from prosimos.orchestration.protocol import JoinedObject

OCEL_TYPES = {bool: "boolean", int: "integer", float: "float", datetime: "time", str: "string"}


@dataclass
class OcelProcess:
    """How one process appears in the OCEL output."""

    object_type: Optional[str]  # None when the process's cases have no OCEL object of their own
    qualifier: Optional[str] = None  # of each event's link to its own case's object; None means object_type
    qualifier_by_activity: Dict[str, str] = field(default_factory=dict)  # task id -> qualifier, overriding it
    attributes: Tuple[str, ...] = ()  # the attributes written to its objects; the others are left out
    # with an objects section, each object type's link_events (None: every event); None without one
    link_events: Optional[Dict[str, Optional[Tuple[str, ...]]]] = None
    joins: Tuple[JoinedObject, ...] = ()  # with an objects section, every object joining one of its cases
    row_orders: Tuple[int, ...] = ()  # with an objects section, the order of each of its log rows' events
    # with an objects section, each object type's qualifiers of its event links: (default, element id -> qualifier);
    # a type not listed uses its name
    link_qualifiers: Dict[str, Tuple[str, Dict[str, str]]] = field(default_factory=dict)

    @property
    def writes_events(self):
        """Whether its events are written: it has an object type or an objects section."""
        return self.object_type is not None or self.link_events is not None


@dataclass
class MessageEvent:
    """The OCEL event of a message end with a qualifier: its case's object (process, object id), its element and
    activity, when it sent or took its messages and when the case reached it, and its links to the other ends'
    objects, ((process, object id), qualifier, carry)."""

    process: str
    object_id: str
    element_id: str
    activity: str
    at: datetime
    enabled: datetime
    links: List[Tuple[Tuple[str, str], str, Union[bool, Tuple[str, ...]]]] = field(default_factory=list)
    order: Optional[int] = None  # in a process with an objects section, its place among its engine's events at at


def object_ids(processes, objects):
    """(process, object id in its engine) -> its id in the output, numbered per object type in order of creation;
    at the same moment by the order of processes, then by case number."""
    order = {name: place for place, name in enumerate(processes)}
    of_type = defaultdict(list)
    for place, (process, case_object) in enumerate(objects):
        object_type = _settings(processes, process).object_type
        if object_type is not None:
            of_type[object_type].append((case_object.created, order[process], place, process, case_object.object_id))
    return {(process, object_id): f"{object_type}-{number}" for object_type, found in of_type.items()
            for number, (*_, process, object_id) in enumerate(sorted(found))}


def write_ocel(path, processes, objects, rows, logged_elements=None, message_events=None, object_links=None,
               static_objects=None, reference_links=None, tag_along=None, created_objects=()):
    """Writes the OCEL file: an event per row, and one per MessageEvent. processes: process -> OcelProcess, or its
    object type, in the configuration's order; objects, rows and logged_elements as the run report and the merged
    log hold them; the message events, the links and the catalogue objects (static_objects) as output.py builds
    them. With tag_along, an event linking a case's object also links the catalogue objects that object named when
    the event completed."""
    processes = {name: _settings(processes, name) for name in processes}
    logged_elements = logged_elements or {}
    message_events = [event for event in message_events or []
                      if event.process in processes and processes[event.process].writes_events]
    referred = _referred(processes, rows, message_events)
    objects = [(process, case_object) for process, case_object in objects
               if (process, case_object.object_id) in referred]
    ids = object_ids(processes, objects)

    def named(end):
        return ids[end] if isinstance(end, tuple) else end

    reference_links = reference_links or {}
    tagged = {ids[end]: timelines for end, timelines in (tag_along or {}).items() if end in ids}
    named_links = defaultdict(list)
    for source, targets in (object_links or {}).items():
        if source in ids or not isinstance(source, tuple):  # none from or to an object left out
            named_links[named(source)].extend((named(target), qualifier) for target, qualifier in targets
                                              if target in ids or not isinstance(target, tuple))
    case_objects = [(processes[process].object_type, ids[(process, case_object.object_id)],
                     _written(case_object, processes[process].attributes))
                    for process, case_object in objects
                    if process in processes and processes[process].object_type is not None]
    ocel_objects, attribute_values = [], {}
    for object_type, object_id, object_attributes in chain(case_objects, static_objects or (), created_objects):
        attributes = [{"name": name, "value": _json_value(value), "time": _time(time)}
                      for name, value, time in object_attributes]
        for attribute in attributes:
            attribute_values.setdefault(object_type, {}).setdefault(attribute["name"], []).append(attribute["value"])
        attribute_values.setdefault(object_type, {})
        ocel_objects.append({"id": object_id, "type": object_type, "attributes": attributes,
                             "relationships": [{"objectId": target, "qualifier": qualifier}
                                               for target, qualifier in named_links.get(object_id, [])]})

    # every row becomes an event, linked to its own case's object and its catalogue references; a message event to
    # its own case's object and the objects at the other end of its message
    def own_qualifier(settings, element_id):
        return settings.qualifier_by_activity.get(element_id, settings.qualifier or settings.object_type)

    # in a process with an objects section, an event links each object its case holds then, with its type's qualifier
    # at the event: those that joined the case before it, or at its time and its order or earlier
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
        settings = processes.get(process)
        if settings is None or not settings.writes_events:
            continue
        element_id = logged_elements[process][number] if process in logged_elements else None
        # the case's object id as its engine names it: <object type>-<number>, or <process>-<number> without a type
        case = (process, f"{settings.object_type or process}-{row['case_id']}")
        at, order = _as_datetime(row["end_time"]), 0
        if settings.link_events is None:
            own = [(ids[case], own_qualifier(settings, element_id))]
        else:
            order = settings.row_orders[number]
            own = held(process, case[1], element_id, at, order)
        logged.append({"time": at, "order": (0, number), "pass": order, "process": process, "case": case,
                       "activity": row["activity"], "resource": row["resource"],
                       "start": _as_datetime(row["start_time"]), "enabled": _as_datetime(row["enable_time"]),
                       "own": own, "links": [], "carries": [],
                       "activities": {row["activity"], element_id}, "carried": [],
                       "references": list(reference_links.get((process, number), []))})
    for place, event in enumerate(message_events):
        case = (event.process, event.object_id)
        settings = processes[event.process]
        if settings.link_events is None:
            own = [(ids[case], own_qualifier(settings, event.element_id))]
        else:
            own = held(event.process, event.object_id, event.element_id, event.at, event.order)
        logged.append({"time": event.at, "order": (1, place), "pass": event.order or 0, "process": event.process,
                       "case": case, "activity": event.activity,
                       "resource": None, "start": event.at, "enabled": event.enabled,
                       "own": own,
                       "links": [(ids[end], qualifier) for end, qualifier, _ in event.links],
                       "carries": [(ids[end], qualifier, carry) for end, qualifier, carry in event.links if carry],
                       "activities": {event.activity, event.element_id}, "carried": [],
                       "references": list(reference_links.get(("message", place), []))})

    # a link whose message entry carries it passes on to the later events of the case: every one, or those it names;
    # at the same time, the rows come first, in the order of their logs, then the message events
    carried_so_far = {}
    for event in sorted(logged, key=lambda event: (event["time"], event["order"])):
        case_links = carried_so_far.setdefault(event["case"], [])
        event["carried"] = [(object_id, qualifier) for object_id, qualifier, carry in case_links
                            if carry is True or event["activities"] & set(carry)]
        case_links.extend(event["carries"])

    # events are listed in time order, a task's at its completion; the rows came in execution order
    events = []
    for number, event in enumerate(sorted(logged, key=lambda e: (e["time"], e["process"], e["pass"])), start=1):
        # with tag_along, an event linking another case's object also links what that object named then
        tags = []
        for object_id, _ in [*event["links"], *event["carried"]]:
            if any(object_id == own_id for own_id, _ in event["own"]):
                continue
            for qualifier, timeline in tagged.get(object_id, []):
                named = [values for time, values in timeline if time <= event["time"]]
                if named:
                    tags.extend((value, qualifier) for value in named[-1])
        links = chain(event["own"], event["links"], event["carried"], event["references"], tags)
        relationships = [{"objectId": object_id, "qualifier": qualifier}
                         for object_id, qualifier in dict.fromkeys(links)]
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


def _referred(processes, rows, message_events):
    """(process, object id) of every case's object some event refers to: its own, or one a message event links."""
    referred = set()
    for process, row in rows:
        settings = processes.get(process)
        if settings is not None and settings.object_type is not None:
            referred.add((process, f"{settings.object_type}-{row['case_id']}"))
    for event in message_events:
        referred.add((event.process, event.object_id))
        referred.update(end for end, *_ in event.links)
    return referred


def _written(case_object, listed):
    """The values of a case's object the output writes: the listed attributes, without a start no message wrote,
    and of one attribute's values at one moment only the last (aggregate writes a total per message). None is
    written only as a clearing, when the last value written for the attribute wasn't None."""
    only_started = set(case_object.only_started)
    values = []
    for name, value, time in case_object.attributes:
        if name in only_started:  # its first value is the one it was created with
            only_started.discard(name)
        elif name in listed:
            values.append((name, value, time))
    last = {(name, time): place for place, (name, _, time) in enumerate(values)}
    written, shown = [], {}  # attribute -> whether the file shows a value for it
    for place, (name, value, time) in enumerate(values):
        if last[(name, time)] == place and (value is not None or shown.get(name)):
            written.append((name, value, time))
            shown[name] = value is not None
    return written


def _settings(processes, process):
    settings = processes.get(process)
    return settings if isinstance(settings, OcelProcess) else OcelProcess(settings)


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
