"""
The run report: what the orchestrator reports of a run, joined with what each engine reported when the run was over
(docs/orchestrator.md, "Run report").
"""
from collections import defaultdict
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional, Tuple

from prosimos.multiprocess.orchestrator.protocol import (ORCHESTRATOR, CaseElement, CreatedObject, JoinedObject,
                                                         MessageRecord, StalledCase)
from prosimos.multiprocess.orchestrator.run_loop import RunReport


@dataclass
class SimulationReport(RunReport):
    """A run's report: the orchestrator's (RunReport), with its engines' final reports joined in."""

    stalled: List[Tuple[str, StalledCase]] = field(default_factory=list)  # (process, case) from finish()
    engine_warnings: List[Tuple[str, str]] = field(default_factory=list)  # (process, warning) from finish()
    message_records: List[MessageRecord] = field(default_factory=list)  # per message, joined after finish()
    # process -> the element id of each row of its log, in order, from finish(); for the OCEL output only
    logged_elements: Dict[str, List[str]] = field(default_factory=dict)
    created_objects: List[CreatedObject] = field(default_factory=list)
    # process -> what its engine reports to link its events to the objects its cases hold, for a Prosimos engine:
    # (joined objects, the order of each log row's completion, each type's link_events, each type's link qualifiers,
    # the order of each log row's start)
    object_links: Dict[str, Tuple[List[JoinedObject], List[int], Dict[str, Optional[Tuple[str, ...]]],
                                  Dict[str, Tuple[str, Dict[str, str]]], List[int]]] = field(default_factory=dict)
    # (source object id, target object id, qualifier) of each o2o link the engines' objects made
    o2o_links: List[Tuple[str, str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """The whole report as plain lists and dicts, e.g. to save as JSON; messages by id, except in published."""
        def when(time):
            return time.isoformat()

        def seconds(span):
            return None if span is None else span.total_seconds()

        return {
            "executed": [{"time": when(time), "process": process} for time, process in self.executed],
            # objects only when the message has some, so a run without keeps its report as it was
            "published": [{"id": m.id, "type": m.type, "source": m.source, "time": when(m.time),
                           "attributes": m.attributes, **({"objects": m.objects} if m.objects else {})}
                          for m in self.published],
            "copies": [{"message": message_id, "group": group} for message_id, group in self.copies],
            "claims": [{"message": message_id, "process": process, "time": when(time)}
                       for message_id, process, time in self.claims],
            "discards": [{"message": message_id, "process": process, "time": when(time)}
                         for message_id, process, time in self.discards],
            "unclaimed": [{"group": group, "message": message.id} for group, message in self.unclaimed],
            "discarded_counts": [{"type": message_type, "process": process, "count": count}
                                 for (message_type, process), count in self.discarded_counts.items()],
            "stalled": [{"process": process, "case_id": case.case_id, "event_id": case.event_id,
                         "message_types": case.message_types, "waiting_since": when(case.waiting_since),
                         "collected": case.collected, "needed": case.needed}
                        for process, case in self.stalled],
            "warnings": list(self.warnings),
            "engine_warnings": [{"process": process, "warning": warning} for process, warning in self.engine_warnings],
            "message_records": [{"message": record.message_id, "type": record.type,
                                 "publishers": [_plain(publisher) for publisher in record.publishers],
                                 "claimers": [_plain(claimer) for claimer in record.claimers]}
                                for record in self.message_records],
            # only with quotes, so a run without keeps its report as it was
            **({"quotes": [{"type": quote_type, **counts} for quote_type, counts in self.quotes.items()],
                "broken_promises": [{"type": quote_type, "count": broken["count"],
                                     "average_late": seconds(broken["average_late"]),
                                     "most_late": seconds(broken["most_late"]),
                                     "undelivered": broken["undelivered"],
                                     "most_overdue": seconds(broken["most_overdue"])}
                                    for quote_type, broken in self.broken_promises.items()]}
               if self.quotes else {}),
        }


def joined(run: RunReport) -> SimulationReport:
    """The orchestrator's report of a run with its engines' final reports joined in. Two engines reporting that they
    created the same object id stop the run: an engine broke the id rule (docs/orchestrator.md, "Engine
    interface")."""
    report = SimulationReport(**{each.name: getattr(run, each.name) for each in fields(RunReport)})
    publishers, claimers = defaultdict(list), defaultdict(list)
    creators = {}
    for name, engine_report in run.engine_reports.items():
        report.stalled.extend((name, case) for case in engine_report.stalled)
        report.engine_warnings.extend((name, warning) for warning in engine_report.warnings)
        for obj in engine_report.created_objects:
            creator = creators.setdefault(obj.id, name)
            if creator != name:
                raise ValueError(f"Processes {creator!r} and {name!r} both reported creating object {obj.id!r}")
            report.created_objects.append(obj)
        if engine_report.link_events is not None:
            report.object_links[name] = (engine_report.joined_objects, engine_report.logged_orders,
                                         engine_report.link_events, engine_report.link_qualifiers,
                                         engine_report.logged_start_orders)
        report.o2o_links.extend(engine_report.o2o_links)
        report.logged_elements[name] = engine_report.logged_elements
        for side in engine_report.published:
            publishers[side.message_id].append(_case_element(name, side))
        for side in engine_report.claimed:
            claimers[side.message_id].append(_case_element(name, side))
    for message in report.published:  # the replies to quotes
        if message.source == ORCHESTRATOR:
            publishers[message.id].append(CaseElement(None, "", process=ORCHESTRATOR))
    report.message_records = [MessageRecord(message.id, message.type, publishers[message.id], claimers[message.id])
                              for message in report.published]
    return report


def _case_element(process, side):
    """The CaseElement of a MessageSide of the process."""
    return CaseElement(*(getattr(side, each.name) for each in fields(side) if each.name != "message_id"),
                       process=process)


def _plain(element: CaseElement) -> Dict[str, Any]:
    """The element as the report writes it: the process first, then its other fields, times as ISO strings, without
    its order, which only places its OCEL event among those at the same time."""
    values = asdict(element)
    del values["order"]
    return {"process": values.pop("process"), **values, "at": _iso(element.at), "enabled": _iso(element.enabled)}


def _iso(moment):
    return None if moment is None else moment.isoformat()
