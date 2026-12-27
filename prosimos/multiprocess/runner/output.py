"""The run's output: the merged log and the links of the OCEL file (docs/orchestrator.md, "Output")."""
import csv
from datetime import datetime
from typing import Dict, List

from prosimos.multiprocess.ocel.writer import MessageEvent, OcelProcess
from prosimos.multiprocess.orchestrator.protocol import EngineReport, MessageRecord


class MergedLog:
    """Collects every process's log, as its engine reported it when the run was over, and writes them to one CSV,
    sorted by start time, process name first. The header is the union of the processes' columns; a process leaves the
    others blank."""

    def __init__(self):
        self._process_columns = {}
        self._rows = []

    def add(self, process_name, columns, rows):
        """The process's log: its columns, and its rows in the order its engine wrote them."""
        self._process_columns[process_name] = list(columns)
        self._rows.extend((process_name, dict(zip(columns, row))) for row in rows)

    @property
    def rows(self):
        """(process, {column: value}) for every row, each process's in the order its engine wrote them."""
        return list(self._rows)

    def write(self, path):
        # the header's columns follow the processes in name order, whichever asked for its writer first
        columns = []
        for _, process_columns in sorted(self._process_columns.items()):
            columns.extend(c for c in process_columns if c not in columns)

        # a process's rows come in execution order, not start-time order; the stable sort keeps that order in ties
        rows = sorted(self._rows, key=lambda row: (_as_datetime(row[1]["start_time"]), row[0]))

        with open(path, mode="w", newline="", encoding="utf-8") as log_file:
            writer = csv.writer(log_file)
            writer.writerow(["process", *columns])
            for process_name, values in rows:
                writer.writerow([process_name, *(values.get(c, "") for c in columns)])


def _as_datetime(value):
    # timestamps come as datetimes, or as strings when they have no fractional seconds (see verify_miliseconds)
    return value if isinstance(value, datetime) else datetime.fromisoformat(value)


def message_events(records: List[MessageRecord], processes: Dict[str, OcelProcess]) -> List[MessageEvent]:
    """The OCEL events of the configured processes' message ends: one per case, element and moment, e.g. one for all
    the messages of a fan-out, or for those a collect took at once."""
    events = {}  # (process, case, element id, moment) -> its event, in the order of their first message
    for record in records:  # in the order the messages were published
        # an element either sends (a throw or end event) or receives (a catch or start event), never both
        for message, ends in (("sent", record.publishers), ("received", record.claimers)):
            for end in ends:
                if end.at is not None and end.process in processes:
                    event = events.setdefault((end.process, end.case_id, end.element_id, end.at), MessageEvent(
                        end.process, end.case_id, end.element_id, end.activity, end.at, end.order, message))
                    event.message_types.append(record.type)
                    event.message_ids.append(record.message_id)
    return list(events.values())


def held_catalogue_objects(reports: List[List[EngineReport]]):
    """The catalogue objects to write, as (catalogue name, id, [(attribute, value, time)]): those the engines report
    their cases held, given each organization's engines' reports in a list of their own. They are in the
    organizations' order, and in each organization's in the order its engines' reports, in the list, first name them;
    an object several engines held has the values of the one that reports the most of them: up to the latest time,
    and none from an engine whose process may not use the object's catalogue, whatever the order of the reports."""
    written = {}  # (catalogue name, id) -> its values, in the order of their first report
    for organization_reports in reports:
        for engine_report in organization_reports:
            for obj in engine_report.catalogue_objects:
                key = (obj.object_type, obj.id)
                if key not in written or len(obj.attributes) > len(written[key]):
                    written[key] = list(obj.attributes)
    return [(name, object_id, values) for (name, object_id), values in written.items()]
