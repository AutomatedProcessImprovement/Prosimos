"""The run's output: the merged log and the links of the OCEL file (docs/orchestrator.md, "Output")."""
import csv
from datetime import datetime
from typing import Dict, List

from prosimos.multiprocess.ocel.writer import MessageEvent, OcelProcess
from prosimos.multiprocess.orchestrator.protocol import EngineReport, MessageRecord


class MergedLog:
    """Collects every process's rows and writes them to one CSV, sorted by start time, process name first. The
    header is the union of the processes' columns; a process leaves the others blank."""

    def __init__(self):
        self._process_columns = {}
        self._rows = []

    def writer_for(self, process_name):
        self._process_columns.setdefault(process_name, [])
        return _ProcessLogWriter(self, process_name)

    def _register(self, process_name, header):
        self._process_columns[process_name] = list(header)

    @property
    def rows(self):
        """(process, {column: value}) for every row handed over, in the order they came."""
        return list(self._rows)

    def _add(self, process_name, rows):
        process_columns = self._process_columns[process_name]
        self._rows.extend((process_name, dict(zip(process_columns, row))) for row in rows)

    def write(self, path):
        # the header's columns follow the processes in name order, whichever asked for its writer first
        columns = []
        for _, process_columns in sorted(self._process_columns.items()):
            columns.extend(c for c in process_columns if c not in columns)

        # rows arrive in execution order, not start-time order; the stable sort keeps the execution order of ties
        rows = sorted(self._rows, key=lambda row: (_as_datetime(row[1]["start_time"]), row[0]))

        with open(path, mode="w", newline="", encoding="utf-8") as log_file:
            writer = csv.writer(log_file)
            writer.writerow(["process", *columns])
            for process_name, values in rows:
                writer.writerow([process_name, *(values.get(c, "") for c in columns)])


def _as_datetime(value):
    # timestamps come as datetimes, or as strings when they have no fractional seconds (see verify_miliseconds)
    return value if isinstance(value, datetime) else datetime.fromisoformat(value)


class _ProcessLogWriter:
    """Handed to an engine in place of a csv.writer, routing its rows into the merged log."""

    def __init__(self, merged_log, process_name):
        self._merged_log = merged_log
        self._process_name = process_name
        self._header_seen = False

    def writerow(self, row):
        # the engine's FileManager writes its own header row first, as soon as it is created
        if not self._header_seen:
            self._header_seen = True
            self._merged_log._register(self._process_name, row)
        else:
            self._merged_log._add(self._process_name, [row])

    def writerows(self, rows):
        self._merged_log._add(self._process_name, rows)


def message_events(records: List[MessageRecord], processes: Dict[str, OcelProcess]) -> List[MessageEvent]:
    """The OCEL events of the configured processes' message ends: one per case, element and moment, e.g. one for all
    the messages of a fan-out, or for those a collect took at once."""
    events = {}  # (process, case, element id, moment) -> its event, in the order of their first message
    for record in records:
        for end in [*record.publishers, *record.claimers]:
            if end.at is not None and end.process in processes:
                events.setdefault((end.process, end.case_id, end.element_id, end.at), MessageEvent(
                    end.process, end.case_id, end.element_id, end.activity, end.at, end.enabled, end.order))
    return list(events.values())


def held_catalogue_objects(reports: List[List[EngineReport]]):
    """The catalogue objects to write, as (catalogue name, id, [(attribute, value, time)]): those the engines report
    their cases held, given each organization's engines' reports in a list of their own. They are in the
    organizations' order, and in each organization's in the order its engines' reports, in the list, first name them;
    an object several engines held has the values of the one that reports them up to the latest time."""
    written = {}  # (catalogue name, id) -> its values, in the order of their first report
    for organization_reports in reports:
        for engine_report in organization_reports:
            for obj in engine_report.catalogue_objects:
                key = (obj.object_type, obj.id)
                if key not in written or len(obj.attributes) > len(written[key]):
                    written[key] = list(obj.attributes)
    return [(name, object_id, values) for (name, object_id), values in written.items()]
