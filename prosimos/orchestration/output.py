"""The run's output: the merged log and the links of the OCEL file (docs/orchestrator.md, "Output")."""
import csv
from dataclasses import asdict
from datetime import datetime
from typing import Any, Dict, List, Optional

from prosimos.orchestration.catalogue.model import CatalogueObject, GrowingCatalogue
from prosimos.orchestration.catalogue.timetable import Timetable
from prosimos.orchestration.config import SimulationConfig
from prosimos.orchestration.ocel_writer import MessageEvent, OcelProcess
from prosimos.orchestration.protocol import CaseElement, MessageRecord


class MergedLog:
    """Collects every process's rows and writes them to one CSV, sorted by start time, process name first. The
    header is the union of the processes' columns; a process leaves the others blank."""

    def __init__(self):
        self._process_columns = {}
        self._rows = []

    def writer_for(self, process_name):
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
        columns = []
        for process_columns in self._process_columns.values():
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


def plain(element: CaseElement) -> Dict[str, Any]:
    """The element as the report writes it: the process first, then its other fields, times as ISO strings, without
    its order, which only places its OCEL event among those at the same time."""
    values = asdict(element)
    del values["order"]
    return {"process": values.pop("process"), **values, "at": _iso(element.at), "enabled": _iso(element.enabled)}


def _iso(moment):
    return None if moment is None else moment.isoformat()


def message_events(records: List[MessageRecord], processes: Dict[str, OcelProcess]) -> List[MessageEvent]:
    """The OCEL events of the configured processes' message ends: one per case, element and moment, e.g. one for all
    the messages of a fan-out, or for those a collect took at once."""
    events = {}  # (process, case, element id, moment) -> its event, in the order of their first message
    for record in records:
        for end in [*record.publishers, *record.claimers]:
            if end.at is not None and end.process in processes:
                events.setdefault((end.process, end.object_id, end.element_id, end.at), MessageEvent(
                    end.process, end.object_id, end.element_id, end.activity, end.at, end.enabled, end.order))
    return list(events.values())


def catalogue_objects(config: SimulationConfig, catalogue: Dict[str, List[CatalogueObject]],
                    processes: Dict[str, OcelProcess], objects, rows, warn,
                    timetables: Optional[Dict[str, Timetable]] = None):
    """The catalogue objects to write, as (catalogue name, id, [(attribute, value, time)]): every object of a listed
    catalogue, and those of the others a case took (docs/catalogue.md, "The links"). timetables: catalogue name -> its
    organization's timetable; None: values that never change."""
    ids_of = {name: {obj.id for obj in catalogue_objects} for name, catalogue_objects in catalogue.items()}
    history = {(process, case_object.object_id): case_object.attributes for process, case_object in objects}
    warned, referred = set(), set()
    first_taken = {}  # (catalogue name, id) -> when the first case took it
    # a catalogue object that joined a case of a process with an objects section is written too
    for settings in processes.values():
        for join in settings.joins:
            if join.object_id in ids_of.get(join.object_type, ()):
                key = (join.object_type, join.object_id)
                referred.add(key)
                first_taken[key] = min(join.at, first_taken.get(key, join.at))
    def in_catalogue(reference, value):
        if str(value) in ids_of[reference.catalogue]:
            return True
        if (reference.object_attribute, value) not in warned:
            warned.add((reference.object_attribute, value))
            warn(f"case attribute {reference.object_attribute} has the value {value!r}, which is not in catalogue "
                 f"{reference.catalogue}; no OCEL link is written for it")
        return False

    def values(case, attribute):
        """The ids the attribute of case named, in order and each once."""
        taken = [value for name, value, _ in history.get(case, []) if name == attribute and value is not None]
        return list(dict.fromkeys(entry for value in taken for entry in _entries(value)))

    for reference in config.references:
        for process, case_object in objects:
            if process != reference.process:
                continue
            case = (process, case_object.object_id)
            for value in values(case, reference.object_attribute):
                if in_catalogue(reference, value):
                    referred.add((reference.catalogue, str(value)))
                    taken = min(time for name, taken_value, time in history[case]
                                if name == reference.object_attribute and value in _entries(taken_value))
                    key = (reference.catalogue, str(value))
                    first_taken[key] = min(taken, first_taken.get(key, taken))

    def time_of(name, object_id):
        growing = isinstance(config.catalogue[name], GrowingCatalogue)
        return first_taken[(name, object_id)] if growing else config.start_datetime

    end = max((_as_datetime(row["end_time"]) for _, row in rows), default=config.start_datetime)

    def timed(name, object_id, attributes):
        """An object's attributes, (attribute, value, time): its values when written, then at each change up to the
        end of the run, its last event."""
        time = time_of(name, object_id)
        if timetables is None:
            return [(attribute, value, time) for attribute, value in attributes]
        timetable = timetables[name]
        written = [(attribute, timetable.value(name, attribute, object_id, value, time), time)
                   for attribute, value in attributes]
        changed = [(moment, number, attribute, timetable.value(name, attribute, object_id, value, moment))
                   for number, (attribute, value) in enumerate(attributes)
                   for moment in timetable.changed_at(name, attribute, object_id, time, end)]
        changed.sort(key=lambda found: found[:2])  # in time, and at one moment in the attributes' order
        return written + [(attribute, value, moment) for moment, _, attribute, value in changed]

    static_objects = [(name, obj.id, timed(name, obj.id, obj.attributes))
                      for name, catalogue_objects in catalogue.items() for obj in catalogue_objects
                      if isinstance(config.catalogue[name], list) or (name, obj.id) in referred]
    return static_objects


def _entries(value):
    """The catalogue ids a referenced attribute's value names: a list's entries, or the value itself."""
    return [entry for entry in value if entry is not None] if isinstance(value, (list, tuple)) else [value]
