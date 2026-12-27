"""Prosimos as an engine: a Prosimos simulation behind the engine interface (docs/orchestrator.md)."""
import csv
import json
import tempfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from prosimos.multiprocess.messaging.model import ConsumePoint, PublishPoint
from prosimos.multiprocess.messaging.parser.common import fail, unknown_keys
from prosimos.multiprocess.messaging.parser.objects import (check_held_object_types, check_published_object_attributes,
                                                            parse_objects)
from prosimos.multiprocess.ocel.process_file import write_process_ocel
from prosimos.multiprocess.orchestrator.protocol import (CreatedObject, EngineReport, Filter, JoinedObject, Line,
                                                         Message, MessageSide, Quote, QuoteKind, SimulationEngine,
                                                         Slots, StalledCase, Verdict)
from prosimos.multiprocess.organization.catalogue.checks import check_object_catalogues, object_reference_names
from prosimos.multiprocess.organization.catalogue.model import QuantityFrom, outside_id
from prosimos.multiprocess.organization.catalogue.picks import (Brought, Pick, object_catalogue_values,
                                                                object_catalogues, with_outside_weights)
from prosimos.multiprocess.organization.random_generators import engine_random_states, generators
from prosimos.multiprocess.organization.settings import ProcessSpec
from prosimos.simulation_engine import SimBPMEnv
from prosimos.simulation_setup import SimDiffSetup
from prosimos.warning_logger import warning_logger


PROCESS_SETTINGS_KEYS = {"resource_profiles", "resource_calendars", "task_resource_distribution",
                         "arrival_time_distribution", "arrival_time_calendar", "gateway_branching_probabilities",
                         "branch_rules", "event_distribution", "batch_processing", "prioritisation_rules",
                         "case_attributes", "event_attributes", "global_attributes", "gateway_execution_limit",
                         "multitask", "model_type", "granule_size", "messages", "objects"}


def load_process(bpmn_path, json_path, arrivals, start_datetime, picks=(), *, process=None,
                 organization=None, references=None) -> SimDiffSetup:
    """Prosimos's setup of one process from its JSON settings, handed to Prosimos without their objects section in a
    temporary copy. picks: attributes given from outside the settings (see Pick)."""
    with open(json_path) as file:
        settings = json.load(file)
    problem = unknown_keys("top level", settings, PROCESS_SETTINGS_KEYS)
    if problem:
        raise ValueError(f"{json_path}: {problem}")
    # a process without an objects section loads as one with an empty section: its events are written, linking nothing
    objects = ()
    with_objects = "objects" in settings
    process = process or Path(json_path).stem
    if with_objects:
        objects = parse_objects(settings.pop("objects"), bpmn_path, process, messages=settings.get("messages"))
        check_object_catalogues(objects, process, organization)
    with tempfile.TemporaryDirectory() as folder:
        handed = Path(folder) / Path(json_path).name
        handed.write_text(json.dumps(settings))
        setup = SimDiffSetup(bpmn_path, str(handed), False, arrivals, start_datetime, picks, "arrivals",
                             tuple(obj.name for obj in objects), tuple(obj.name for obj in objects if obj.single))
    check_published_object_attributes(objects, setup.messaging, process)
    if references is None:
        processes = organization.processes if organization else ()
        references = next((spec.references for spec in processes if spec.name == process), ())
    if references and not with_objects:
        fail(f"process {process!r} has references but no objects section; a reference's picks join the case's objects "
             f"of its catalogue's type", section="objects")
    if objects:
        picked, reference_names = object_reference_names(objects, process, organization, references)
        case_names = {attribute["name"] for attribute in settings.get("case_attributes", [])}
        check_held_object_types(objects, setup.messaging.consume, process, picked, case_names, reference_names)
    # the engine picks the objects by their ids outside the organization (see outside_id)
    setup.object_types = with_outside_weights(objects, organization.name) if organization else objects
    # (slot, catalogue, as name) of each reference, whose picks join the case at its start; the organization's
    # catalogues are the types whose lists keep every unit
    setup.reference_picks = tuple((reference.picked_into, reference.catalogue, reference.as_name)
                                  for reference in references)
    setup.catalogue_types = frozenset(organization.catalogue_names if organization else ())
    return setup


def _quote(asked):
    """The Quote a message carries, from what the messaging engine says it asks; None for an ordinary message."""
    if asked is None:
        return None
    return Quote(QuoteKind(asked["kind"]), asked["quote_type"], asked["request"],
                 [Line(dict(attributes)) for attributes in asked.get("lines", [])], asked.get("limit"),
                 asked.get("accepted"), asked.get("declined"))


class _KeptLog:
    """Stands in for the csv writer Prosimos writes a process's log to: keeps the header and the rows, for the
    engine's final report, and hands them to writer too, if one was given: the csv writer of its own log file."""

    def __init__(self, writer=None):
        self.writer = writer
        self.columns: List[str] = []
        self.rows: List[list] = []

    def writerow(self, header):
        # Prosimos writes the header first, and only the header, through writerow
        self.columns = list(header)
        if self.writer is not None:
            self.writer.writerow(header)

    def writerows(self, rows):
        self.rows.extend(rows)
        if self.writer is not None:
            self.writer.writerows(rows)


class ProsimosEngine(SimulationEngine):
    """A Prosimos simulation (SimBPMEnv) behind the SimulationEngine interface. Prosimos shares one warning list
    and the global generators between engines, so each call hands it this engine's own: their warnings never mix,
    and one engine's draws don't depend on the others. With a seed, its generators are seeded from the seed and its
    name; without one, from the global generators. The engine keeps its own log and hands it over in its final
    report; log_path: the CSV file it writes its own log to as Prosimos writes a log, during the run and complete by
    the end of finish(); None: no file. ocel_path: the OCEL file it writes its process's own events and objects to
    in finish(), from its own records; None: no file."""

    def __init__(self, spec: ProcessSpec, start_datetime: datetime, seed: Optional[int] = None,
                 picks: Tuple["Pick", ...] = (), *, organization=None,
                 catalogues=None, timetable=None, log_path: Optional[Path] = None, ocel_path: Optional[Path] = None):
        self._spec = spec
        self._start = start_datetime
        # its organization's catalogues as the run starts, and the timetable that changes them, for its final report
        self._catalogues, self._timetable = catalogues or {}, timetable
        self._organization = organization.name if organization else None
        # the catalogues it knows only by name: those its process may not use
        self._hidden_catalogues = organization.hidden_catalogues if organization else ()
        self._warnings: List[str] = []
        # (message, case id, element id, publish entry, when); the orchestrator stamps the message's id later
        self._published: List[Tuple[Message, int, str, PublishPoint, datetime]] = []
        # (message id, case id, element id, consume entry, when, since when the case waited there)
        self._claimed: List[Tuple[str, int, str, ConsumePoint, datetime, datetime]] = []
        # message id -> type, of every message offered to it or reserved in it, for its own OCEL file
        self._message_types: Dict[str, str] = {}
        self._ocel_path = ocel_path
        self._states = engine_random_states(seed, spec.name)  # Python's and NumPy's, see generators
        with self._own_globals():
            # picked attributes join the declared ones: a column of the log, and messages may carry them
            sim_setup = load_process(spec.bpmn_path, spec.json_path, spec.arrivals, start_datetime, picks,
                                     process=spec.name, organization=organization, references=spec.references)
            for pick in picks:
                if isinstance(pick, Pick) and isinstance(pick.quantity, QuantityFrom):
                    pick.read_quantity_from(next(attribute for attribute in sim_setup.case_attributes.attributes
                                              if attribute.name == pick.quantity.case_attribute))
            self._log_file, file_writer = None, None
            if log_path is not None:
                # the csv settings Prosimos writes a single process's log with
                self._log_file = open(log_path, mode="w", newline="", encoding="utf-8")
                file_writer = csv.writer(self._log_file, delimiter=",", quotechar='"', quoting=csv.QUOTE_MINIMAL)
            self._log = _KeptLog(file_writer)
            self._env = SimBPMEnv(sim_setup, None, self._log, process=spec.name, seed=seed)
            # its organization's catalogue values, for the 'with' of its references (see Brought)
            self._env.receive_catalogue_values([(pick.name, pick.source, pick.values, pick.function, pick.initial,
                                                 pick.catalogue) for pick in picks
                                                if isinstance(pick, Brought)])
            # the catalogues its object types pick from or look ids up in, as the run starts, with their changes
            if sim_setup.object_types and object_catalogues(sim_setup.object_types):
                if catalogues is None or timetable is None or organization is None:
                    raise ValueError(f"{spec.name}: its object types use catalogues "
                                     f"{sorted(object_catalogues(sim_setup.object_types))}, so the engine needs its "
                                     f"organization, with its catalogues and timetable")
                self._env.receive_object_catalogues(object_catalogue_values(sim_setup.object_types, catalogues,
                                                                            timetable, organization.name))
        # without a seed, what is set up next (the next engine, a catalogue, a pick) draws from the caller's states
        generators.give_back()

    @contextmanager
    def _own_globals(self):
        """Puts this engine's warning list into Prosimos's shared one for the call, and its generator states into the
        global generators, where they stay until another engine is called (see generators) or this one finishes or
        fails."""
        shared_warnings = warning_logger.warnings_queue
        warning_logger.warnings_queue = self._warnings
        generators.take(self)
        try:
            yield
        except BaseException:
            generators.give_back()
            raise
        finally:
            warning_logger.warnings_queue = shared_warnings

    @property
    def _python_state(self):
        return generators.states_of(self)[0]

    @property
    def _numpy_state(self):
        return generators.states_of(self)[1]

    def subscriptions(self) -> Dict[str, Filter]:
        with self._own_globals():
            return self._env.sim_setup.messaging.subscriptions()

    def next_event_time(self) -> Optional[datetime]:
        # None while only waiting cases are left: nothing to do now, but not finished
        with self._own_globals():
            return self._env.next_event_time()

    def step(self) -> List[Message]:
        with self._own_globals():
            now = self._env.next_event_time()  # the time the orchestrator stamps on what this step publishes
            self._env.step()
            # keep the buffered log rows now, so the kept log and the log file have them after each step
            self._env.log_writer.force_write()
            released = []
            for message_type, attributes, publishers, element_id, point, asked, objects in self._env.outbox:
                message = Message(message_type, attributes, quote=_quote(asked), objects=objects)
                # the orchestrator stamps the id on this same object, so it can be read at the end; a fan-in
                # message has one publish record per member, at its own time
                self._published.extend((message, p_case, element_id, point, when) for p_case, when in publishers)
                released.append(message)
            self._env.outbox.clear()
            return released

    def deliver(self, message: Message, now: datetime) -> Verdict:
        self._message_types[message.id] = message.type
        with self._own_globals():
            verdict = Verdict(self._env.deliver(message.type, message.attributes, message.source, now,
                                                message.objects))
            if verdict is Verdict.CLAIMED:
                self._claimed.extend((message.id, p_case, element_id, point, now, enabled)
                                     for p_case, element_id, point, enabled in self._env.claimed_by)
            return verdict

    def estimate(self, message: Message, now: datetime) -> Slots:
        with self._own_globals():
            return self._env.slots_for(message.quote.quote_type, message.source,
                                       [(line.id, line.attributes) for line in message.quote.lines], now)

    def moved(self, message: Message, now: datetime) -> bool:
        return self._env.has_moved(message.id)

    def reserve(self, message: Message, line_ids: List[str], now: datetime) -> None:
        self._message_types[message.id] = message.type
        with self._own_globals():
            lines = [(line.id, line.attributes) for line in message.quote.lines if line.id in line_ids]
            self._env.open_lines(message.id, message.quote.quote_type, message.source, message.quote.request, lines,
                                 now)

    def release(self, message: Message, line_ids: List[str], now: datetime) -> None:
        with self._own_globals():
            self._env.release_lines(message.id, line_ids, now)

    def finish(self) -> EngineReport:
        with self._own_globals():
            # keep the rows still buffered, so that none written after the last step is lost
            self._env.log_writer.force_write()
            if self._log_file is not None:
                self._log_file.close()
            self._env.warn_unsent_fan_ins()
            stalled = [StalledCase(parked_event.p_case, place, message_types, parked_event.enabled_datetime,
                                   *self._env.collected(parked_event))
                       for parked_event, place, message_types in self._env.stalled_waits()]
            created_objects, catalogue_objects, received_objects = [], [], []
            if self._env.object_type_names:
                for join in self._env.object_joins:
                    if join.how == "created":
                        obj = self._env.objects[join.id]
                        created_objects.append(CreatedObject(obj.object_type, obj.id, list(obj.attributes)))
                catalogue_objects = self._held_catalogue_objects()
                received_objects = self._received_objects(created_objects)
            self._claimed.extend(self._env.line_claims)  # an item that took a line claimed its quote or modify
            published, claimed = self._attached_records()
            logged_elements = [element_id for _, element_id, _, _ in self._env.logged_rows]
        generators.give_back()  # the run is over for this engine: the caller gets its states back
        report = EngineReport(stalled, list(self._warnings), published, claimed, logged_elements,
                              dict(self._env._moved_quotes), log_columns=list(self._log.columns),
                              log_rows=list(self._log.rows), created_objects=created_objects,
                              catalogue_objects=catalogue_objects, **self._object_links())
        if self._ocel_path is not None:
            types = {message.id: message.type for message, *_ in self._published}
            write_process_ocel(self._ocel_path, self._spec.name, report, {**self._message_types, **types},
                               received_objects)
        return report

    def _received_objects(self, created_objects):
        """The objects its cases received that it neither created nor may look up in one of the catalogues it was
        given, in the order they first joined a case, each with the values it received, timed at their claims: every
        other object its cases held, as the objects it picks are of those catalogues."""
        own = {obj.id for obj in created_objects} | {outside_id(self._organization, name, obj.id)
                                                     for name, objects in self._catalogues.items() for obj in objects}
        received = dict.fromkeys(join.id for join in self._env.object_joins if join.id not in own)
        return [CreatedObject(self._env.objects[object_id].object_type, object_id,
                              list(self._env.objects[object_id].attributes)) for object_id in received]

    def _held_catalogue_objects(self):
        """The objects of its organization's catalogues that its cases held, by their ids outside the organization:
        those of the catalogues it was given, in the catalogues' order, with their values from the start of the run to
        its last event; then those of the catalogues it knows only by name, recognized by their ids, in the order they
        first joined a case, without values."""
        held = {(join.object_type, join.id) for join in self._env.object_joins}
        end = max((completed for _, _, _, completed in self._env.logged_rows), default=self._start)
        given = [CreatedObject(name, outside_id(self._organization, name, obj.id),
                               self._timetable.values_over(name, obj.id, obj.attributes, self._start, end)
                               if self._timetable is not None else
                               [(attribute, value, self._start) for attribute, value in obj.attributes])
                 for name, objects in self._catalogues.items() for obj in objects
                 if (name, outside_id(self._organization, name, obj.id)) in held]
        named = dict.fromkeys((join.object_type, join.id) for join in self._env.object_joins
                              if join.object_type in self._hidden_catalogues
                              and join.id.startswith(outside_id(self._organization, join.object_type, "")))
        return given + [CreatedObject(name, object_id, []) for name, object_id in named]

    def _object_links(self):
        """What the OCEL output needs to link each event to the objects its case holds then."""
        env = self._env
        joined = [JoinedObject(join.case_id, join.object_type, join.id, join.element_id, join.at,
                               join.order) for join in env.object_joins]
        return {"joined_objects": joined, "logged_orders": list(env.row_orders),
                "logged_start_orders": list(env.row_start_orders), "link_events": dict(env.link_events),
                "link_qualifiers": dict(env.link_qualifiers), "o2o_links": list(env.o2o_links)}

    def _attached_records(self):
        """The publish and claim records; every end also says when its OCEL event happened, when its case reached the
        element, and its place among the engine's events then (see MessageSide)."""
        env = self._env
        graph = env.sim_setup.bpmn_graph

        def event(element_id, at, enabled):
            return graph.element_info[element_id].name, at, enabled

        def order(p_case, element_id, at):
            return env.pass_orders[p_case, element_id, at]

        published = [MessageSide(p_case, element_id, *event(element_id, when, when),
                                 order(p_case, element_id, when), message_id=message.id)
                     for message, p_case, element_id, _, when in self._published]
        claimed = [MessageSide(p_case, element_id, *event(element_id, when, enabled),
                               order(p_case, element_id, when), message_id=message_id)
                   for message_id, p_case, element_id, _, when, enabled in self._claimed]
        return published, claimed
