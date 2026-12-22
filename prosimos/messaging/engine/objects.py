"""Object creation at the clock time of a watched task or event."""
import hashlib
import json
import dataclasses
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Tuple

import numpy as np

from prosimos.case_attributes import CaseAttribute
from prosimos.messaging.engine.object_ids import object_id_key, permute_object_block
from prosimos.messaging.engine.values import aggregate_of
from prosimos.messaging.parser.common import is_number, is_whole_number
from prosimos.messaging.parser.objects import (AttributeQuantity, BetweenQuantity, ComputedAttribute, CopiedAttribute,
                                               ListQuantity, PickedAttribute, WeightedQuantity)
from prosimos.warning_logger import warning_logger


@dataclass(frozen=True)
class KnownObject:
    """An object the engine knows, created or received, with only its own data: which cases it joined, where and
    when, is in object_joins."""

    object_type: str
    id: str
    # (attribute, value, time) as each value was set: for a created object, at its creation (the list entry under the
    # as name, drawn, copied and picked values, those 'with' brings, and those computed with of); for a received one,
    # those its messages brought, each at the claim that brought it, a later one added after the earlier
    attributes: List[Tuple[str, Any, datetime]] = field(default_factory=list, hash=False)
    entry: Any = field(default=None, hash=False)  # the list entry the object was created from, else None

    @property
    def values(self) -> Dict[str, Any]:
        """Each attribute's current value: the latest set."""
        return {name: value for name, value, _ in self.attributes}


@dataclass(frozen=True)
class ObjectJoin:
    """An object joining a case: created at the element, received there in a message, or picked by a reference at
    the case's start event. order places it among the engine's passes, which orders what happens at the same time."""

    case_id: int
    object_type: str
    id: str
    element_id: str
    at: datetime
    how: str  # "created", "received" or "picked"
    order: int = field(default=0, compare=False)


class ObjectCreation:
    tracks_objects = False  # whether the process has an objects section, whose events link the objects they hold
    object_type_names = ()
    _object_catalogues = {}  # catalogue name -> (its ids, attribute -> values with at(id, when))
    single_type_names = frozenset()  # the types a case holds at most one of, as a plain id
    _reference_picks = ()  # (slot, catalogue, as name or None) of each reference that picks, in order
    _catalogue_types = frozenset()  # the organization's catalogues: their types' lists keep every unit

    def configure_objects(self, types, seed, process, process_number, id_key):
        self.object_type_names = tuple(obj.name for obj in types)
        self.single_type_names = frozenset(obj.name for obj in types if obj.single)
        self._objects_process = process
        self.objects = {}  # object id -> its KnownObject
        self.tracks_objects = True
        self.object_joins = []  # every object joining a case, created, received or picked, in order
        self.link_events = {obj.name: obj.link_events for obj in types}  # type -> its link_events, None for all
        # type -> (the qualifier of its event links, element -> the qualifier there instead): the type's name by default
        self.link_qualifiers = {obj.name: (obj.name, {}) if obj.qualifier is None else
                                (obj.qualifier.default, dict(obj.qualifier.by_activity)) for obj in types}
        # the pass order of each log row's event, and of each (case, element, time) a message end or a join is at:
        # an event links the objects joined at its time only if they joined at its pass or before
        self.row_orders = []
        self.pass_orders = {}
        self._rows_at_passes = {}  # (case, task, completion) -> its log row, whose order its pass gives
        self._reference_picks = tuple(getattr(self.sim_setup, "reference_picks", ()))
        self._catalogue_types = frozenset(getattr(self.sim_setup, "catalogue_types", ()))
        self._warned_receipts = set()
        self._o2o = {obj.name: (obj.o2o, obj.quantity) for obj in types if obj.o2o}
        # (source id, target id, qualifier) of each object-to-object link, once, in the order they were made
        self.o2o_links = []
        self._o2o_made = set()
        self._creators = defaultdict(list)
        for obj in types:
            if obj.created_by is not None:
                self._creators[obj.created_by].append(obj)
        self.sim_setup.bpmn_graph.watched_elements.update(self._creators)
        if not 1 <= process_number <= 65535:
            raise ValueError(f"Object creation requires a process number from 1 to 65535, got {process_number}")
        self._process_number = process_number
        self._id_key = id_key if id_key is not None else object_id_key(seed)
        quantity_seed = seed if seed is not None else random.SystemRandom().getrandbits(128)
        self._quantity_rng = random.Random(json.dumps([quantity_seed, process, "quantity"]))
        self._object_counters = Counter()
        self._warned_quantities = set()
        # drawn object attributes draw from Python and NumPy states of their own, like an engine's
        key = json.dumps([quantity_seed, process, "attributes"])
        numpy_seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big")
        self._attribute_states = random.Random(key).getstate(), np.random.RandomState(numpy_seed).get_state()
        self._warned_copies = set()
        self._pick_rng = random.Random(json.dumps([quantity_seed, process, "picks"]))
        self._warned_lookups = set()
        self._warned_computed = set()

    def receive_object_catalogues(self, catalogues):
        """Takes the catalogues the object types use, once, when the engine is built: catalogue name -> (its ids,
        attribute -> its values, whose at(id, when) is an object's value then)."""
        self._object_catalogues = dict(catalogues)

    def create_objects_at(self, case_id, element_id, due, order):
        """Creates the objects of every type the element creates, then computes their 'of' values and makes their o2o
        links, so that they see the objects created here too."""
        joined = len(self.object_joins)
        created = []
        for obj in self._creators.get(element_id, ()):
            values = self.sim_setup.bpmn_graph.all_attributes[case_id]
            if isinstance(obj.quantity, ListQuantity):
                entries = self._list_entries(obj, values, case_id)
                count = len(entries)
            else:
                entries, count = None, self._object_quantity(obj, values, case_id)
            if obj.single and count and values[obj.name] is not None:
                raise ValueError(f"process {self._objects_process!r}, case {case_id}: {element_id} creates a second "
                                 f"{obj.name}, which is single: the case already holds {values[obj.name]}")
            if self._object_counters[obj.name] + count >= 1 << 48:
                raise OverflowError(f"Object counter for type {obj.name!r} would exceed 2^48 - 1")
            ids = []
            for number in range(count):
                object_id = self._next_object_id(obj.name)
                entry = None if entries is None else entries[number]
                attributes = {} if entries is None else {obj.quantity.as_name: entry}
                attributes.update(self._object_attributes(obj, values, case_id, due))
                self.objects[object_id] = KnownObject(obj.name, object_id,
                                                      [(name, value, due) for name, value in attributes.items()], entry)
                ids.append(object_id)
            if ids:
                values[obj.name] = ids[0] if obj.single else values[obj.name] + ids
            self.object_joins.extend(ObjectJoin(case_id, obj.name, object_id, element_id, due, "created", order)
                                     for object_id in ids)
            created.extend((obj, object_id) for object_id in ids)
        for obj, object_id in created:
            if any(isinstance(source, ComputedAttribute) for _, source in obj.attributes):
                self._compute_of(obj, object_id, case_id, element_id, due)
        self._link_joined(self.sim_setup.bpmn_graph.all_attributes[case_id], joined)

    def _receive_objects(self, point, message_values, message_objects, case_id, case_values, element_id, now):
        """The objects a claimed message names in the entry's objects join the case at now: each value named like a
        type is an id, or a list of ids, of objects of that type, which join as _join_objects says. A message without
        the value: nothing joins, one warning per entry and type. Each received object is known from then on, and
        keeps the values the entry's object_attributes names that its group in message_objects has, set at now: a value
        an earlier message brought stays, and the later one is current. A value equal to the current one adds
        nothing. Once all have joined, they make their o2o links."""
        joined = len(self.object_joins)
        kept_attributes = dict(point.object_attributes)
        for name in point.objects:
            value = message_values.get(name)
            if value is None:
                if (point.event_id, point.type, name) not in self._warned_receipts:
                    self._warned_receipts.add((point.event_id, point.type, name))
                    warning_logger.add_warning(f"{point.type} message accepted at {element_id} has no {name}; no "
                                               f"{name} joins case {case_id}")
                continue
            joining = list(value) if isinstance(value, (list, tuple)) else [value]
            self._join_objects(case_id, case_values, name, joining, element_id, now, "received")
            for object_id in joining:
                group = message_objects.get(object_id, {})
                kept = [(attribute, group[attribute], now) for attribute in kept_attributes.get(name, ())
                        if attribute in group]
                row = self.objects.get(object_id)
                if row is not None:
                    current = row.values
                    kept = [(attribute, value, at) for attribute, value, at in kept
                            if attribute not in current or current[attribute] != value]
                if row is None:
                    self.objects[object_id] = KnownObject(name, object_id, kept)
                elif kept:
                    self.objects[object_id] = dataclasses.replace(row, attributes=[*row.attributes, *kept])
        self._link_joined(case_values, joined)

    def _join_picked(self, case_id, case_values, element_id, when):
        """The objects the case's references picked join it at its start, once their 'with' values are worked out
        from each reference's own picks: Prosimos drew each reference's picks into a slot of its own, which they
        leave in reference order for the catalogue type's list, or a single type's plain id. An as name keeps a copy
        of the reference's own picks in the same shape. Once all have joined, they make their o2o links."""
        joined = len(self.object_joins)
        self.pass_orders[case_id, element_id, when] = next(self._pass_order)
        for slot, catalogue, as_name in self._reference_picks:
            value = case_values.pop(slot, None)
            ids = [] if value is None else list(value) if isinstance(value, (list, tuple)) else [value]
            if as_name is not None:
                case_values[as_name] = (ids[0] if ids else None) if catalogue in self.single_type_names else ids
            self._join_objects(case_id, case_values, catalogue, ids, element_id, when, "picked")
        self._link_joined(case_values, joined)

    def _link_joined(self, held, since):
        """The o2o links of the objects that joined the case, whose values are held, from object_joins[since] on: each
        o2o line of an object's type links it to every object of the target type the case holds now, reverse from that
        object to it. An object created from an entry of the target type's list links only to its own entry. A link
        already made isn't made again."""
        for join in self.object_joins[since:]:
            links, quantity = self._o2o.get(join.object_type, ((), None))
            for link in links:
                if join.how == "created" and isinstance(quantity, ListQuantity) and \
                        quantity.list_name == link.target_type:
                    entry = self.objects[join.id].entry
                    targets = [] if entry is None else [entry]
                else:
                    targets = held.get(link.target_type)
                    targets = [] if targets is None else [targets] if isinstance(targets, str) else targets
                for target in dict.fromkeys(targets):
                    made = (target, join.id) if link.reverse else (join.id, target)
                    if target != join.id and (*made, link.qualifier) not in self._o2o_made:
                        self._o2o_made.add((*made, link.qualifier))
                        self.o2o_links.append((*made, link.qualifier))

    def _join_objects(self, case_id, case_values, object_type, ids, element_id, when, how):
        """ids join the case at when, received or picked: appended to the type's list, or as a single type's plain
        id. An object joins once. A catalogue type's list keeps every id, since a repeat is one unit more of the
        object; another type's list ignores an object it holds. Another one of a single type stops the run."""
        order = self.pass_orders[case_id, element_id, when]
        if object_type in self.single_type_names:
            for object_id in ids:
                held = case_values.get(object_type)
                if held == object_id:
                    continue
                if held is not None:
                    raise ValueError(f"process {self._objects_process!r}, case {case_id}: {element_id} "
                                     f"{'receives' if how == 'received' else 'picks'} a second {object_type}, which "
                                     f"is single: the case already holds {held}")
                case_values[object_type] = object_id
                self.object_joins.append(ObjectJoin(case_id, object_type, object_id, element_id, when, how, order))
            return
        held = case_values.get(object_type)
        held = [] if held is None else list(held) if isinstance(held, (list, tuple)) else [held]
        for object_id in ids:
            joining = object_id not in held
            if joining or object_type in self._catalogue_types:
                held.append(object_id)
            if joining:
                self.object_joins.append(ObjectJoin(case_id, object_type, object_id, element_id, when, how, order))
        case_values[object_type] = held

    def _compute_of(self, obj, object_id, case_id, element_id, when):
        """The object's 'of' values, over the current values of the objects of each type the case holds now, among the
        values it has, in the order its type declares its attributes ('with' values after their source), all set at
        when, its creation; an object without the attribute, or for sum, min and max without a number, is skipped. A
        min or max over nothing and without initial leaves the attribute unset, with one warning per type and
        attribute."""
        row = self.objects[object_id]
        current = row.values
        held = self.sim_setup.bpmn_graph.all_attributes[case_id]
        attributes = {}
        if isinstance(obj.quantity, ListQuantity):
            attributes[obj.quantity.as_name] = row.entry
        for name, source in obj.attributes:
            if not isinstance(source, ComputedAttribute):
                for kept in (name, *(target for target, _ in getattr(source, "with_attributes", ()))):
                    if kept in current:
                        attributes[kept] = current[kept]
                continue
            ids = held.get(source.of)
            ids = [] if ids is None else [ids] if isinstance(ids, str) else ids
            found = [self.objects[each].values[source.attribute] for each in ids
                     if each in self.objects and source.attribute in self.objects[each].values]
            if source.function != "count":
                found = [value for value in found if is_number(value)]
            if found or source.function in ("sum", "count") or source.initial is not None:
                attributes[name] = aggregate_of(source.function, found, source.initial)
            elif (obj.name, name) not in self._warned_computed:
                self._warned_computed.add((obj.name, name))
                warning_logger.add_warning(f"case {case_id} at {element_id}: no {source.of} with a number "
                                           f"{source.attribute} to take the {source.function} of; the {obj.name}'s "
                                           f"{name} is left unset")
        attributes.update((name, value) for name, value in current.items() if name not in attributes)
        self.objects[object_id] = dataclasses.replace(row, attributes=[(name, value, when)
                                                                       for name, value in attributes.items()])

    def _object_quantity(self, obj, values, case_id):
        quantity = obj.quantity
        if isinstance(quantity, BetweenQuantity):
            return self._quantity_rng.randint(quantity.low, quantity.high)
        if isinstance(quantity, WeightedQuantity):
            counts, weights = zip(*quantity.weights)
            largest = max(weights)
            return self._quantity_rng.choices(counts, [weight / largest for weight in weights])[0]
        if isinstance(quantity, AttributeQuantity):
            value = values.get(quantity.object_attribute)
            if is_whole_number(value, minimum=0):
                return int(value)
            if obj.name not in self._warned_quantities:
                self._warned_quantities.add(obj.name)
                warning_logger.add_warning(f"case {case_id} at {obj.created_by}: {quantity.object_attribute} is "
                                           f"{value!r}, expected a non-negative whole number; creates no {obj.name}")
            return 0
        return quantity

    def _object_attributes(self, obj, values, case_id, when):
        """One object's drawn, copied and picked values, in the order its type declares them, with the catalogue
        values 'with' brings as valid at when. A copy of a case attribute without a value leaves the object's
        attribute unset, and a copied id its catalogue doesn't have leaves the 'with' values unset, each with one
        warning per type and attribute."""
        attributes = {}
        for name, source in obj.attributes:
            if isinstance(source, CaseAttribute):
                attributes[name] = self._draw(source)
            elif isinstance(source, PickedAttribute):
                ids, catalogue_values = self._object_catalogues[source.catalogue]
                if source.how == "uniform":
                    object_id = self._pick_rng.choice(ids)
                else:
                    weights = dict(source.how)
                    object_id = self._pick_rng.choices(ids, [weights.get(each, 0) for each in ids])[0]
                attributes[name] = object_id
                attributes.update((target, catalogue_values[attribute].at(object_id, when))
                                  for target, attribute in source.with_attributes)
            elif isinstance(source, CopiedAttribute):
                value = values.get(source.case_attribute)
                if value is None:
                    if (obj.name, name) not in self._warned_copies:
                        self._warned_copies.add((obj.name, name))
                        warning_logger.add_warning(f"case {case_id} at {obj.created_by}: {source.case_attribute} has "
                                                   f"no value to copy; the {obj.name}'s {name} is left unset")
                    continue
                attributes[name] = value
                if source.catalogue is not None:
                    attributes.update(self._looked_up(obj, name, source, value, case_id, when))
        return attributes

    def _looked_up(self, obj, name, source, value, case_id, when):
        """The values 'with' brings from the catalogue object a copied id names, as valid at when; none, with one
        warning per type and attribute, if the catalogue has no such id."""
        ids, catalogue_values = self._object_catalogues[source.catalogue]
        if isinstance(value, str) and value in ids:
            return {target: catalogue_values[attribute].at(value, when) for target, attribute in source.with_attributes}
        if (obj.name, name) not in self._warned_lookups:
            self._warned_lookups.add((obj.name, name))
            unset = ", ".join(target for target, _ in source.with_attributes)
            warning_logger.add_warning(f"case {case_id} at {obj.created_by}: {source.case_attribute} is {value!r}, "
                                       f"which is not in catalogue {source.catalogue}; the {obj.name}'s {unset} "
                                       f"are left unset")
        return {}

    def _draw(self, attribute):
        """A value drawn from the object attributes' own states, put into the global generators for the draw only,
        so the engine's and the caller's draws stay as they are."""
        caller = random.getstate(), np.random.get_state()
        random.setstate(self._attribute_states[0])
        np.random.set_state(self._attribute_states[1])
        try:
            return attribute.get_next_value()
        finally:
            self._attribute_states = random.getstate(), np.random.get_state()
            random.setstate(caller[0])
            np.random.set_state(caller[1])

    def _list_entries(self, obj, values, case_id):
        """The entries of the list a list quantity names, read from the case now; none, with one warning per type,
        if the attribute is missing or isn't a list."""
        entries = values.get(obj.quantity.list_name)
        if isinstance(entries, (list, tuple)):
            return list(entries)
        if obj.name not in self._warned_quantities:
            self._warned_quantities.add(obj.name)
            warning_logger.add_warning(f"case {case_id} at {obj.created_by}: {obj.quantity.list_name} is "
                                       f"{entries!r}, expected a list; creates no {obj.name}")
        return []

    def _next_object_id(self, name):
        self._object_counters[name] += 1
        block = (self._process_number << 48) | self._object_counters[name]
        return f"{name}-{permute_object_block(block, self._id_key):016x}"
