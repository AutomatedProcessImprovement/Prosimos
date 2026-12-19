"""Object creation at the clock time of a watched task or event."""
import hashlib
import json
import dataclasses
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict

import numpy as np

from prosimos.case_attributes import CaseAttribute
from prosimos.messaging.engine.object_ids import object_id_key, permute_object_block
from prosimos.messaging.engine.values import aggregate_of
from prosimos.messaging.parser.common import is_number, is_whole_number
from prosimos.messaging.parser.objects import (AttributeQuantity, BetweenQuantity, ComputedAttribute, CopiedAttribute,
                                               ListQuantity, PickedAttribute, WeightedQuantity)
from prosimos.warning_logger import warning_logger


@dataclass(frozen=True)
class CreatedObject:
    object_type: str
    id: str
    case_id: int
    element_id: str
    created_at: datetime
    # attribute name -> its value, set at creation: the list entry under the as name, drawn, copied and picked
    # values, those 'with' brings, and those computed with of
    attributes: Dict[str, Any] = field(default_factory=dict, hash=False)
    entry: Any = field(default=None, hash=False)  # the list entry the object was created from, else None


@dataclass(frozen=True)
class ObjectJoin:
    """An object joining a case: created at the element, received there in a message, or picked by a reference at
    the case's start event."""

    case_id: int
    object_type: str
    id: str
    element_id: str
    at: datetime
    how: str  # "created", "received" or "picked"


class ObjectCreation:
    object_type_names = ()
    _object_catalogues = {}  # catalogue name -> (its ids, attribute -> values with at(id, when))
    single_type_names = frozenset()  # the types a case holds at most one of, as a plain id
    _reference_picks = ()  # (catalogue, as name or None) of each reference that picks, in order
    _drawn_pick_types = frozenset()  # the catalogues a reference without an as name picks into directly

    def configure_objects(self, types, seed, process, process_number, id_key):
        self.object_type_names = tuple(obj.name for obj in types)
        self.single_type_names = frozenset(obj.name for obj in types if obj.single)
        self._objects_process = process
        self.created_objects = {}
        self.object_joins = []  # every object joining a case, created or received, in order
        self._warned_receipts = set()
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

    def create_objects_at(self, case_id, element_id, due):
        """Creates the objects of every type the element creates, then computes their 'of' values, so that they see
        the objects created here too."""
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
                self.created_objects[object_id] = CreatedObject(obj.name, object_id, case_id, element_id, due,
                                                                attributes, entry)
                ids.append(object_id)
            if ids:
                values[obj.name] = ids[0] if obj.single else values[obj.name] + ids
            self.object_joins.extend(ObjectJoin(case_id, obj.name, object_id, element_id, due, "created")
                                     for object_id in ids)
            created.extend((obj, object_id) for object_id in ids)
        for obj, object_id in created:
            if any(isinstance(source, ComputedAttribute) for _, source in obj.attributes):
                self._compute_of(obj, object_id, case_id, element_id)

    def _receive_objects(self, point, message_values, case_id, case_values, element_id, now):
        """The objects a claimed message names in the entry's objects join the case at now: each value named like a
        type is an id, or a list of ids, of objects of that type. An object the case already holds is ignored, so it
        joins once; a single type holds one, and another stops the run. A message without the value: nothing joins,
        one warning per entry and type."""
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

    def receive_reference_picks(self, picks):
        """Takes, once, when the engine is built, (catalogue, as name or None) of each reference that picks, in
        order. Prosimos draws a reference's picks into its as name, else into the case attribute named after its
        catalogue."""
        self._reference_picks = tuple(picks)
        self._drawn_pick_types = frozenset(catalogue for catalogue, as_name in self._reference_picks if as_name is None)

    def _join_picked(self, case_id, case_values, element_id, when):
        """The objects the case's references picked join it at its start, once their 'with' values are worked out
        from each reference's own picks: in reference order, into the catalogue type's list, or as a single type's
        plain id. An as name keeps the reference's own picks in the same shape."""
        # the case's joins so far, at passes of its start or a message start, are the latest ones
        already = defaultdict(list)
        for join in reversed(self.object_joins):
            if join.case_id != case_id:
                break
            already[join.object_type].insert(0, join.id)
        picked = []
        for catalogue, as_name in self._reference_picks:
            value = case_values.get(as_name or catalogue)
            # without an as name, next to what it drew are the ids a message start received, held already
            ids = [] if value is None else list(value) if isinstance(value, (list, tuple)) else [value]
            picked.append((catalogue, as_name, ids))
        for catalogue in dict.fromkeys(catalogue for catalogue, _ in self._reference_picks):
            held = already[catalogue]
            case_values[catalogue] = (held[0] if held else None) if catalogue in self.single_type_names else held
        for catalogue, as_name, ids in picked:
            if as_name is not None:
                case_values[as_name] = (ids[0] if ids else None) if catalogue in self.single_type_names else ids
            self._join_objects(case_id, case_values, catalogue, ids, element_id, when, "picked")

    def _join_objects(self, case_id, case_values, object_type, ids, element_id, when, how):
        """ids join the case at when, received or picked: appended to the type's list, or as a single type's plain
        id. An object the case already holds is ignored, so it joins once; another one of a single type stops the
        run."""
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
                self.object_joins.append(ObjectJoin(case_id, object_type, object_id, element_id, when, how))
            return
        held = case_values.get(object_type)
        held = [] if held is None else list(held) if isinstance(held, (list, tuple)) else [held]
        for object_id in ids:
            if object_id not in held:
                held.append(object_id)
                self.object_joins.append(ObjectJoin(case_id, object_type, object_id, element_id, when, how))
        case_values[object_type] = held

    def _compute_of(self, obj, object_id, case_id, element_id):
        """The object's 'of' values, over the objects of each type the case holds now, among the values it has, in
        the order its type declares its attributes ('with' values after their source); an object without the
        attribute, or for sum, min and max without a number, is skipped. A min or max over nothing and without initial
        leaves the attribute unset, with one warning per type and attribute."""
        row = self.created_objects[object_id]
        held = self.sim_setup.bpmn_graph.all_attributes[case_id]
        attributes = {}
        if isinstance(obj.quantity, ListQuantity):
            attributes[obj.quantity.as_name] = row.entry
        for name, source in obj.attributes:
            if not isinstance(source, ComputedAttribute):
                for kept in (name, *(target for target, _ in getattr(source, "with_attributes", ()))):
                    if kept in row.attributes:
                        attributes[kept] = row.attributes[kept]
                continue
            ids = held.get(source.of)
            ids = [] if ids is None else [ids] if isinstance(ids, str) else ids
            found = [self.created_objects[each].attributes[source.attribute] for each in ids
                     if each in self.created_objects and source.attribute in self.created_objects[each].attributes]
            if source.function != "count":
                found = [value for value in found if is_number(value)]
            if found or source.function in ("sum", "count") or source.initial is not None:
                attributes[name] = aggregate_of(source.function, found, source.initial)
            elif (obj.name, name) not in self._warned_computed:
                self._warned_computed.add((obj.name, name))
                warning_logger.add_warning(f"case {case_id} at {element_id}: no {source.of} with a number "
                                           f"{source.attribute} to take the {source.function} of; the {obj.name}'s "
                                           f"{name} is left unset")
        attributes.update((name, value) for name, value in row.attributes.items() if name not in attributes)
        self.created_objects[object_id] = dataclasses.replace(row, attributes=attributes)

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
