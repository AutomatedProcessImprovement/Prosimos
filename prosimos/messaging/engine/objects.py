"""Object creation at the clock time of a watched task or event."""
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict

from prosimos.messaging.engine.object_ids import object_id_key, permute_object_block
from prosimos.messaging.parser.common import is_whole_number
from prosimos.messaging.parser.objects import AttributeQuantity, BetweenQuantity, ListQuantity, WeightedQuantity
from prosimos.warning_logger import warning_logger


@dataclass(frozen=True)
class CreatedObject:
    object_type: str
    id: str
    case_id: int
    element_id: str
    created_at: datetime
    # attribute name -> its value, set at creation: the list entry under the as name
    attributes: Dict[str, Any] = field(default_factory=dict, hash=False)
    entry: Any = field(default=None, hash=False)  # the list entry the object was created from, else None


class ObjectCreation:
    object_type_names = ()
    single_type_names = frozenset()  # the types a case holds at most one of, as a plain id

    def configure_objects(self, types, seed, process, process_number, id_key):
        self.object_type_names = tuple(obj.name for obj in types)
        self.single_type_names = frozenset(obj.name for obj in types if obj.single)
        self._objects_process = process
        self.created_objects = {}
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

    def create_objects_at(self, case_id, element_id, due):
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
                if entries is None:
                    created = CreatedObject(obj.name, object_id, case_id, element_id, due)
                else:
                    entry = entries[number]
                    created = CreatedObject(obj.name, object_id, case_id, element_id, due,
                                            {obj.quantity.as_name: entry}, entry)
                self.created_objects[object_id] = created
                ids.append(object_id)
            if ids:
                values[obj.name] = ids[0] if obj.single else values[obj.name] + ids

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
