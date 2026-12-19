"""Object creation at the clock time of a watched task or event."""
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime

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


class ObjectCreation:
    object_type_names = ()

    def configure_objects(self, types, seed, process, process_number, id_key):
        self.object_type_names = tuple(obj.name for obj in types)
        self.created_objects = {}
        self._creators = defaultdict(list)
        for obj in types:
            if obj.created_by is not None and not isinstance(obj.quantity, ListQuantity):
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
            count = self._object_quantity(obj, values, case_id)
            if self._object_counters[obj.name] + count >= 1 << 48:
                raise OverflowError(f"Object counter for type {obj.name!r} would exceed 2^48 - 1")
            ids = []
            for _ in range(count):
                object_id = self._next_object_id(obj.name)
                self.created_objects[object_id] = CreatedObject(obj.name, object_id, case_id, element_id, due)
                ids.append(object_id)
            if ids:
                values[obj.name] = values[obj.name] + ids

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

    def _next_object_id(self, name):
        self._object_counters[name] += 1
        block = (self._process_number << 48) | self._object_counters[name]
        return f"{name}-{permute_object_block(block, self._id_key):016x}"
