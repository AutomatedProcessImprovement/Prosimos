"""Picks, the values 'with' brings, and the catalogues' objects as the run starts and ends (docs/catalogue.md)."""
from __future__ import annotations

import dataclasses
import random
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

import numpy as np

from prosimos.case_attributes import CaseAttribute
from prosimos.multiprocess.messaging.engine.values import aggregate_of
from prosimos.multiprocess.messaging.parser.common import is_whole_number
from prosimos.multiprocess.messaging.parser.objects import CopiedAttribute, PickedAttribute
from prosimos.multiprocess.organization.catalogue.model import (CatalogueObject, Computed, QuantityFrom, catalogue_ids,
                                                                 outside_id)
from prosimos.multiprocess.organization.catalogue.timetable import CatalogueValues, Timetable
from prosimos.multiprocess.organization.random_generators import engine_random_states
from prosimos.warning_logger import warning_logger

if TYPE_CHECKING:
    from prosimos.multiprocess.organization.settings import Organization, ProcessSpec


class Pick:
    """A case attribute a reference picks from its catalogue's ids, drawn like Prosimos's CaseAttribute. Its
    generator is its own (seed, process, attribute), so it doesn't change the engine's other draws."""

    def __init__(self, name: str, ids: List[str], weights: Optional[List[float]], seed: Optional[int], process: str,
                 quantity: Union[None, int, QuantityFrom] = None, *, description: Optional[str] = None):
        self.name, self._ids, self._weights, self.quantity = name, ids, weights, quantity
        self._description = description or f"the {name} pick"
        self.last = None  # the id picked for the latest case
        self._drawn_quantity = None  # the value of quantity's attribute drawn for the latest case
        self._warned = False
        self._generator = random.Random()
        self._generator.setstate(engine_random_states(seed, f"pick/{process}/{name}")[0])

    def read_quantity_from(self, attribute):
        """Makes the quantity's attribute, drawn before the picks, tell this pick its value for each case."""
        draw = attribute.get_next_value

        def drawn():
            self._drawn_quantity = draw()
            return self._drawn_quantity

        attribute.get_next_value = drawn

    def get_next_value(self):
        if self.quantity is None:
            self.last = self._generator.choices(self._ids, self._weights)[0]
        else:
            self.last = self._generator.choices(self._ids, self._weights, k=self._how_many())
        return self.last

    def _how_many(self):
        """quantity, or the value its attribute drew for this case; an invalid one picks one, with one warning."""
        if not isinstance(self.quantity, QuantityFrom):
            return int(self.quantity)
        if is_whole_number(self._drawn_quantity, minimum=0):
            return int(self._drawn_quantity)
        if not self._warned:
            self._warned = True
            warning_logger.add_warning(f"{self.quantity.case_attribute} is {self._drawn_quantity!r}, no whole number "
                                       f"of at least 0; {self._description} picks one")
        return 1


class Brought:
    """A value a Pick's objects give the case: an attribute of the picked object, or a function over the picked
    objects. It draws nothing: it reads its pick's last value, from the values before any change, since a planned
    case's attributes are drawn before its arrival time is known; the engine works it out again at creation."""

    def __init__(self, name: str, pick: Pick, values: Dict[str, Any], function: Optional[str] = None,
                 initial: Optional[float] = None, catalogue: str = ""):
        self.name, self._pick, self.values, self.function, self.initial = name, pick, values, function, initial
        self.catalogue = catalogue

    @property
    def source(self) -> str:
        """The attribute whose objects it reads: its pick's."""
        return self._pick.name

    def get_next_value(self):
        if self.function is None:
            return self.values[self._pick.last]
        picked = self._pick.last if isinstance(self._pick.last, list) else [self._pick.last]
        if not picked and self.function in ("min", "max") and self.initial is None:
            return None
        return aggregate_of(self.function, [self.values[object_id] for object_id in picked], self.initial)


def picks_of(spec: ProcessSpec, seed: Optional[int], catalogues: Dict[str, List[CatalogueObject]],
             timetable: Timetable, organization: str) -> List[Pick]:
    """The picks of a process's references, and the values their 'with' brings, as timetable changes them. They
    pick the objects' ids outside the organization (see outside_id); the weights name the short ones."""
    picks = []
    for reference in spec.references:
        objects = catalogues[reference.catalogue]
        ids = [outside_id(organization, reference.catalogue, obj.id) for obj in objects]
        weights = (None if reference.pick == "uniform" else
                   [dict(reference.pick).get(obj.id, 0) for obj in objects])
        description = f"the {reference.catalogue} pick (reference {reference.number + 1} of {spec.name})"
        pick = Pick(reference.picked_into, ids, weights, seed, spec.name, reference.quantity, description=description)
        picks.append(pick)
        for name, source in reference.with_attributes:
            function, attribute, initial = ((source.function, source.source, source.initial)
                                            if isinstance(source, Computed) else (None, source, None))
            picks.append(Brought(name, pick, _values(organization, reference.catalogue, objects, attribute, timetable),
                                 function, initial, reference.catalogue))
    return picks


def _values(organization, catalogue, objects, attribute, timetable) -> CatalogueValues:
    """One attribute of a catalogue's objects, by their ids outside the organization."""
    return CatalogueValues({outside_id(organization, catalogue, obj.id): dict(obj.attributes)[attribute]
                            for obj in objects}, catalogue, attribute, timetable,
                           {outside_id(organization, catalogue, obj.id): obj.id for obj in objects})


def object_catalogues(object_types) -> Dict[str, set]:
    """catalogue name -> the attributes 'with' copies from it, of every catalogue a process's object types pick from
    or look copied ids up in."""
    used = {}
    for object_type in object_types:
        for _, source in object_type.attributes:
            if isinstance(source, PickedAttribute) or (isinstance(source, CopiedAttribute) and source.catalogue):
                used.setdefault(source.catalogue, set()).update(attribute for _, attribute in source.with_attributes)
    return used


def object_catalogue_values(object_types, catalogues: Dict[str, List[CatalogueObject]], timetable: Timetable,
                            organization: str):
    """catalogue name -> (its ids outside the organization, the id outside each of its objects' ids names, attribute ->
    its values as the timetable changes them) of every catalogue a process's object types use (see
    object_catalogues). A value looked up may name an object by either id: the one outside, as picks and other
    processes of the organization give it, or the short one, as the organization's settings give it (a drawn case
    attribute). Another organization's object, received in a message, has another organization's id outside, so it
    never names one of these."""
    return {name: (tuple(outside_id(organization, name, obj.id) for obj in catalogues[name]),
                   {**{obj.id: outside_id(organization, name, obj.id) for obj in catalogues[name]},
                    **{outside_id(organization, name, obj.id): outside_id(organization, name, obj.id)
                       for obj in catalogues[name]}},
                   {attribute: _values(organization, name, catalogues[name], attribute, timetable)
                    for attribute in sorted(attributes)})
            for name, attributes in object_catalogues(object_types).items()}


def with_outside_weights(object_types, organization: str):
    """The object types, with the weights of their picks naming the objects' ids outside the organization, as the
    engine picks them: a process's settings name the short ones."""
    def outside(source):
        if not isinstance(source, PickedAttribute) or source.how == "uniform":
            return source
        return dataclasses.replace(source, how=tuple((outside_id(organization, source.catalogue, object_id), weight)
                                                     for object_id, weight in source.how))

    return tuple(dataclasses.replace(object_type, attributes=tuple((name, outside(source))
                                                                   for name, source in object_type.attributes))
                 for object_type in object_types)


def drawn_catalogues(organization: Organization, seed: Optional[int]) -> Dict[str, List[CatalogueObject]]:
    """An organization's catalogues, name -> their objects as the run starts."""
    return {name: list(entry) if isinstance(entry, list) else _drawn_objects(seed, name, entry.attributes,
                                                                            catalogue_ids(name, entry))
            for name, entry in organization.catalogues.items()}


def _drawn_objects(seed, name, attribute_specs, ids) -> List[CatalogueObject]:
    """The objects with these ids, their attributes drawn from generators seeded from the seed and the catalogue."""
    attributes = [CaseAttribute(attribute["name"], attribute["type"], attribute["values"]) for attribute in attribute_specs]
    python_state, numpy_state = engine_random_states(seed, f"catalogue/{name}")
    shared_python, shared_numpy = random.getstate(), np.random.get_state()
    random.setstate(python_state)
    np.random.set_state(numpy_state)
    try:
        return [CatalogueObject(object_id, tuple((attribute.name, _plain_value(attribute.get_next_value()))
                                                 for attribute in attributes))
                for object_id in ids]
    finally:
        random.setstate(shared_python)
        np.random.set_state(shared_numpy)


def _plain_value(value):
    return value.item() if hasattr(value, "item") else value  # a NumPy number, from a continuous attribute
