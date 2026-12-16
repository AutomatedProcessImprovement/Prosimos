"""Reads a process's object types and checks their creators against its BPMN model."""
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from prosimos.control_flow_manager import TASK_TAGS
from prosimos.messaging.parser.common import RESERVED_LIST_NAMES, check_keys, fail, is_number, is_whole_number
from prosimos.messaging.parser.reading import BPMN_NS


@dataclass(frozen=True)
class BetweenQuantity:
    low: int
    high: int


@dataclass(frozen=True)
class AttributeQuantity:
    object_attribute: str


@dataclass(frozen=True)
class WeightedQuantity:
    weights: tuple[tuple[int, float], ...]


@dataclass(frozen=True)
class ListQuantity:
    list_name: str
    as_name: str


@dataclass(frozen=True)
class ObjectTypeSettings:
    name: str
    created_by: str | None = None
    quantity: int | BetweenQuantity | WeightedQuantity | AttributeQuantity | ListQuantity = 1


def parse_objects(objects, bpmn_path, process, object_type=None) -> tuple[ObjectTypeSettings, ...]:
    """Reads the settings for each type declared in a process's objects section."""
    where = f"process {process!r}, objects"
    if object_type is not None:
        fail(f"{where} cannot be combined with object_type {object_type!r}", section="objects")
    if not isinstance(objects, dict):
        fail(f"{where} must be an object mapping type names to settings", section="objects")
    if not objects:
        return ()
    tags = {BPMN_NS + tag for tag in (*TASK_TAGS, "startEvent", "intermediateCatchEvent",
                                      "intermediateThrowEvent", "endEvent")}
    creators = {element.attrib["id"] for element in ET.parse(bpmn_path).iter()
                if element.tag in tags and "id" in element.attrib}
    types = []
    for name, entry in objects.items():
        location = f"{where}[{name!r}]"
        if not isinstance(name, str) or not name.strip():
            fail(f"{location}: type name must be a non-empty string", section="objects")
        if not isinstance(entry, dict):
            fail(f"{location} must be an object", section="objects")
        check_keys(location, entry, {"created_by", "quantity"}, section="objects")
        creator = entry.get("created_by")
        if "created_by" in entry and (not isinstance(creator, str) or creator not in creators):
            fail(f"{location}.created_by: {creator!r} must be the ID of a task, start, intermediate or end event",
                 section="objects")
        quantity = _quantity(entry.get("quantity", 1), f"{location}.quantity")
        types.append(ObjectTypeSettings(name, creator, quantity))
    return tuple(types)


def _quantity(value, where):
    if is_whole_number(value, minimum=0):
        return int(value)
    if not isinstance(value, dict):
        fail(f"{where} must be a non-negative whole number or a quantity object, got {value!r}", section="objects")
    check_keys(where, value, {"between", "weights", "object_attribute", "list", "as"}, section="objects")
    if set(value) == {"between"}:
        bounds = value["between"]
        if not (isinstance(bounds, list) and len(bounds) == 2 and all(is_whole_number(n, 0) for n in bounds)):
            fail(f"{where}.between must be two non-negative whole numbers, got {bounds!r}", section="objects")
        low, high = map(int, bounds)
        if low > high:
            fail(f"{where}.between has low {low} above high {high}", section="objects")
        return BetweenQuantity(low, high)
    if set(value) == {"weights"}:
        return _weighted_quantity(value["weights"], f"{where}.weights")
    if set(value) == {"object_attribute"}:
        return AttributeQuantity(_name(value, "object_attribute", where))
    if "list" in value and "as" not in value:
        fail(f"{where}.list requires 'as'", section="objects")
    if set(value) == {"list", "as"}:
        list_name = _name(value, "list", where)
        as_name = _name(value, "as", where)
        if as_name in RESERVED_LIST_NAMES:
            fail(f"{where}.as: {as_name!r} is reserved", section="objects")
        return ListQuantity(list_name, as_name)
    fail(f"{where} requires exactly one of 'between', 'weights', 'object_attribute' or 'list' with 'as'",
         section="objects")


def _name(value, key, where):
    name = value[key]
    if not isinstance(name, str) or not name.strip():
        fail(f"{where}.{key} must be a non-empty string", section="objects")
    return name


def _weighted_quantity(weights, where):
    if not isinstance(weights, dict):
        fail(f"{where} must map whole-number counts to weights", section="objects")
    entries = []
    for key, weight in weights.items():
        if not (isinstance(key, str) and key.isascii() and key.isdecimal()):
            fail(f"{where}: count {key!r} must be a non-negative whole number", section="objects")
        if not is_number(weight) or not 0 <= weight < float("inf"):
            fail(f"{where}[{key!r}] must be a finite non-negative weight, got {weight!r}", section="objects")
        entries.append((int(key), weight))
    if not any(weight > 0 for _, weight in entries):
        fail(f"{where} requires at least one positive weight", section="objects")
    return WeightedQuantity(tuple(entries))
