"""Reads a process's object types and checks their creators against its BPMN model."""
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from prosimos.case_attributes import CaseAttribute
from prosimos.control_flow_manager import TASK_TAGS
from prosimos.exceptions import InvalidCaseAttributeException
from prosimos.messaging.model import AGGREGATE_FUNCTIONS
from prosimos.messaging.parser.common import RESERVED_LIST_NAMES, check_keys, fail, is_number, is_whole_number
from prosimos.messaging.parser.reading import BPMN_NS, MESSAGE_DEFINITION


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
class CopiedAttribute:
    case_attribute: str
    catalogue: str | None = None
    with_attributes: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class PickedAttribute:
    catalogue: str
    how: str | tuple[tuple[str, float], ...]
    with_attributes: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class ComputedAttribute:
    function: str
    attribute: str
    of: str
    initial: int | float | None = None


@dataclass(frozen=True)
class ObjectQualifier:
    default: str
    by_activity: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class ObjectLink:
    target_type: str
    qualifier: str
    reverse: bool = False


@dataclass(frozen=True)
class ObjectTypeSettings:
    name: str
    created_by: str | None = None
    quantity: int | BetweenQuantity | WeightedQuantity | AttributeQuantity | ListQuantity = 1
    attributes: tuple[tuple[str, CaseAttribute | CopiedAttribute | PickedAttribute | ComputedAttribute], ...] = ()
    link_events: tuple[str, ...] | None = None
    qualifier: ObjectQualifier | None = None
    o2o: tuple[ObjectLink, ...] = ()
    single: bool = False


def parse_objects(objects, bpmn_path, process, object_type=None, *, messages=None) -> tuple[ObjectTypeSettings, ...]:
    """Reads the settings for each type declared in a process's objects section."""
    where = f"process {process!r}, objects"
    if object_type is not None:
        fail(f"{where} cannot be combined with object_type {object_type!r}", section="objects")
    if not isinstance(objects, dict):
        fail(f"{where} must be an object mapping type names to settings", section="objects")
    if not objects:
        return ()
    task_tags = {BPMN_NS + tag for tag in TASK_TAGS}
    tags = task_tags | {BPMN_NS + tag for tag in ("startEvent", "intermediateCatchEvent",
                                                  "intermediateThrowEvent", "endEvent")}
    elements = {element.attrib["id"]: element for element in ET.parse(bpmn_path).iter()
                if element.tag in tags and "id" in element.attrib}
    tasks = {key for key, element in elements.items() if element.tag in task_tags}
    message_ids = {key for key, element in elements.items() if element.find(MESSAGE_DEFINITION) is not None}
    sections = messages if isinstance(messages, dict) else {}
    configured = {entry["event_id"] for section in ("publish", "consume") for entry in sections.get(section, [])
                  if isinstance(entry, dict) and isinstance(entry.get("event_id"), str)}
    activities = tasks | (message_ids & configured)
    type_keys = {"created_by", "quantity", "attributes", "link_events", "qualifier", "o2o", "single"}
    types = []
    for name, entry in objects.items():
        location = f"{where}[{name!r}]"
        if not isinstance(name, str) or not name.strip():
            fail(f"{location}: type name must be a non-empty string", section="objects")
        if not isinstance(entry, dict):
            fail(f"{location} must be an object", section="objects")
        check_keys(location, entry, type_keys, section="objects")
        creator = entry.get("created_by")
        if "created_by" in entry and (not isinstance(creator, str) or creator not in elements):
            fail(f"{location}.created_by: {creator!r} must be the ID of a task, start, intermediate or end event",
                 section="objects")
        quantity = _quantity(entry.get("quantity", 1), f"{location}.quantity")
        single = entry.get("single", False)
        if not isinstance(single, bool):
            fail(f"{location}.single must be a boolean", section="objects")
        if single and quantity != 1:
            fail(f"{location}.single requires a fixed quantity of 1", section="objects")
        attributes = _attributes(entry.get("attributes", {}), quantity, f"{location}.attributes")
        links = _link_events(entry, location, activities)
        qualifier = _qualifier(entry, location, name, activities)
        o2o = _object_links(entry.get("o2o", {}), f"{location}.o2o")
        types.append(ObjectTypeSettings(name, creator, quantity, attributes, links, qualifier, o2o, single))
    return tuple(types)


def _object_links(value, where):
    if not isinstance(value, dict):
        fail(f"{where} must map target type names to link settings", section="objects")
    links = []
    for target, entry in value.items():
        location = f"{where}[{target!r}]"
        if not isinstance(target, str) or not target.strip():
            fail(f"{location}: target type name must be a non-empty string", section="objects")
        if isinstance(entry, str):
            suggestion = json.dumps({"qualifier": entry})
            fail(f"{location}: write {suggestion} for the link qualifier", section="objects")
        if not isinstance(entry, dict):
            fail(f"{location} must be an object with a 'qualifier'", section="objects")
        check_keys(location, entry, {"qualifier", "reverse"}, section="objects")
        if "qualifier" not in entry:
            fail(f"{location} requires 'qualifier'", section="objects")
        qualifier = _name(entry, "qualifier", location)
        reverse = entry.get("reverse", False)
        if not isinstance(reverse, bool):
            fail(f"{location}.reverse must be a boolean", section="objects")
        links.append(ObjectLink(target, qualifier, reverse))
    return tuple(links)


def _check_activity(activity, where, activities):
    if not isinstance(activity, str) or activity not in activities:
        fail(f"{where}: {activity!r} must be the ID of a task or a message event with a publish or consume entry",
             section="objects")


def _link_events(entry, where, activities):
    if "link_events" not in entry:
        return None
    links = entry["link_events"]
    where = f"{where}.link_events"
    if not isinstance(links, list):
        fail(f"{where} must be a list of element IDs", section="objects")
    seen = set()
    for activity in links:
        _check_activity(activity, where, activities)
        if activity in seen:
            fail(f"{where}: duplicate element ID {activity!r}", section="objects")
        seen.add(activity)
    return tuple(links)


def _qualifier(entry, where, type_name, activities):
    if "qualifier" not in entry:
        return None
    value = entry["qualifier"]
    if isinstance(value, str):
        return ObjectQualifier(_name(entry, "qualifier", where))
    where = f"{where}.qualifier"
    if not isinstance(value, dict):
        fail(f"{where} must be a non-empty string or an object with 'by_activity'", section="objects")
    check_keys(where, value, {"default", "by_activity"}, section="objects")
    default = _name(value, "default", where) if "default" in value else type_name
    overrides = value.get("by_activity")
    if not isinstance(overrides, dict):
        fail(f"{where}.by_activity must map element IDs to qualifier names", section="objects")
    for activity in overrides:
        _check_activity(activity, f"{where}.by_activity", activities)
        _name(overrides, activity, f"{where}.by_activity")
    return ObjectQualifier(default, tuple(overrides.items()))


def _attributes(attributes, quantity, where):
    if not isinstance(attributes, dict):
        fail(f"{where} must map attribute names to sources", section="objects")
    sources = []
    for name, source in attributes.items():
        location = f"{where}[{name!r}]"
        if not isinstance(name, str) or not name.strip():
            fail(f"{location}: attribute name must be a non-empty string", section="objects")
        if isinstance(quantity, ListQuantity) and name == quantity.as_name:
            fail(f"{location} conflicts with quantity.as: the list entry supplies this attribute", section="objects")
        sources.append((name, _attribute_source(name, source, location)))
    return tuple(sources)


def _attribute_source(name, source, where):
    if isinstance(source, dict):
        if "pick" in source:
            check_keys(where, source, {"pick", "how", "with"}, section="objects")
            return PickedAttribute(_name(source, "pick", where), _how(source.get("how", "uniform"), f"{where}.how"),
                                   _with_attributes(source.get("with", {}), f"{where}.with"))
        if "copy" in source:
            check_keys(where, source, {"copy", "catalogue", "with"}, section="objects")
            case_attribute = _name(source, "copy", where)
            if ("catalogue" in source) != ("with" in source):
                fail(f"{where}: 'catalogue' and 'with' must appear together on a copy", section="objects")
            if "catalogue" in source:
                return CopiedAttribute(case_attribute, _name(source, "catalogue", where),
                                       _with_attributes(source["with"], f"{where}.with"))
            return CopiedAttribute(case_attribute)
        if "of" in source or "initial" in source or AGGREGATE_FUNCTIONS.intersection(source):
            return _computed_attribute(source, where)
        check_keys(where, source, {"type", "values"}, section="objects")
        if set(source) == {"type", "values"}:
            try:
                return CaseAttribute(name, source["type"], source["values"])
            except (InvalidCaseAttributeException, ValueError, TypeError, LookupError, OverflowError) as error:
                fail(f"{where}: {error}", section="objects")
    fail(f"{where} requires 'type' and 'values' for a drawn attribute or a copied, picked or computed source",
         section="objects")


def _computed_attribute(source, where):
    check_keys(where, source, AGGREGATE_FUNCTIONS | {"of", "initial"}, section="objects")
    functions = AGGREGATE_FUNCTIONS.intersection(source)
    if len(functions) != 1:
        fail(f"{where} requires exactly one function from {', '.join(sorted(AGGREGATE_FUNCTIONS))}", section="objects")
    function, = functions
    if "of" not in source:
        fail(f"{where}: {function!r} requires 'of' to name the object type", section="objects")
    initial = source.get("initial")
    if "initial" in source and not is_number(initial):
        fail(f"{where}.initial must be a number, got {initial!r}", section="objects")
    return ComputedAttribute(function, _name(source, function, where), _name(source, "of", where), initial)


def _with_attributes(value, where):
    if not isinstance(value, dict):
        fail(f"{where} must map names to catalogue attribute names", section="objects")
    for name in value:
        if not isinstance(name, str) or not name.strip():
            fail(f"{where}: attribute name must be a non-empty string", section="objects")
        _name(value, name, where)
    return tuple(value.items())


def _how(value, where):
    if value == "uniform":
        return value
    if isinstance(value, dict):
        check_keys(where, value, {"weights"}, section="objects")
    if not isinstance(value, dict) or not isinstance(value.get("weights"), dict):
        fail(f"{where} must be 'uniform' or an object with 'weights' mapping catalogue ids to weights",
             section="objects")
    weights = value["weights"]
    for object_id, weight in weights.items():
        if not isinstance(object_id, str) or not object_id.strip():
            fail(f"{where}.weights: catalogue id must be a non-empty string", section="objects")
        if not is_number(weight) or not 0 <= weight < float("inf"):
            fail(f"{where}.weights[{object_id!r}] must be a finite non-negative weight", section="objects")
    if not any(weights.values()):
        fail(f"{where}.weights requires at least one positive weight", section="objects")
    return tuple(weights.items())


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


def check_published_object_attributes(objects, messages, process):
    """Checks the object IDs and per-type values each publish entry can send."""
    types = {obj.name: obj for obj in objects}
    known = {}
    for obj in objects:
        attributes = set()
        if obj.created_by is not None:
            for name, source in obj.attributes:
                attributes.add(name)
                if isinstance(source, (PickedAttribute, CopiedAttribute)):
                    attributes.update(target for target, _ in source.with_attributes)
            if isinstance(obj.quantity, ListQuantity):
                attributes.add(obj.quantity.as_name)
        known[obj.name] = attributes
    for point in messages.consume:
        for name, attributes in point.object_attributes:
            if name in known:
                known[name].update(attributes)
    for index, point in enumerate(messages.publish):
        for name, attributes in point.object_attributes:
            where = f"process {process!r}, messages.publish[{index}].object_attributes[{name!r}]"
            if name not in types:
                fail(f"{where}: unknown object type")
            # a fan-in message gathers its members' ids, each member sending its own objects
            if name in (source for _, source in point.gathered):
                pass
            elif types[name].single:
                if name not in point.attributes:
                    fail(f"{where}: send the single object's ID in 'attributes'")
            elif point.fan_out_list != name:
                fail(f"{where}: a list type requires fan_out over the same list {name!r}")
            for attribute in attributes:
                if attribute not in known[name]:
                    fail(f"{where}: unknown attribute {attribute!r} for this object type")


def check_held_object_types(objects, consume, process, picked_types, case_attributes, reference_names):
    """Checks where the case gets each type and which names it uses for its own attributes."""
    held = picked_types | {obj.name for obj in objects if obj.created_by is not None}
    names = set(case_attributes) | set(reference_names)
    for point in consume:
        held.update(point.objects)
        names.update(target for target, _ in point.copy)
        names.update(target for target, _ in point.append)
        names.update(target for target, *_ in point.aggregate)
    for obj in objects:
        where = f"process {process!r}, objects[{obj.name!r}]"
        if obj.name in names:
            fail(f"{where}: type name is also a case attribute", section="objects")
        if obj.name not in held:
            fail(f"{where}: the case never creates, receives or picks this type", section="objects")
        for attribute, source in obj.attributes:
            if isinstance(source, ComputedAttribute) and source.of not in held:
                fail(f"{where}.attributes[{attribute!r}].of names type {source.of!r}, which the case never holds",
                     section="objects")
        for link in obj.o2o:
            if link.target_type not in held:
                fail(f"{where}.o2o names target type {link.target_type!r}, which the case never holds",
                     section="objects")
