"""Reads a process's object types and checks their creators against its BPMN model."""
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from prosimos.control_flow_manager import TASK_TAGS
from prosimos.messaging.parser.common import check_keys, fail
from prosimos.messaging.parser.reading import BPMN_NS


@dataclass(frozen=True)
class ObjectTypeSettings:
    name: str
    created_by: str | None = None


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
        check_keys(location, entry, {"created_by"}, section="objects")
        creator = entry.get("created_by")
        if "created_by" in entry and (not isinstance(creator, str) or creator not in creators):
            fail(f"{location}.created_by: {creator!r} must be the ID of a task, start, intermediate or end event",
                 section="objects")
        types.append(ObjectTypeSettings(name, creator))
    return tuple(types)
