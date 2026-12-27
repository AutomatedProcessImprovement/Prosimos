"""
One process's own OCEL file, written on its organization's side from its engine's own records only
(docs/orchestrator.md, "Output").
"""
from typing import Dict, List

from prosimos.multiprocess.ocel.writer import OcelProcess, message_events, object_links, write_ocel
from prosimos.multiprocess.orchestrator.protocol import CreatedObject, EngineReport


def write_process_ocel(path, process: str, report: EngineReport, message_types: Dict[str, str],
                       received_objects: List[CreatedObject]):
    """Writes the process's OCEL file from its engine's final report, as the combined file writes the process: its
    task and message events, the objects its cases held, and its o2o links. message_types: message id -> type, of
    every message it sent or took; received_objects: the objects its cases received that it neither created nor may
    look up in a catalogue, each with the values it received, so a catalogue object among them is one it may not look
    up, and has the values it received."""
    received = {obj.id: obj for obj in received_objects}
    catalogue_objects = [(obj.object_type, obj.id, received[obj.id].attributes if obj.id in received
                          else obj.attributes) for obj in report.catalogue_objects]
    listed = {object_id for _, object_id, _ in catalogue_objects}
    others = [*report.created_objects, *(obj for obj in received_objects if obj.id not in listed)]
    ends = [*((process, end, "sent", message_types[end.message_id], end.message_id) for end in report.published),
            *((process, end, "received", message_types[end.message_id], end.message_id) for end in report.claimed)]
    write_ocel(path, {process: OcelProcess.of(report)},
               [(process, dict(zip(report.log_columns, row))) for row in report.log_rows],
               {process: report.logged_elements}, message_events(ends), object_links(report.o2o_links),
               catalogue_objects, others)
