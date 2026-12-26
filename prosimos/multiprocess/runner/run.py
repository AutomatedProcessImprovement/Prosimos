"""
A whole configuration's run: each organization's setup, the orchestrator's run, and the output, the merged CSV log,
the combined OCEL file, and the report (docs/orchestrator.md). Starting every organization's setup from one program
is a convenience of the prototype: each organization would set up its own engines, and only the engines would talk to
the orchestrator.
"""
import random
from typing import Dict, List, Optional, Union

from prosimos.multiprocess.ocel.writer import OcelProcess, write_ocel
from prosimos.multiprocess.orchestrator.protocol import SimulationEngine
from prosimos.multiprocess.orchestrator.run_loop import orchestrate
from prosimos.multiprocess.organization.setup import set_up
from prosimos.multiprocess.runner.config import SimulationConfig
from prosimos.multiprocess.runner.output import MergedLog, catalogue_objects, message_events
from prosimos.multiprocess.runner.report import SimulationReport, joined


def run_engines(engines: Dict[str, SimulationEngine], consumer_groups: Optional[Dict[str, List[str]]] = None,
                seed: Optional[int] = None,
                load_balancing: Optional[Dict[str, Dict[str, Union[Dict[str, float], List[str]]]]] = None
                ) -> SimulationReport:
    """Runs built engines on the orchestrator (see orchestrate), and joins what they reported when the run was over
    into its report."""
    return joined(orchestrate(engines, consumer_groups, seed, load_balancing))


def run_multiprocess_simulation(config: SimulationConfig, log_out_path: Optional[str] = None,
                                extra_engines: Optional[Dict[str, SimulationEngine]] = None,
                                ocel_out_path: Optional[str] = None) -> SimulationReport:
    """Simulates the configured processes on one clock (see orchestrate), and writes the merged CSV log and the OCEL
    file to the paths given (docs/orchestrator.md, "Output"). extra_engines: ready-made engines, keyed by process
    name, exactly config.extra_processes; they write no log."""
    extra_engines = dict(extra_engines or {})
    if sorted(extra_engines) != sorted(config.extra_processes):
        raise ValueError(f"extra_engines must be exactly the configuration's extra_processes "
                         f"{sorted(config.extra_processes)}, got {sorted(extra_engines)}")

    merged_log = MergedLog() if log_out_path is not None or ocel_out_path is not None else None

    # each organization builds its own engines from its own settings (set_up); starting them all here is the
    # prototype's convenience
    writers = {}
    if merged_log is not None:
        # the merged log's columns follow the processes in name order, whichever organization is set up first
        writers = {spec.name: merged_log.writer_for(spec.name)
                   for spec in sorted(config.processes, key=lambda spec: spec.name)}
    setups = {organization.name: set_up(organization, config.start_datetime, config.seed,
                                        {spec.name: writers[spec.name] for spec in organization.processes
                                         if spec.name in writers})
              for organization in config.organizations}
    engines: Dict[str, SimulationEngine] = dict(sorted(
        ((name, engine) for setup in setups.values() for name, engine in setup.engines.items()),
        key=lambda named: named[0]))
    engines.update(extra_engines)

    report = run_engines(engines, config.consumer_groups, config.seed, config.load_balancing)
    # the OCEL output needs every organization's catalogue objects
    catalogue = {name: objects for organization in config.organizations
                 for name, objects in setups[organization.name].catalogues.items()}

    if log_out_path is not None:
        merged_log.write(log_out_path)
    if ocel_out_path is not None:
        processes = {}
        for spec in config.processes:
            joined, orders, link_events, qualifiers = report.object_links[spec.name]
            processes[spec.name] = OcelProcess(link_events, tuple(joined), tuple(orders), qualifiers)
        static_objects = catalogue_objects(
            config, catalogue, processes, merged_log.rows, {name: setups[organization.name].timetable
                                                            for organization in config.organizations
                                                            for name in organization.catalogues})
        # an object's o2o links go to its own row, whichever process or catalogue writes it; a link two engines both
        # made is written once
        object_links = {}
        for source, target, qualifier in report.o2o_links:
            links = object_links.setdefault(source, [])
            if (target, qualifier) not in links:
                links.append((target, qualifier))
        write_ocel(ocel_out_path, processes, merged_log.rows, report.logged_elements,
                   message_events(report.message_records, processes), object_links, static_objects,
                   report.created_objects)

    return report
