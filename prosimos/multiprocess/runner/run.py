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
from prosimos.multiprocess.runner.output import MergedLog, held_catalogue_objects, message_events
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
                                ocel_out_path: Optional[str] = None,
                                process_log_folder: Optional[str] = None) -> SimulationReport:
    """Simulates the configured processes on one clock (see orchestrate), and writes the merged CSV log and the OCEL
    file to the paths given (docs/orchestrator.md, "Output"). Each organization's setup reads its own settings and
    returns its engines; the process names, the consumer groups, and load_balancing are checked against those
    engines. During the run only messages and the answers to the orchestrator's calls leave the engines: the merged
    log and the OCEL file's task events come from the logs the engines hand over in their final reports, and its
    catalogue objects are those the engines report their cases held. extra_engines: ready-made engines, keyed by
    process name, exactly config.extra_processes; their logs are left out. process_log_folder: where each
    organization's side writes a CSV per process from its engine's own log; the runner only passes the path on to
    the setups."""
    extra_engines = dict(extra_engines or {})
    if sorted(extra_engines) != sorted(config.extra_processes):
        raise ValueError(f"extra_engines must be exactly the configuration's extra_processes "
                         f"{sorted(config.extra_processes)}, got {sorted(extra_engines)}")

    # each organization builds its own engines from its own settings (set_up), and the runner gets back only the
    # engines; starting them all here is the prototype's convenience
    built = [set_up(organization, config.start_datetime, config.seed, process_log_folder)
             for organization in config.organizations]
    # the organizations' processes, in the organizations' order, each organization's in its own
    processes = [name for engines in built for name in engines]
    names = processes + list(extra_engines)
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"Process names must be unique, repeated: {repeated}")
    engines: Dict[str, SimulationEngine] = dict(sorted(
        ((name, engine) for organization_engines in built for name, engine in organization_engines.items()),
        key=lambda named: named[0]))
    engines.update(extra_engines)

    report = run_engines(engines, config.consumer_groups, config.seed, config.load_balancing)

    merged_log = MergedLog()
    for name in processes:
        merged_log.add(name, report.engine_reports[name].log_columns, report.engine_reports[name].log_rows)
    if log_out_path is not None:
        merged_log.write(log_out_path)
    if ocel_out_path is not None:
        ocel_processes = {}
        for name in processes:
            joined, orders, link_events, qualifiers, start_orders = report.object_links[name]
            ocel_processes[name] = OcelProcess(link_events, tuple(joined), tuple(orders), qualifiers,
                                               tuple(start_orders))
        # an object's o2o links go to its own row, whichever process or catalogue writes it; a link two engines both
        # made is written once
        object_links = {}
        for source, target, qualifier in report.o2o_links:
            links = object_links.setdefault(source, [])
            if (target, qualifier) not in links:
                links.append((target, qualifier))
        write_ocel(ocel_out_path, ocel_processes, merged_log.rows, report.logged_elements,
                   message_events(report.message_records, ocel_processes), object_links,
                   held_catalogue_objects([[report.engine_reports[name] for name in sorted(organization_engines)]
                                           for organization_engines in built]),
                   report.created_objects)

    return report
