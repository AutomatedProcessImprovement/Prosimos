"""
A CSV per process: each organization's side writes its processes' own logs into a folder, from its engines' own rows;
the runner only passes the folder on.
"""
import builtins
import csv
import inspect
import io
from collections import Counter
from pathlib import Path

import pytest

from prosimos.multiprocess.organization.setup import set_up
from prosimos.multiprocess.runner.config import SimulationConfig
from prosimos.multiprocess.runner.run import run_multiprocess_simulation

ROUTING = "testing_scripts/assets/order_routing/simulation.json"
PROCESSES = ["Billing", "Sales", "TallinnWarehouse", "TartuWarehouse"]


def _read(path):
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.reader(file))


def _opened(monkeypatch):
    """Records (path, mode, module of the caller) of every file opened from now on."""
    calls, real_open = [], builtins.open

    def recording_open(file, mode="r", *args, **kwargs):
        calls.append((str(file), mode, inspect.currentframe().f_back.f_globals.get("__name__")))
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", recording_open)
    return calls


@pytest.fixture(scope="module")
def routing_run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("routing")
    report = run_multiprocess_simulation(SimulationConfig.from_json(ROUTING), str(folder / "merged.csv"),
                                         process_log_folder=str(folder / "logs" / "per process"))
    return report, folder


def test_each_file_holds_its_process_s_own_log_in_the_engine_s_order(routing_run):
    report, folder = routing_run
    logs = folder / "logs" / "per process"

    assert sorted(path.name for path in logs.iterdir()) == sorted(f"{name}{ending}" for name in PROCESSES
                                                                  for ending in (".csv", ".ocel.json"))
    for name in PROCESSES:
        engine_report = report.engine_reports[name]
        expected = io.StringIO()
        csv.writer(expected).writerows([engine_report.log_columns, *engine_report.log_rows])
        with open(logs / f"{name}.csv", newline="", encoding="utf-8") as file:
            assert file.read() == expected.getvalue()
        assert engine_report.log_rows and "process" not in engine_report.log_columns
    # Sales logs its case's city; the other processes don't have the column
    assert {name: _read(logs / f"{name}.csv")[0][-1] for name in PROCESSES} == {
        "Billing": "resource", "Sales": "city", "TallinnWarehouse": "resource", "TartuWarehouse": "resource"}


def test_together_the_files_hold_exactly_the_merged_log_s_rows(routing_run):
    _, folder = routing_run
    header, *merged = _read(folder / "merged.csv")

    from_files = Counter()
    for name in PROCESSES:
        columns, *rows = _read(folder / "logs" / "per process" / f"{name}.csv")
        from_files.update((name, *(dict(zip(columns, row)).get(column, "") for column in header[1:])) for row in rows)
    assert from_files == Counter(tuple(row) for row in merged)
    assert len(merged) == sum(from_files.values()) > 0


def test_only_the_organizations_side_opens_the_files_and_the_runner_never_does(monkeypatch, tmp_path):
    opened = _opened(monkeypatch)
    run_multiprocess_simulation(SimulationConfig.from_json(ROUTING), str(tmp_path / "merged.csv"),
                                ocel_out_path=str(tmp_path / "ocel.json"), process_log_folder=str(tmp_path / "logs"))

    process_logs = [(Path(path).name, mode, module) for path, mode, module in opened
                    if Path(path).parent == tmp_path / "logs"]
    # an engine opens its CSV, and the OCEL writer it calls its OCEL file
    assert sorted(process_logs) == sorted([*((f"{name}.csv", "w", "prosimos.multiprocess.organization.prosimos_engine")
                                             for name in PROCESSES),
                                           *((f"{name}.ocel.json", "w", "prosimos.multiprocess.ocel.writer")
                                             for name in PROCESSES)])
    runner = [(path, mode) for path, mode, module in opened if module.startswith("prosimos.multiprocess.runner")]
    assert not [path for path, _ in runner if Path(path).parent == tmp_path / "logs"]
    assert [Path(path).name for path, mode in runner if "w" in mode] == ["merged.csv"]


def test_without_a_folder_no_file_is_written(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    opened = _opened(monkeypatch)

    run_multiprocess_simulation(SimulationConfig.from_json(f"{Path(__file__).parents[3]}/{ROUTING}"))

    assert [path for path, mode, _ in opened if "w" in mode] == []
    assert list(tmp_path.iterdir()) == []


def test_a_setup_writes_only_its_own_processes_logs(tmp_path):
    config = SimulationConfig.from_json(ROUTING)
    _, partner = config.organizations

    engines = set_up(partner, config.start_datetime, 1, tmp_path / "partner")
    for engine in engines.values():
        engine.finish()

    assert sorted(path.name for path in (tmp_path / "partner").iterdir()) == ["TallinnWarehouse.csv",
                                                                              "TallinnWarehouse.ocel.json"]


def test_a_row_logged_after_the_last_step_is_in_the_file_and_the_final_report(tmp_path):
    config = SimulationConfig.from_json(ROUTING)
    shop, _ = config.organizations
    engine = set_up(shop, config.start_datetime, 1, tmp_path)["Billing"]
    engine.step()
    # Prosimos buffers rows until a step ends; one logged now waits for finish()
    late = ["0", "Late", "2024-01-01 09:00:00+00:00", "2024-01-01 09:00:00+00:00", "2024-01-01 09:00:00+00:00",
            "Clerk"]
    engine._env.log_writer.add_csv_row(late)
    # the row reaches only the log, none of the engine's other records, so its OCEL file couldn't place it
    engine._ocel_path = None

    report = engine.finish()

    assert report.log_rows[-1] == late and _read(tmp_path / "Billing.csv")[-1] == late

