import csv
import dataclasses
import json
import os
from datetime import datetime

import pytest
import pytz

from testing_scripts.multiprocess.scripted_engine import ScriptedEngine, scripted_id
from prosimos.multiprocess.runner.config import SimulationConfig
from prosimos.multiprocess.organization.settings import Organization, ProcessSpec
from prosimos.multiprocess.organization.prosimos_engine import ProsimosEngine
from prosimos.multiprocess.orchestrator.protocol import Message, SimulationEngine, Verdict
from prosimos.multiprocess.runner.run import run_multiprocess_simulation
from testing_scripts.multiprocess.orchestrator_settings import (catalogues_of, one_organization, orchestrator_settings,
                                                                processes_of, set_up_organizations, settings_of)
from testing_scripts.test_batching_stats import get_path

START = pytz.utc.localize(datetime(2024, 1, 1, 9, 30))
SEED = 42


def _batch_process(name):
    assets = get_path()
    return ProcessSpec(name, str(assets / "1_task-batch.bpmn"), orchestrator_settings(assets / "1_task-batch.json"), 10)


def _gateway_process(name):
    assets = get_path("gateway_conditions")
    return ProcessSpec(
        name,
        str(assets / "gateway_condition_xor_model.bpmn"),
        orchestrator_settings(assets / "gateway_one_true_condition.json"),
        10,
    )


def _random_arrival_gateway_process(name, tmp_path):
    # the stock gateway config has fixed arrivals, so generating them draws no random
    # numbers; exponential arrivals make the order engines are built in observable
    spec = _gateway_process(name)
    with open(spec.json_path) as f:
        config = json.load(f)
    config["arrival_time_distribution"] = {
        "distribution_name": "expon",
        "distribution_params": [{"value": 30.0}, {"value": 0.0}, {"value": 300.0}],
    }
    json_path = tmp_path / f"{name}.json"
    with open(json_path, "w") as f:
        json.dump(config, f)
    return ProcessSpec(name, spec.bpmn_path, str(json_path), spec.arrivals)


def _read_log(path):
    with open(path, newline="") as f:
        return list(csv.reader(f))


def test_two_different_models_both_produce_events(tmp_path):
    log_path = tmp_path / "merged.csv"
    executed = run_multiprocess_simulation(SimulationConfig(one_organization([_batch_process("batch"), _gateway_process("gateway")]), START, SEED), str(log_path)).executed

    assert {name for _, name in executed} == {"batch", "gateway"}
    header, *rows = _read_log(log_path)
    assert header[0] == "process"
    assert sum(row[0] == "batch" for row in rows) == 10
    assert sum(row[0] == "gateway" for row in rows) == 10


def test_merged_log_is_sorted_by_start_time(tmp_path):
    # with these two models, events are executed in an order where one process's tasks wait
    # for a busy resource while the other carries on, so start times arrive out of order
    assets = get_path()
    log_path = tmp_path / "merged.csv"
    run_multiprocess_simulation(
        SimulationConfig(
            one_organization([
                                 ProcessSpec("stock", str(assets / "stock_replenishment.bpmn"),
                                             orchestrator_settings(assets / "stock_replenishment_logs.json"), 10),
                                 ProcessSpec("timer", str(assets / "timer_with_task.bpmn"), orchestrator_settings(assets / "timer_with_task.json"), 10),
                             ]),
            START, SEED,
        ),
        str(log_path),
    )

    header, *rows = _read_log(log_path)
    start_times = [datetime.fromisoformat(row[header.index("start_time")]) for row in rows]
    assert {row[0] for row in rows} == {"stock", "timer"}
    assert start_times == sorted(start_times)


def test_events_are_executed_in_global_time_order():
    executed = run_multiprocess_simulation(SimulationConfig(one_organization([_batch_process("batch"), _gateway_process("gateway")]), START, SEED)).executed

    times = [event_time for event_time, _ in executed]
    assert times == sorted(times)


def test_ties_are_broken_alphabetically_by_process_name():
    # the same model twice: fixed daily arrivals make both report the same batch times
    executed = run_multiprocess_simulation(SimulationConfig(one_organization([_batch_process("zeta"), _batch_process("alpha")]), START, SEED)).executed

    ties = [(a, b) for a, b in zip(executed, executed[1:]) if a[0] == b[0]]
    assert ties, "expected the two identical processes to tie at least once"
    for (_, first_name), (_, second_name) in ties:
        assert (first_name, second_name) == ("alpha", "zeta")


def test_same_seed_gives_the_same_run_regardless_of_input_order(tmp_path):
    gateway_a = _random_arrival_gateway_process("gateway_a", tmp_path)
    gateway_b = _random_arrival_gateway_process("gateway_b", tmp_path)

    first = run_multiprocess_simulation(SimulationConfig(one_organization([gateway_a, gateway_b]), START, SEED),
                                        str(tmp_path / "first.csv"))
    second = run_multiprocess_simulation(SimulationConfig(one_organization([gateway_b, gateway_a]), START, SEED),
                                         str(tmp_path / "second.csv"))

    assert first == second
    # the gateway logs have no random id column, so they can be compared in full
    assert _read_log(tmp_path / "first.csv") == _read_log(tmp_path / "second.csv")


def test_duplicate_process_names_are_rejected():
    with pytest.raises(ValueError, match=r"Process names must be unique, repeated: \['same'\]"):
        run_multiprocess_simulation(SimulationConfig(one_organization([_batch_process("same"),
                                                                       _gateway_process("same")]), START, SEED))


def test_two_organizations_with_a_process_of_the_same_name_are_rejected():
    # each organization's setup is fine on its own; the runner sees the clash in the engines it gets back
    organizations = [Organization("Shop", [_batch_process("same")]),
                     Organization("Partner", [_gateway_process("same")])]
    with pytest.raises(ValueError, match=r"Process names must be unique, repeated: \['same'\]"):
        run_multiprocess_simulation(SimulationConfig(organizations, START, SEED))


def test_duplicate_organization_names_are_rejected():
    with pytest.raises(ValueError, match=r"Organization names must be unique, repeated: \['Shop'\]"):
        SimulationConfig([Organization("Shop", [_batch_process("batch")]),
                          Organization("Shop", [_gateway_process("gateway")])], START, SEED)


def test_runs_without_a_seed():
    executed = run_multiprocess_simulation(SimulationConfig(one_organization([_batch_process("batch"), _gateway_process("gateway")]), START)).executed

    assert {name for _, name in executed} == {"batch", "gateway"}
    times = [event_time for event_time, _ in executed]
    assert times == sorted(times)


def test_engine_offers_only_the_interface_methods():
    engine = ProsimosEngine(_batch_process("batch"), START)

    assert isinstance(engine, SimulationEngine)
    assert engine.subscriptions() == []
    assert engine.next_event_time() is not None
    assert engine.step() == []
    assert engine.deliver(Message("OrderPlaced"), START) is Verdict.DISCARDED


def _spec(name):
    # checked before anything is built, so the paths don't need to exist
    return ProcessSpec(name, f"{name}.bpmn", f"{name}.json", 1)


def _scripted_run(names, groups=None, engines=None):
    """A run of scripted engines with the given names (or the given engines), and the consumer groups: the
    orchestrator checks the groups against the engines as the run starts."""
    engines = engines or {name: ScriptedEngine(name) for name in names}
    return run_multiprocess_simulation(SimulationConfig([], START, SEED, groups, extra_processes=list(engines)),
                                       extra_engines=engines)


def test_a_process_missing_from_the_groups_is_rejected():
    with pytest.raises(ValueError, match=r"\['Billing'\] are in no group"):
        _scripted_run(["Sales", "Billing"], {"Sales": ["Sales"]})


def test_a_process_listed_in_two_groups_is_rejected():
    with pytest.raises(ValueError, match="listed more than once"):
        _scripted_run(["Sales", "Billing"], {"Sales": ["Sales"], "Billing": ["Billing"], "Everyone": ["Sales"]})


def test_a_group_naming_an_unknown_process_is_rejected():
    with pytest.raises(ValueError, match=r"unknown processes \['Shipping'\]"):
        _scripted_run(["Sales"], {"Sales": ["Sales", "Shipping"]})


def test_every_process_is_in_its_own_group_by_default():
    # both warehouses get a copy of the order: two groups, not one
    sales, tartu, tallinn = ScriptedEngine("Sales"), ScriptedEngine("Tartu"), ScriptedEngine("Tallinn")
    sales.publish_at(START, "OrderPlaced")
    for warehouse in (tartu, tallinn):
        warehouse.consume("OrderPlaced", lambda message, now: Verdict.CLAIMED)

    report = _scripted_run(None, engines={"Sales": sales, "Tartu": tartu, "Tallinn": tallinn})

    assert sorted(group for _, group in report.copies) == ["Tallinn", "Tartu"]


def test_processes_may_share_a_group():
    names = ["Sales", "Billing", "TartuWarehouse", "TallinnWarehouse"]
    _scripted_run(names, {"Sales": ["Sales"], "Billing": ["Billing"],
                          "Warehouses": ["TartuWarehouse", "TallinnWarehouse"]})


def test_a_group_across_two_organizations_routes_as_within_one():
    # the Order Routing example's Warehouses group: Shop's TartuWarehouse and Tallinn partner's TallinnWarehouse
    config = SimulationConfig.from_json("testing_scripts/assets/order_routing/simulation.json")
    organization_of = {spec.name: organization.name for organization in settings_of(config)
                       for spec in organization.processes}
    assert {organization_of[name] for name in config.consumer_groups["Warehouses"]} == {"Shop", "Tallinn partner"}
    together = dataclasses.replace(config, organizations=one_organization(processes_of(config), catalogues_of(config)))

    assert run_multiprocess_simulation(config).to_dict() == run_multiprocess_simulation(together).to_dict()


def test_groups_may_name_extra_engines_alongside_a_configured_process():
    groups = {"batch": ["batch"], "Warehouses": ["TartuWarehouse", "TallinnWarehouse"]}
    extra = {name: ScriptedEngine(name) for name in ("TartuWarehouse", "TallinnWarehouse")}

    run_multiprocess_simulation(SimulationConfig(one_organization([_batch_process("batch")]), START, SEED, groups,
                                                 extra_processes=list(extra)), extra_engines=extra)
    with pytest.raises(ValueError, match=r"unknown processes \['TallinnWarehouse'\]"):
        run_multiprocess_simulation(SimulationConfig(one_organization([_batch_process("batch")]), START, SEED, groups,
                                                     extra_processes=["TartuWarehouse"]),
                                    extra_engines={"TartuWarehouse": extra["TartuWarehouse"]})


def test_an_extra_engine_with_the_name_of_a_configured_process_is_rejected():
    with pytest.raises(ValueError, match=r"repeated: \['batch'\]"):
        run_multiprocess_simulation(SimulationConfig(one_organization([_batch_process("batch")]), START, SEED,
                                                     extra_processes=["batch"]),
                                    extra_engines={"batch": ScriptedEngine("batch")})


@pytest.mark.parametrize("given", [{}, {"Billing": None, "Carrier": None}])
def test_run_orchestrator_rejects_extra_engines_other_than_the_declared_ones(given):
    config = SimulationConfig(one_organization([_spec("Sales")]), START, SEED, extra_processes=["Billing"])

    # checked before anything is built, so the files and the engines needn't exist
    with pytest.raises(ValueError, match=r"exactly the configuration's extra_processes \['Billing'\]"):
        run_multiprocess_simulation(config, extra_engines=given)


def test_two_engines_creating_the_same_id_stop_output(tmp_path):
    sales = ScriptedEngine("Sales")
    billing = ScriptedEngine("Billing")
    order = sales.create("order", "shared")
    assert billing.create("order", "shared") == order
    engines = {"Sales": sales, "Billing": billing}
    config = SimulationConfig([], START, SEED, extra_processes=tuple(engines))
    log = tmp_path / "log.csv"
    ocel = tmp_path / "ocel.json"

    with pytest.raises(ValueError) as error:
        run_multiprocess_simulation(config, log, extra_engines=engines, ocel_out_path=ocel)

    assert all(value in str(error.value) for value in (order, sales.name, billing.name))
    assert not log.exists()
    assert not ocel.exists()


def test_config_loads_from_a_json_file_and_runs(tmp_path):
    assets = get_path().resolve()
    config_file = tmp_path / "simulation.json"
    with open(config_file, "w") as f:
        json.dump({
            "organizations": [{"name": "Organization", "processes": [
                {"name": "batch", "bpmn_path": os.path.relpath(assets / "1_task-batch.bpmn", tmp_path),
                 "json_path": os.path.relpath(orchestrator_settings(assets / "1_task-batch.json"), tmp_path), "arrivals": 10},
                {"name": "gateway",
                 "bpmn_path": os.path.relpath(assets / "gateway_conditions/gateway_condition_xor_model.bpmn", tmp_path),
                 "json_path": os.path.relpath(orchestrator_settings(assets / "gateway_conditions/gateway_one_true_condition.json"),
                                              tmp_path),
                 "arrivals": 10},
            ]}],
            "seed": SEED,
            "start_time": "2024-01-01T09:30:00",
            "consumer_groups": {"batch": ["batch"], "gateway": ["gateway"]},
        }, f)

    config = SimulationConfig.from_json(config_file)
    executed = run_multiprocess_simulation(config).executed

    assert config.start_datetime == START
    assert config.seed == SEED
    assert {name for _, name in executed} == {"batch", "gateway"}


def test_config_file_missing_a_required_field_is_rejected(tmp_path):
    config_file = tmp_path / "simulation.json"
    with open(config_file, "w") as f:
        # arrivals is optional (a process started by messages has none), json_path isn't
        json.dump({"organizations": [{"name": "Organization",
                                      "processes": [{"name": "Sales", "bpmn_path": "sales.bpmn", "arrivals": 5}]}],
                   "start_time": "2024-01-01T09:30:00+00:00"}, f)

    with pytest.raises(ValueError, match=r"Sales is missing \['json_path'\]"):
        set_up_organizations(SimulationConfig.from_json(config_file))


def test_message_fields_set_by_the_orchestrator_start_empty():
    first = Message("OrderPlaced", {"order": scripted_id("order", 7), "city": "Tartu"})
    second = Message("OrderPlaced")

    assert (first.id, first.source, first.time) == (None, None, None)
    assert second.attributes == {} and second.attributes is not Message("OrderPlaced").attributes
