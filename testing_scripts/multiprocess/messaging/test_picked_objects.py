"""
Picked catalogue objects join the case (docs/catalogue.md, "References with an objects section"): in a process with
an objects section, a reference's picks join the case's objects of the catalogue's type at its start, and an as name
keeps a copy of them under a name of its own. A catalogue type's list keeps every unit; each object joins once.
"""
import csv
import json
from datetime import timedelta
from pathlib import Path

import pytest

from prosimos.messaging.engine.objects import ObjectJoin
from prosimos.exceptions import InvalidSimScenarioException
from prosimos.orchestration.catalogue.picks import drawn_catalogues, picks_of
from prosimos.orchestration.catalogue.timetable import Timetable
from prosimos.orchestration.config import SimulationConfig
from prosimos.orchestration.prosimos_engine import ProsimosEngine
from prosimos.orchestration.protocol import Message
from prosimos.orchestration.simulation import run_multiprocess_simulation

_REWORK = Path("testing_scripts/assets/quotes/rework_loop.bpmn").resolve()  # Start, then Make; a case an hour
_WAREHOUSE = Path("testing_scripts/assets/messaging/tartu_warehouse.bpmn").resolve()  # an OrderPlaced starts a case
_CATALOGUES = {
    "customer": [{"id": "c1", "attributes": {"segment": "retail"}},
                 {"id": "c2", "attributes": {"segment": "business"}}],
    "product": [{"id": f"p{number}", "attributes": {"price": 10 * number}} for number in range(1, 21)],
    "gift": [{"id": "card", "attributes": {"price": 5}}]}


def _config(tmp_path, objects, references, *, bpmn=_REWORK, arrivals=2):
    """A configuration of organization Shop, with _CATALOGUES, and of its one process, Warehouse."""
    settings = json.loads(bpmn.with_name("rework_loop_limited.json" if bpmn == _REWORK else
                                         "tartu_warehouse.json").read_text())
    settings["objects"] = objects
    (tmp_path / "warehouse.json").write_text(json.dumps(settings))
    process = {"name": "Warehouse", "bpmn_path": str(bpmn), "json_path": "warehouse.json", "references": references}
    if arrivals is not None:
        process["arrivals"] = arrivals
    path = tmp_path / "simulation.json"
    path.write_text(json.dumps({"start_time": "2024-01-01T09:00:00+00:00", "seed": 1, "organizations": [
        {"name": "Shop", "catalogues": _CATALOGUES, "processes": [process]}]}))
    return SimulationConfig.from_json(path)


def _engine(config):
    """Warehouse's engine, built as a run builds it."""
    organization = config.organizations[0]
    [spec] = organization.processes
    drawn = drawn_catalogues(organization, config.seed)
    timetable = Timetable(organization.catalogue_changes, config.start_datetime, config.seed)
    return ProsimosEngine(spec, config.start_datetime, seed=config.seed,
                          picks=tuple(picks_of(spec, config.seed, drawn, timetable)), organization=organization,
                          catalogues=drawn, timetable=timetable)


def _run(engine):
    while engine.next_event_time() is not None:
        engine.step()
    return engine._env.sim_setup.bpmn_graph.all_attributes


def _joins(engine):
    return [(join.case_id, join.object_type, join.id, join.how) for join in engine._env.object_joins]


def test_a_single_customer_is_its_plain_id_and_joins_at_the_case_arrival(tmp_path):
    config = _config(tmp_path, {"customer": {"single": True}},
                     [{"catalogue": "customer", "pick": "uniform", "with": {"segment": "segment"}}])
    engine = _engine(config)
    values = _run(engine)

    segments = {"c1": "retail", "c2": "business"}
    for case in range(2):
        assert values[case]["customer"] in segments
        assert values[case]["segment"] == segments[values[case]["customer"]]
    start = config.start_datetime
    assert engine._env.object_joins == [
        ObjectJoin(case, "customer", values[case]["customer"], "Start", start + timedelta(hours=case), "picked")
        for case in range(2)]


def test_a_list_of_three_products_joins_in_order_and_with_works_as_before(tmp_path):
    config = _config(tmp_path, {"product": {}}, [{"catalogue": "product", "pick": "uniform", "quantity": 3,
                                                  "with": {"price": {"sum": "price"}}}], arrivals=1)
    engine = _engine(config)
    products = _run(engine)[0]["product"]

    assert len(products) == 3 and len(set(products)) == 3
    assert _run(engine)[0]["price"] == sum(10 * int(product[1:]) for product in products)
    assert _joins(engine) == [(0, "product", product, "picked") for product in products]


def test_two_references_to_one_catalogue_both_join_its_list_and_only_one_keeps_its_name(tmp_path):
    config = _config(tmp_path, {"product": {}}, [
        {"catalogue": "product", "pick": "uniform", "quantity": 2, "with": {"price": {"sum": "price"}}},
        {"catalogue": "product", "pick": "uniform", "as": "addition", "with": {"addition_price": "price"}}],
                     arrivals=1)
    engine = _engine(config)
    values = _run(engine)[0]

    [addition] = values["addition"]
    assert values["product"][-1] == addition and len(values["product"]) == 3
    # each with reads its own reference's picks
    assert values["price"] == sum(10 * int(product[1:]) for product in values["product"][:2])
    assert values["addition_price"] == 10 * int(addition[1:])
    assert _joins(engine) == [(0, "product", product, "picked") for product in values["product"]]


def test_an_object_picked_several_times_is_kept_each_time_and_joins_once(tmp_path):
    # one gift only: the first reference picks it twice, the second once more
    config = _config(tmp_path, {"gift": {}}, [{"catalogue": "gift", "pick": "uniform", "quantity": 2},
                                              {"catalogue": "gift", "pick": "uniform", "as": "extra"}], arrivals=1)
    engine = _engine(config)
    values = _run(engine)[0]

    assert (values["gift"], values["extra"]) == (["card", "card", "card"], ["card"])
    assert _joins(engine) == [(0, "gift", "card", "picked")]


def test_two_references_to_one_catalogue_without_as_both_join(tmp_path):
    config = _config(tmp_path, {"product": {}}, [
        {"catalogue": "product", "pick": "uniform", "quantity": 2, "with": {"price": {"sum": "price"}}},
        {"catalogue": "product", "pick": "uniform", "with": {"extra_price": "price"}}], arrivals=1)
    engine = _engine(config)
    values = _run(engine)[0]

    assert len(values["product"]) == 3
    assert values["price"] == sum(10 * int(product[1:]) for product in values["product"][:2])
    assert values["extra_price"] == 10 * int(values["product"][2][1:])
    # the slots the references drew into are gone once their ids joined
    assert not [name for name in values if name.startswith("references[")]
    assert _joins(engine) == [(0, "product", product, "picked") for product in dict.fromkeys(values["product"])]


def test_as_keeps_a_single_types_pick_as_a_plain_id(tmp_path):
    config = _config(tmp_path, {"customer": {"single": True}},
                     [{"catalogue": "customer", "pick": "uniform", "quantity": 1, "as": "buyer"}], arrivals=1)
    values = _run(_engine(config))[0]

    assert values["customer"] in {"c1", "c2"} and values["buyer"] == values["customer"]


def test_a_message_start_joins_its_picks_at_its_start_event(tmp_path):
    config = _config(tmp_path, {"customer": {"single": True}}, [{"catalogue": "customer", "pick": "uniform"}],
                     bpmn=_WAREHOUSE, arrivals=None)
    engine = _engine(config)
    engine.deliver(Message("OrderPlaced", {"object_id": "o1", "city": "Tartu"}, "m1", "Sales"), config.start_datetime)
    values = _run(engine)[0]

    assert values["customer"] in {"c1", "c2"}
    assert engine._env.object_joins == [ObjectJoin(0, "customer", values["customer"], "Start_Order",
                                                   config.start_datetime, "picked")]


def _receiving_start(tmp_path, catalogue, received):
    """Warehouse, whose message start receives catalogue's ids and picks 3 of them, after a message with received."""
    config = _config(tmp_path, {catalogue: {}}, [{"catalogue": catalogue, "pick": "uniform", "quantity": 3}],
                     bpmn=_WAREHOUSE, arrivals=None)
    settings = json.loads((tmp_path / "warehouse.json").read_text())
    settings["messages"]["consume"][0]["objects"] = [catalogue]
    (tmp_path / "warehouse.json").write_text(json.dumps(settings))
    engine = _engine(config)
    engine.deliver(Message("OrderPlaced", {"object_id": "o1", "city": "Tartu", catalogue: received}, "m1", "Sales"),
                   config.start_datetime)
    return engine, _run(engine)[0][catalogue]


def test_a_message_start_that_also_receives_the_type_joins_the_picks_after_the_received(tmp_path):
    engine, products = _receiving_start(tmp_path, "product", ["p1", "p2"])

    assert products[:2] == ["p1", "p2"] and len(products) == 5
    assert _joins(engine) == [(0, "product", "p1", "received"), (0, "product", "p2", "received"),
                              *((0, "product", product, "picked") for product in dict.fromkeys(products[2:])
                                if product not in ("p1", "p2"))]


def test_an_object_both_received_and_picked_is_in_the_list_each_time_and_joins_once(tmp_path):
    # one gift only, picked three times, after a message with a note and it
    engine, gifts = _receiving_start(tmp_path, "gift", ["note", "card"])

    assert gifts == ["note", "card", "card", "card", "card"]
    assert _joins(engine) == [(0, "gift", "note", "received"), (0, "gift", "card", "received")]


def _receiving(tmp_path, objects, received):
    """Warehouse, whose message start receives the types of objects, without references, after a message with
    received, type -> its value."""
    config = _config(tmp_path, objects, [], bpmn=_WAREHOUSE, arrivals=None)
    settings = json.loads((tmp_path / "warehouse.json").read_text())
    settings["messages"]["consume"][0]["objects"] = list(objects)
    (tmp_path / "warehouse.json").write_text(json.dumps(settings))
    engine = _engine(config)
    engine.deliver(Message("OrderPlaced", {"object_id": "o1", "city": "Tartu", **received}, "m1", "Sales"),
                   config.start_datetime)
    return engine, _run(engine)[0]


def test_a_received_catalogue_list_keeps_its_repeats_and_joins_each_object_once(tmp_path):
    engine, values = _receiving(tmp_path, {"product": {}}, {"product": ["p3", "p3", "p1"]})

    assert values["product"] == ["p3", "p3", "p1"]
    assert _joins(engine) == [(0, "product", "p3", "received"), (0, "product", "p1", "received")]


def test_a_type_that_is_no_catalogue_still_drops_a_repeat(tmp_path):
    engine, values = _receiving(tmp_path, {"parcel": {}}, {"parcel": ["x1", "x1", "x2"]})

    assert values["parcel"] == ["x1", "x2"]
    assert _joins(engine) == [(0, "parcel", "x1", "received"), (0, "parcel", "x2", "received")]


def test_a_run_logs_the_as_copy_and_no_slot(tmp_path):
    config = _config(tmp_path, {"product": {}}, [{"catalogue": "product", "pick": "uniform", "quantity": 2},
                                                 {"catalogue": "product", "pick": "uniform", "as": "addition"}],
                     arrivals=1)
    run_multiprocess_simulation(config, str(tmp_path / "log.csv"))

    with open(tmp_path / "log.csv") as file:
        rows = list(csv.DictReader(file))
    assert rows and all(len(json.loads(row["addition"])) == 1 for row in rows)
    assert not [column for column in rows[0] if column.startswith("references[")]


@pytest.mark.parametrize("key, value", [("object_attribute", "chosen"), ("o2o", "contains"), ("reverse", True),
                                        ("link_events", []), ("tag_along", True)])
def test_a_reference_of_a_process_with_objects_cannot_take_the_old_keys(tmp_path, key, value):
    with pytest.raises(ValueError, match=rf"references\[0\] has \['{key}'\], which a process with an objects "
                                         rf"section doesn't take: its picks join the case's product objects$"):
        _config(tmp_path, {"product": {}}, [{"catalogue": "product", "pick": "uniform", key: value}])


@pytest.mark.parametrize("as_name", [3, "", ["extra"]])
def test_as_must_be_a_non_empty_string(tmp_path, as_name):
    with pytest.raises(ValueError, match=rf"references\[0\]: 'as' must be a non-empty string, got "):
        _config(tmp_path, {"product": {}}, [{"catalogue": "product", "pick": "uniform", "as": as_name}])


def test_as_needs_a_pick(tmp_path):
    with pytest.raises(ValueError, match=r"references\[0\]: 'as' keeps the picked ids, so it needs a pick$"):
        _config(tmp_path, {"product": {}}, [{"catalogue": "product", "as": "extra"}])


def test_as_in_a_process_without_objects_is_an_unknown_key(tmp_path):
    settings = json.loads(_REWORK.with_name("rework_loop_limited.json").read_text())
    (tmp_path / "warehouse.json").write_text(json.dumps(settings))
    path = tmp_path / "simulation.json"
    path.write_text(json.dumps({"start_time": "2024-01-01T09:00:00+00:00", "organizations": [
        {"name": "Shop", "catalogues": _CATALOGUES, "processes": [
            {"name": "Warehouse", "bpmn_path": str(_REWORK), "json_path": "warehouse.json", "arrivals": 1,
             "references": [{"object_attribute": "chosen", "catalogue": "product", "pick": "uniform", "as": "x"}]}]}]}))
    with pytest.raises(ValueError, match=r"references\[0\].*'as'"):
        SimulationConfig.from_json(path)


def test_as_naming_an_object_type_is_a_load_error(tmp_path):
    config = _config(tmp_path, {"product": {}, "parcel": {"created_by": "Make"}},
                     [{"catalogue": "product", "pick": "uniform", "as": "parcel"}])
    with pytest.raises(InvalidSimScenarioException,
                       match=r"objects\['parcel'\]: type name is also a case attribute"):
        _engine(config)


@pytest.mark.parametrize("quantity", [2, 0, 3])
def test_a_single_types_pick_must_have_quantity_1(tmp_path, quantity):
    config = _config(tmp_path, {"customer": {"single": True}},
                     [{"catalogue": "customer", "pick": "uniform", "quantity": quantity}])
    with pytest.raises(InvalidSimScenarioException, match=rf"a reference picks {quantity} of catalogue 'customer', "
                                                          r"whose type is single; its quantity must be 1"):
        _engine(config)


def test_two_references_picking_one_attribute_are_still_a_load_error_without_an_objects_section(tmp_path):
    settings = json.loads(_REWORK.with_name("rework_loop_limited.json").read_text())
    (tmp_path / "warehouse.json").write_text(json.dumps(settings))
    path = tmp_path / "simulation.json"
    picks = {"object_attribute": "chosen", "catalogue": "product", "pick": "uniform"}
    path.write_text(json.dumps({"start_time": "2024-01-01T09:00:00+00:00", "organizations": [
        {"name": "Shop", "catalogues": _CATALOGUES, "processes": [
            {"name": "Warehouse", "bpmn_path": str(_REWORK), "json_path": "warehouse.json", "arrivals": 1,
             "references": [picks, picks]}]}]}))
    with pytest.raises(ValueError, match=r"more than one reference picks chosen of process Warehouse"):
        SimulationConfig.from_json(path)
