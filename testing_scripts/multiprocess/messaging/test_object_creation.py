import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from prosimos.multiprocess.orchestrator.protocol import Message
from prosimos.multiprocess.organization.catalogue.model import CatalogueChange, CatalogueObject, CataloguePool
from prosimos.multiprocess.organization.catalogue.picks import drawn_catalogues
from prosimos.multiprocess.organization.catalogue.timetable import Timetable
from prosimos.multiprocess.organization.prosimos_engine import ProsimosEngine
from prosimos.multiprocess.organization.settings import Organization, ProcessSpec
from prosimos.multiprocess.runner import run
from prosimos.multiprocess.runner.config import SimulationConfig

_START = datetime(2024, 1, 1, 9, tzinfo=timezone.utc)
_MODEL = Path("testing_scripts/assets/quotes/rework_loop.bpmn")


def _engine(tmp_path, objects, *, cases=1, seed=1, process="Warehouse", catalogues=None, changes=()):
    """The engine of the rework loop with the objects section; with catalogues, of organization Shop, which holds
    them and changes them with changes, built as a run builds it."""
    settings = json.loads(_MODEL.with_name("rework_loop_limited.json").read_text())
    if objects is not None:
        settings["objects"] = objects
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings))
    spec = ProcessSpec(process, str(_MODEL), str(path), cases)
    if catalogues is None:
        return ProsimosEngine(spec, _START, seed=seed)
    organization = Organization("Shop", [spec], catalogues, tuple(changes))
    return ProsimosEngine(spec, _START, seed=seed, organization=organization,
                          catalogues=drawn_catalogues(organization, seed),
                          timetable=Timetable(tuple(changes), _START, seed))


def _run(engine):
    while engine.next_event_time() is not None:
        engine.step()
    return engine._env.objects


def _joins(engine):
    """(case, id, element, time) of each object joining a case, in order."""
    return [(join.case_id, join.id, join.element_id, join.at) for join in engine._env.object_joins]


def test_task_creates_at_completion_using_current_case_value(tmp_path):
    engine = _engine(tmp_path, {"item": {"created_by": "Make", "quantity": {"case_attribute": "count"}}})
    engine.step()
    env = engine._env
    values = env.sim_setup.bpmn_graph.all_attributes[0]
    assert values["item"] == []
    assert env.objects == {}
    due = engine.next_event_time()
    assert due == _START + timedelta(minutes=10)
    values["count"] = 2
    engine.step()
    assert list(env.objects) == values["item"]
    assert len(values["item"]) == 2
    for object_id, obj in env.objects.items():
        assert re.fullmatch(r"Warehouse-item-[0-9a-f]{8}", object_id)
        assert (obj.id, obj.object_type) == (object_id, "item")
    assert _joins(engine) == [(0, object_id, "Make", due) for object_id in values["item"]]


def test_loop_appends_ids_and_keeps_each_case_separate(tmp_path):
    engine = _engine(tmp_path, {"item": {"created_by": "Inspect", "quantity": 2}}, cases=2)
    records = _run(engine)
    for case in range(2):
        ids = engine._env.sim_setup.bpmn_graph.all_attributes[case]["item"]
        passes = engine._env.sim_setup.bpmn_graph.simulation_execution_stats.get_element_executions(case, "Inspect")
        assert len(ids) == passes * 2
        assert ids == [object_id for each, object_id, _, _ in _joins(engine) if each == case]
    assert list(records) == [object_id for _, object_id, _, _ in _joins(engine)]
    assert len(records) > 4


def test_future_start_creates_only_when_due(tmp_path):
    engine = _engine(tmp_path, {"order": {"created_by": "Start", "single": True}}, cases=2)
    assert engine.next_event_time() == _START
    assert not engine._env.objects
    engine.step()
    values = engine._env.sim_setup.bpmn_graph.all_attributes
    assert [values[0]["order"]] == list(engine._env.objects)
    assert values[1]["order"] is None
    _run(engine)
    assert [at for _, _, _, at in _joins(engine)] == [_START, _START + timedelta(hours=1)]


def test_zero_quantity_creates_nothing(tmp_path):
    engine = _engine(tmp_path, {"item": {"created_by": "Start", "quantity": 0}})
    assert _run(engine) == {}
    values = engine._env.sim_setup.bpmn_graph.all_attributes[0]
    assert values["item"] == []
    control = _engine(tmp_path, None)
    while control.next_event_time() is not None:
        control.step()
    assert engine.finish().warnings == control.finish().warnings


def test_single_type_starts_as_none_and_holds_a_plain_id_next_to_a_list_type(tmp_path):
    engine = _engine(tmp_path, {"order": {"created_by": "Make", "single": True},
                                "item": {"created_by": "Make", "quantity": 2}})
    engine.step()
    values = engine._env.sim_setup.bpmn_graph.all_attributes[0]
    assert (values["order"], values["item"]) == (None, [])
    engine.step()
    order, *items = engine._env.objects
    assert values["order"] == order and re.fullmatch(r"Warehouse-order-[0-9a-f]{8}", order)
    assert values["item"] == items and len(items) == 2


def test_single_type_created_again_in_a_loop_stops_the_run(tmp_path):
    engine = _engine(tmp_path, {"inspection": {"created_by": "Inspect", "single": True}})
    with pytest.raises(ValueError, match=r"process 'Warehouse', case 0: Inspect creates a second inspection, which is "
                                         r"single: the case already holds ") as error:
        _run(engine)
    [first] = engine._env.objects
    assert str(error.value).endswith(first)
    assert engine._env.sim_setup.bpmn_graph.all_attributes[0]["inspection"] == first


def test_single_types_are_held_per_case(tmp_path):
    engine = _engine(tmp_path, {"order": {"created_by": "Start", "single": True}}, cases=3)
    records = _run(engine)
    values = engine._env.sim_setup.bpmn_graph.all_attributes
    assert [values[case]["order"] for case in range(3)] == list(records)
    assert [(case, object_id) for case, object_id, _, _ in _joins(engine)] == list(enumerate(records))


def _list_engine(tmp_path, entries, *, created_by="Make"):
    """An engine whose items are created at created_by, one per entry of the case's products, set to entries
    (left unset if entries is _UNSET) once the case has started; the engine is stepped to just before Make ends."""
    engine = _engine(tmp_path, {"item": {"created_by": created_by,
                                         "quantity": {"list": "products", "as": "product"}}})
    engine.step()
    if entries is not _UNSET:
        engine._env.sim_setup.bpmn_graph.all_attributes[0]["products"] = entries
    return engine


_UNSET = object()


def test_list_quantity_creates_one_object_per_entry_in_order_each_with_its_entry(tmp_path):
    engine = _list_engine(tmp_path, ["Kindle", "iPad", "Kindle"])
    due = engine.next_event_time()
    records = _run(engine)
    ids = engine._env.sim_setup.bpmn_graph.all_attributes[0]["item"]
    assert ids == list(records)
    assert [(row.entry, row.attributes) for row in records.values()] == [
        ("Kindle", [("product", "Kindle", due)]), ("iPad", [("product", "iPad", due)]),
        ("Kindle", [("product", "Kindle", due)])]
    assert _joins(engine) == [(0, object_id, "Make", due) for object_id in ids]
    assert len(set(ids)) == 3 and all(re.fullmatch(r"Warehouse-item-[0-9a-f]{8}", object_id) for object_id in ids)


def test_list_quantity_reads_the_list_at_creation_time(tmp_path):
    engine = _list_engine(tmp_path, ["Kindle"])
    engine._env.sim_setup.bpmn_graph.all_attributes[0]["products"] = ["iPad", "iPhone"]
    records = _run(engine)
    assert [row.entry for row in records.values()] == ["iPad", "iPhone"]


def test_list_quantity_in_a_loop_appends_each_pass_entries(tmp_path):
    engine = _engine(tmp_path, {"item": {"created_by": "Inspect", "quantity": {"list": "products", "as": "product"}}})
    engine.step()
    engine._env.sim_setup.bpmn_graph.all_attributes[0]["products"] = ["Kindle", "iPad"]
    records = _run(engine)
    passes = engine._env.sim_setup.bpmn_graph.simulation_execution_stats.get_element_executions(0, "Inspect")
    assert passes > 1
    assert engine._env.sim_setup.bpmn_graph.all_attributes[0]["item"] == list(records)
    assert [row.entry for row in records.values()] == ["Kindle", "iPad"] * passes


def test_empty_list_creates_none_without_a_warning(tmp_path):
    engine = _list_engine(tmp_path, [])
    assert _run(engine) == {}
    assert engine._env.sim_setup.bpmn_graph.all_attributes[0]["item"] == []
    control = _engine(tmp_path, None)
    while control.next_event_time() is not None:
        control.step()
    assert engine.finish().warnings == control.finish().warnings


@pytest.mark.parametrize("value", [_UNSET, None, "Kindle", 3, {"Kindle": 1}])
def test_missing_or_non_list_attribute_creates_none_with_one_warning_per_type(tmp_path, value):
    engine = _engine(tmp_path, {"item": {"created_by": "Inspect", "quantity": {"list": "products", "as": "product"}},
                                "box": {"created_by": "Inspect", "quantity": {"list": "products", "as": "label"}}})
    engine.step()
    if value is not _UNSET:
        engine._env.sim_setup.bpmn_graph.all_attributes[0]["products"] = value
    assert _run(engine) == {}
    assert engine._env.sim_setup.bpmn_graph.simulation_execution_stats.get_element_executions(0, "Inspect") > 1
    warnings = [warning for warning in engine.finish().warnings if "expected a list" in warning]
    assert sorted(warning.rsplit(" ", 1)[1] for warning in warnings) == ["box", "item"]
    assert all("products" in warning for warning in warnings)


@pytest.mark.parametrize("value", [None, -1, 1.5, True, "2"])
def test_invalid_case_quantity_warns_once(tmp_path, value):
    engine = _engine(tmp_path, {"item": {"created_by": "Inspect", "quantity": {"case_attribute": "count"}}})
    engine.next_event_time()
    engine._env.sim_setup.bpmn_graph.all_attributes[0]["count"] = value
    assert _run(engine) == {}
    warnings = [warning for warning in engine.finish().warnings if "creates no item" in warning]
    assert len(warnings) == 1
    assert "count" in warnings[0]


def test_drawn_quantities_are_reproducible_and_isolated(tmp_path):
    objects = {"item": {"created_by": "Start", "quantity": {"between": [1, 3]}},
               "box": {"created_by": "Make", "quantity": {"weights": {"0": 0, "2": 1, "4": 2}}}}
    engine = _engine(tmp_path, objects, cases=12)
    records = _run(engine)
    assert records == _run(_engine(tmp_path, objects, cases=12))
    assert set(records).isdisjoint(_run(_engine(tmp_path, objects, cases=12, seed=2)))
    values = engine._env.sim_setup.bpmn_graph.all_attributes
    assert {len(values[case]["item"]) for case in range(12)} <= {1, 2, 3}
    assert {len(values[case]["box"]) for case in range(12)} == {2, 4}
    control = _engine(tmp_path, None, cases=12)
    while control.next_event_time() is not None:
        control.step()
    assert engine._python_state == control._python_state
    assert engine._env.sim_setup.bpmn_graph.simulation_execution_stats.get_element_executions(0, "Inspect") == (
        control._env.sim_setup.bpmn_graph.simulation_execution_stats.get_element_executions(0, "Inspect"))


_COLOR = {"type": "discrete", "values": [{"key": "red", "value": 0.5}, {"key": "blue", "value": 0.5}]}
_WEIGHT = {"type": "continuous", "values": {"distribution_name": "expon",
                                            "distribution_params": [{"value": 2}, {"value": 0}, {"value": 100}]}}


def test_drawn_attributes_give_each_object_its_own_draw_at_creation(tmp_path):
    engine = _engine(tmp_path, {"item": {"created_by": "Make", "quantity": 20,
                                         "attributes": {"color": _COLOR, "weight": _WEIGHT}}})
    engine.step()
    due = engine.next_event_time()
    records = _run(engine)
    assert len(records) == 20 and {at for _, _, _, at in _joins(engine)} == {due}
    assert all(list(row.values) == ["color", "weight"] for row in records.values())
    assert {row.values["color"] for row in records.values()} == {"red", "blue"}
    weights = [row.values["weight"] for row in records.values()]
    assert len(set(weights)) == 20 and all(0 <= weight <= 100 for weight in weights)


def test_drawn_attributes_are_reproducible_and_leave_every_other_draw_as_it_was(tmp_path):
    drawn = {"item": {"created_by": "Start", "quantity": {"between": [1, 3]},
                      "attributes": {"color": _COLOR, "weight": _WEIGHT}}}
    plain = {"item": {"created_by": "Start", "quantity": {"between": [1, 3]}}}
    engine = _engine(tmp_path, drawn, cases=12)
    records = _run(engine)
    again = _run(_engine(tmp_path, drawn, cases=12))
    assert [row.values for row in records.values()] == [row.values for row in again.values()]
    # with a fixed quantity, only the draws can tell two seeds apart
    fixed = {"item": {**drawn["item"], "quantity": 2}}
    first, second = (_run(_engine(tmp_path, fixed, cases=3, seed=seed)) for seed in (1, 2))
    assert [row.values for row in first.values()] != [row.values for row in second.values()]
    # the quantities and the engine's own draws are those of a run without drawn attributes
    control = _engine(tmp_path, plain, cases=12)
    _run(control)
    assert [case for case, *_ in _joins(control)] == [case for case, *_ in _joins(engine)]
    assert engine._python_state == control._python_state
    numpy_state, control_state = engine._numpy_state, control._numpy_state
    assert np.array_equal(numpy_state[1], control_state[1]) and numpy_state[2:] == control_state[2:]


def test_a_copied_attribute_is_the_case_value_at_creation(tmp_path):
    engine = _engine(tmp_path, {"item": {"created_by": "Make", "quantity": 2,
                                         "attributes": {"price": {"copy": "unit_price"}}}})
    engine.step()
    values = engine._env.sim_setup.bpmn_graph.all_attributes[0]
    values["unit_price"] = 10
    values["unit_price"] = 12.5
    records = _run(engine)
    assert [row.values for row in records.values()] == [{"price": 12.5}, {"price": 12.5}]


@pytest.mark.parametrize("value", [_UNSET, None])
def test_a_copy_of_a_case_attribute_without_a_value_leaves_the_attribute_unset_with_one_warning(tmp_path, value):
    engine = _engine(tmp_path, {"item": {"created_by": "Inspect", "attributes": {"price": {"copy": "unit_price"},
                                                                                 "cost": {"copy": "unit_price"},
                                                                                 "color": _COLOR}}})
    engine.step()
    if value is not _UNSET:
        engine._env.sim_setup.bpmn_graph.all_attributes[0]["unit_price"] = value
    records = _run(engine)
    assert len(records) > 1 and all(list(row.values) == ["color"] for row in records.values())
    warnings = [warning for warning in engine.finish().warnings if "has no value to copy" in warning]
    assert sorted(warning.split("the item's ")[1] for warning in warnings) == ["cost is left unset",
                                                                              "price is left unset"]


def test_a_list_object_keeps_its_entry_next_to_its_drawn_and_copied_values(tmp_path):
    engine = _engine(tmp_path, {"item": {"created_by": "Make", "quantity": {"list": "products", "as": "product"},
                                         "attributes": {"color": _COLOR, "order": {"copy": "order_id"}}}})
    engine.step()
    values = engine._env.sim_setup.bpmn_graph.all_attributes[0]
    values.update(products=["Kindle", "iPad"], order_id="o7")
    records = _run(engine)
    assert [(row.values["product"], row.values["order"], list(row.values)) for row in records.values()] == [
        ("Kindle", "o7", ["product", "color", "order"]), ("iPad", "o7", ["product", "color", "order"])]


_PRODUCTS = {"product": [CatalogueObject("Kindle", (("price", 79.99),)), CatalogueObject("iPad", (("price", 699),)),
                         CatalogueObject("iPhone", (("price", 999),))]}


def _picked(records, name="product"):
    return [row.values[name] for row in records.values()]


def test_each_object_picks_its_own_catalogue_object_and_with_brings_its_values(tmp_path):
    engine = _engine(tmp_path, {"item": {"created_by": "Make", "quantity": 20, "attributes": {
        "product": {"pick": "product", "with": {"price": "price"}}}}}, catalogues=_PRODUCTS)
    records = _run(engine)
    prices = {f"Shop-product-{obj.id}": dict(obj.attributes)["price"] for obj in _PRODUCTS["product"]}
    assert set(_picked(records)) == {"Shop-product-Kindle", "Shop-product-iPad", "Shop-product-iPhone"}
    assert all(row.values == {"product": row.values["product"], "price": prices[row.values["product"]]}
               for row in records.values())


def test_a_pick_by_weights_only_takes_ids_with_a_weight(tmp_path):
    engine = _engine(tmp_path, {"item": {"created_by": "Make", "quantity": 10, "attributes": {
        "product": {"pick": "product", "how": {"weights": {"iPad": 1, "iPhone": 3}}}}}}, catalogues=_PRODUCTS)
    # the weights name the short ids, as the process's settings do
    assert set(_picked(_run(engine))) == {"Shop-product-iPad", "Shop-product-iPhone"}


def test_a_pick_from_a_pool_is_uniform_over_its_ids_and_with_brings_their_drawn_values(tmp_path):
    pool = CataloguePool(3, ({"name": "segment", "type": "discrete",
                              "values": [{"key": "retail", "value": 0.5}, {"key": "business", "value": 0.5}]},))
    engine = _engine(tmp_path, {"item": {"created_by": "Make", "quantity": 20, "attributes": {
        "customer": {"pick": "customer", "with": {"segment": "segment"}}}}}, catalogues={"customer": pool})
    records = _run(engine)
    segments = {f"Shop-customer-{obj.id}": dict(obj.attributes)["segment"]
                for obj in drawn_catalogues(Organization("Shop", [], {"customer": pool}), 1)["customer"]}
    assert set(_picked(records, "customer")) == {"Shop-customer-1", "Shop-customer-2", "Shop-customer-3"}
    assert all(row.values["segment"] == segments[row.values["customer"]] for row in records.values())


@pytest.mark.parametrize("minute, price", [(5, 1598), (10, 1598), (15, 799)])
def test_with_brings_the_catalogue_value_valid_at_creation(tmp_path, minute, price):
    # the items are made at 09:10; the iPad's price doubles at the minute
    change = CatalogueChange("product", "price", "multiply", 2, at=_START + timedelta(minutes=minute))
    catalogues = {"product": [CatalogueObject("iPad", (("price", 799),))]}
    engine = _engine(tmp_path, {"item": {"created_by": "Make", "attributes": {
        "product": {"pick": "product", "with": {"price": "price"}}}}}, catalogues=catalogues, changes=[change])
    assert [row.values for row in _run(engine).values()] == [{"product": "Shop-product-iPad", "price": price}]


def test_a_copied_id_is_looked_up_in_its_catalogue(tmp_path):
    engine = _engine(tmp_path, {"item": {"created_by": "Make", "attributes": {
        "product": {"copy": "chosen", "catalogue": "product", "with": {"price": "price"}}}}}, catalogues=_PRODUCTS)
    engine.step()
    engine._env.sim_setup.bpmn_graph.all_attributes[0]["chosen"] = "iPhone"
    assert [row.values for row in _run(engine).values()] == [{"product": "iPhone", "price": 999}]


@pytest.mark.parametrize("value", ["Walkman", 3, ["iPad"]])
def test_a_copied_id_the_catalogue_doesnt_have_leaves_with_unset_with_one_warning(tmp_path, value):
    engine = _engine(tmp_path, {"item": {"created_by": "Inspect", "attributes": {
        "product": {"copy": "chosen", "catalogue": "product", "with": {"price": "price", "cost": "price"}}}}},
        catalogues=_PRODUCTS)
    engine.step()
    engine._env.sim_setup.bpmn_graph.all_attributes[0]["chosen"] = value
    records = _run(engine)
    assert len(records) > 1 and all(row.values == {"product": value} for row in records.values())
    warnings = [warning for warning in engine.finish().warnings if "which is not in catalogue" in warning]
    assert len(warnings) == 1
    assert warnings[0].endswith(f"chosen is {value!r}, which is not in catalogue product; the item's price, cost are "
                                f"left unset")


def test_a_copied_id_without_a_value_is_left_unset_like_any_copy(tmp_path):
    engine = _engine(tmp_path, {"item": {"created_by": "Make", "attributes": {
        "product": {"copy": "chosen", "catalogue": "product", "with": {"price": "price"}}}}}, catalogues=_PRODUCTS)
    records = _run(engine)
    assert [row.values for row in records.values()] == [{}]
    warnings = engine.finish().warnings
    assert any("chosen has no value to copy" in warning for warning in warnings)
    assert not any("which is not in catalogue" in warning for warning in warnings)


def test_picks_are_reproducible_and_leave_every_other_draw_as_it_was(tmp_path):
    drawn = {"item": {"created_by": "Start", "quantity": {"between": [1, 3]}, "attributes": {"color": _COLOR}}}
    picking = {"item": {**drawn["item"], "attributes": {"color": _COLOR, "product": {"pick": "product"}}}}
    engine = _engine(tmp_path, picking, cases=12, catalogues=_PRODUCTS)
    records = _run(engine)
    assert _picked(records) == _picked(_run(_engine(tmp_path, picking, cases=12, catalogues=_PRODUCTS)))
    fixed = {"item": {"created_by": "Start", "quantity": 3, "attributes": {"product": {"pick": "product"}}}}
    first, second = (_run(_engine(tmp_path, fixed, cases=4, seed=seed, catalogues=_PRODUCTS)) for seed in (1, 2))
    assert _picked(first) != _picked(second)
    # the counts, the drawn colors and the engine's own draws are those of a run without the pick
    control = _engine(tmp_path, drawn, cases=12)
    assert _picked(_run(control), "color") == _picked(records, "color")
    assert [case for case, *_ in _joins(control)] == [case for case, *_ in _joins(engine)]
    assert engine._python_state == control._python_state


def test_an_engine_whose_objects_use_catalogues_needs_them(tmp_path):
    objects = {"item": {"created_by": "Make", "attributes": {"product": {"pick": "product"}}}}
    settings = json.loads(_MODEL.with_name("rework_loop_limited.json").read_text())
    settings["objects"] = objects
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings))
    spec = ProcessSpec("Warehouse", str(_MODEL), str(path), 1)
    with pytest.raises(ValueError, match=r"Warehouse: its object types use catalogues \['product'\], so the engine "
                                         r"needs its organization, with its catalogues and timetable"):
        ProsimosEngine(spec, _START, seed=1, organization=Organization("Shop", [spec], _PRODUCTS))


_PRICE = {"type": "discrete", "values": [{"key": 10, "value": 0.5}, {"key": 25, "value": 0.5}]}


def _of_types(order_attributes, *, item_created_by="Make", item_attributes=None):
    """An order, single, and three items, each created at its element; the order declared first."""
    return {"order": {"created_by": "Make", "single": True, "attributes": order_attributes},
            "item": {"created_by": item_created_by, "quantity": 3,
                     "attributes": item_attributes if item_attributes is not None else {"price": _PRICE}}}


def _order(records):
    [order] = [row for row in records.values() if row.object_type == "order"]
    return order


def test_of_sees_the_objects_created_at_the_same_element_whatever_the_declaration_order(tmp_path):
    engine = _engine(tmp_path, _of_types({"price": {"sum": "price", "of": "item", "initial": 5.00},
                                          "lines": {"count": "price", "of": "item"},
                                          "dearest": {"max": "price", "of": "item"}}))
    engine.step()
    due = engine.next_event_time()
    records = _run(engine)
    prices = [row.values["price"] for row in records.values() if row.object_type == "item"]
    assert len(prices) == 3 and set(prices) <= {10, 25}
    order = _order(records)
    # computed at the order's creation, so set then
    assert order.attributes == [("price", 5.00 + sum(prices), due), ("lines", 3, due), ("dearest", max(prices), due)]


def test_of_is_computed_once_at_creation_and_over_no_objects_gives_initial(tmp_path):
    # the order is made at Make, before Inspect makes the items: it holds none then, and later items change nothing
    engine = _engine(tmp_path, _of_types({"price": {"sum": "price", "of": "item", "initial": 5.00},
                                          "lines": {"count": "price", "of": "item"},
                                          "cheapest": {"min": "price", "of": "item", "initial": 0}},
                                         item_created_by="Inspect"))
    records = _run(engine)
    assert sum(row.object_type == "item" for row in records.values()) >= 3
    assert _order(records).values == {"price": 5.00, "lines": 0, "cheapest": 0}


@pytest.mark.parametrize("function", ["min", "max"])
def test_min_or_max_over_no_values_without_initial_is_left_unset_with_one_warning(tmp_path, function):
    # two orders, one per case, neither holding an item when it is made
    order = {"extreme": {function: "price", "of": "item"}, "price": {"sum": "price", "of": "item"}}
    engine = _engine(tmp_path, _of_types(order, item_created_by="Inspect"), cases=2)
    orders = [row for row in _run(engine).values() if row.object_type == "order"]
    assert [row.values for row in orders] == [{"price": 0}, {"price": 0}]
    warnings = [warning for warning in engine.finish().warnings if "to take the" in warning]
    assert warnings == [f"case 0 at Make: no item with a number price to take the {function} of; the order's extreme "
                        f"is left unset"]


def test_objects_without_the_value_are_skipped(tmp_path):
    # the items copy a price the case doesn't have, so none of them has one
    engine = _engine(tmp_path, _of_types({"price": {"sum": "price", "of": "item", "initial": 5.00},
                                          "lines": {"count": "price", "of": "item"}},
                                         item_attributes={"price": {"copy": "unit_price"}, "color": _COLOR}))
    records = _run(engine)
    assert _order(records).values == {"price": 5.00, "lines": 0}
    counted = {"colors": {"count": "color", "of": "item"}, "price": {"sum": "color", "of": "item"}}
    colors = {"item": {"created_by": "Make", "quantity": 3, "attributes": {"color": _COLOR}},
              "order": {"created_by": "Make", "single": True, "attributes": counted}}
    # count counts every value; sum takes numbers only
    assert _order(_run(_engine(tmp_path, colors))).values == {"colors": 3, "price": 0}


def test_of_over_a_single_type_reads_its_plain_id(tmp_path):
    engine = _engine(tmp_path, {"box": {"created_by": "Make", "single": True, "attributes": {"price": _PRICE}},
                                "order": {"created_by": "Make", "single": True, "attributes": {
                                    "price": {"sum": "price", "of": "box", "initial": 1}}}})
    records = _run(engine)
    [box] = [row for row in records.values() if row.object_type == "box"]
    assert _order(records).values == {"price": 1 + box.values["price"]}


def test_an_object_with_a_pick_and_with_and_an_of_value_keeps_its_with_values(tmp_path):
    engine = _engine(tmp_path, {
        "item": {"created_by": "Make", "quantity": 3, "attributes": {"price": _PRICE}},
        "order": {"created_by": "Make", "single": True, "attributes": {
            "product": {"pick": "product", "with": {"list_price": "price"}},
            "price": {"sum": "price", "of": "item"}}}}, catalogues=_PRODUCTS)
    records = _run(engine)
    order = _order(records)
    prices = {f"Shop-product-{obj.id}": dict(obj.attributes)["price"] for obj in _PRODUCTS["product"]}
    items = sum(row.values["price"] for row in records.values() if row.object_type == "item")
    assert order.values == {"product": order.values["product"],
                                "list_price": prices[order.values["product"]], "price": items}
    assert list(order.values) == ["product", "list_price", "price"]


def test_a_list_object_keeps_its_entry_first_next_to_its_computed_values(tmp_path):
    engine = _engine(tmp_path, {"item": {"created_by": "Make", "quantity": {"list": "products", "as": "product"},
                                         "attributes": {"siblings": {"count": "product", "of": "item"},
                                                        "color": _COLOR}}})
    engine.step()
    engine._env.sim_setup.bpmn_graph.all_attributes[0]["products"] = ["Kindle", "iPad"]
    records = _run(engine)
    assert [(list(row.values), row.values["product"], row.values["siblings"])
            for row in records.values()] == [(["product", "siblings", "color"], "Kindle", 2),
                                             (["product", "siblings", "color"], "iPad", 2)]


def test_object_id_format_and_process_seed(tmp_path):
    objects = {"item": {"created_by": "Start", "quantity": 3}}

    def suffixes(process):
        ids = list(_run(_engine(tmp_path, objects, process=process)))
        assert len(ids) == 3
        assert all(re.fullmatch(rf"{process}-item-[0-9a-f]{{8}}", value) for value in ids)
        return [value[-8:] for value in ids]

    assert suffixes("Warehouse") != suffixes("Other")


def test_same_seed_reproduces_object_ids(tmp_path):
    objects = {"item": {"created_by": "Start", "quantity": 3}}
    ids = list(_run(_engine(tmp_path, objects, seed=7)))
    assert ids == list(_run(_engine(tmp_path, objects, seed=7)))
    assert ids != list(_run(_engine(tmp_path, objects, seed=8)))


def test_extra_id_draws_leave_other_draws_unchanged(tmp_path):
    objects = {"item": {"created_by": "Start", "quantity": {"between": [1, 3]},
                        "attributes": {"color": _COLOR, "weight": _WEIGHT, "product": {"pick": "product"}}}}

    def run(extra_draws):
        engine = _engine(tmp_path, objects, cases=12, catalogues=_PRODUCTS)
        for _ in range(extra_draws):
            engine._env._id_rng.getrandbits(32)
        records = _run(engine)
        return [(join.case_id, join.at, records[join.id].values) for join in engine._env.object_joins]

    assert run(0) == run(10)


def test_object_id_clash_is_redrawn(tmp_path, monkeypatch):
    engine = _engine(tmp_path, {"item": {"created_by": "Start"}}, cases=2)
    draws = iter([1, 1, 2])
    monkeypatch.setattr(engine._env._id_rng, "getrandbits", lambda bits: next(draws))
    records = _run(engine)
    assert len(records) == 2
    assert list(records) == [join.id for join in engine._env.object_joins]
    assert not list(draws)


def test_adding_a_process_preserves_object_ids(tmp_path):
    settings = json.loads(_MODEL.with_name("rework_loop_limited.json").read_text())
    settings["objects"] = {"item": {"created_by": "Start", "quantity": 3}}
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings))

    def ids(names):
        specs = [ProcessSpec(name, str(_MODEL), str(path), 1) for name in names]
        config = SimulationConfig([Organization("Shop", specs)], _START, seed=1)
        report = run.run_multiprocess_simulation(config)
        return [join.object_id for join in report.object_links["Warehouse"][0]]

    original = ids(["Warehouse"])
    assert len(original) == 3
    assert ids(["Other", "Warehouse"]) == original


def test_message_start_throw_and_end_create_at_pass_time(tmp_path):
    model = Path("testing_scripts/assets/messaging/tartu_warehouse.bpmn")
    settings = json.loads(model.with_suffix(".json").read_text())
    settings["messages"]["consume"][0]["copy"]["count"] = "count"
    settings["objects"] = {"order": {"created_by": "Start_Order", "quantity": {"case_attribute": "count"}},
                           "shipment": {"created_by": "Throw_Shipment"}, "receipt": {"created_by": "End"}}
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings))
    engine = ProsimosEngine(ProcessSpec("Warehouse", str(model), str(path)), _START, seed=3)
    engine.deliver(Message("OrderPlaced", {"order": "o1", "city": "Tartu", "count": 2}, "m1", "Sales"), _START)
    records = _run(engine)
    later = _START + timedelta(hours=1)
    assert [(element_id, at) for _, _, element_id, at in _joins(engine)] == [
        ("Start_Order", _START), ("Start_Order", _START), ("Throw_Shipment", later), ("End", later)]
