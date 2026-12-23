"""The 'messages' section of a process's JSON settings (docs/messaging.md): one test per rule."""
import csv
import json
import re
from datetime import datetime

import pytest
import pytz

from prosimos.exceptions import InvalidSimScenarioException
from prosimos.messaging.model import ConditionTerm, ConsumePoint, MessagingModel, PublishPoint
from prosimos.messaging.parser.reading import declared_attributes, parse_messages
from prosimos.orchestration.config import ProcessSpec, SimulationConfig
from prosimos.orchestration.prosimos_engine import load_process
from prosimos.orchestration.simulation import run_multiprocess_simulation
from testing_scripts.multiprocess.messaging.object_helpers import joined
from testing_scripts.multiprocess.orchestrator_settings import one_organization

EVENTS = {
    "Start": '<bpmn:startEvent id="Start"/>',
    "Start_Message": '<bpmn:startEvent id="Start_Message"><bpmn:messageEventDefinition/></bpmn:startEvent>',
    "Place_Order": '<bpmn:task id="Place_Order"/>',
    "Throw_OrderPlaced": '<bpmn:intermediateThrowEvent id="Throw_OrderPlaced"><bpmn:messageEventDefinition/></bpmn:intermediateThrowEvent>',
    "Throw_Plain": '<bpmn:intermediateThrowEvent id="Throw_Plain"/>',
    "Catch_Shipment": '<bpmn:intermediateCatchEvent id="Catch_Shipment"><bpmn:messageEventDefinition/></bpmn:intermediateCatchEvent>',
    "Catch_Reminder": '<bpmn:intermediateCatchEvent id="Catch_Reminder"><bpmn:messageEventDefinition/></bpmn:intermediateCatchEvent>',
    "Timer_Cancel": '<bpmn:intermediateCatchEvent id="Timer_Cancel"><bpmn:timerEventDefinition/></bpmn:intermediateCatchEvent>',
    "End_Closed": '<bpmn:endEvent id="End_Closed"><bpmn:messageEventDefinition/></bpmn:endEvent>',
    "Catch_Merged": '<bpmn:intermediateCatchEvent id="Catch_Merged"><bpmn:messageEventDefinition/></bpmn:intermediateCatchEvent>',
    "End_Merged": '<bpmn:endEvent id="End_Merged"><bpmn:messageEventDefinition/></bpmn:endEvent>',
}
# one arrow into each catch and end event, except two into the *_Merged ones
ARROWS = [("Place_Order", target) for target in ("Catch_Shipment", "Catch_Reminder", "Timer_Cancel", "End_Closed",
                                                 "Catch_Merged", "Catch_Merged", "End_Merged", "End_Merged")]
DECLARED = {"city", "order"}  # attributes declared in the process's JSON settings
SHIPMENT_FOR_THIS_CASE = [[{"attribute": "order_id", "comparison": "=", "case_attribute": "order"}]]


@pytest.fixture
def bpmn(tmp_path):
    # not a runnable model: the section is checked against the kinds of events and their incoming arrows
    flows = "".join(f'<bpmn:sequenceFlow id="Flow_{index}" sourceRef="{source}" targetRef="{target}"/>'
                    for index, (source, target) in enumerate(ARROWS))
    path = tmp_path / "sales.bpmn"
    path.write_text('<bpmn:definitions xmlns:bpmn="http://www.omg.org/spec/BPMN/20100524/MODEL">'
                    f'<bpmn:process id="Sales">{"".join(EVENTS.values())}{flows}</bpmn:process></bpmn:definitions>')
    return path


def publish(event_id="Throw_OrderPlaced", type="OrderPlaced", **extra):
    return {"publish": [{"event_id": event_id, "type": type, **extra}]}


def consume(event_id="Catch_Shipment", type="Shipment", **extra):
    return {"consume": [{"event_id": event_id, "type": type, **extra}]}


def rejected(section, bpmn):
    with pytest.raises(InvalidSimScenarioException) as error:
        parse_messages(section, bpmn, DECLARED)
    return str(error.value)


def test_a_valid_section_is_parsed(bpmn):
    section = {
        "publish": [
            {"event_id": "Throw_OrderPlaced", "type": "OrderPlaced", "attributes": ["order", "city"]},
            {"event_id": "End_Closed", "type": "OrderClosed"},
        ],
        "consume": [
            {"event_id": "Catch_Shipment", "type": "Shipment", "condition": SHIPMENT_FOR_THIS_CASE},
            {"event_id": "Catch_Reminder", "type": "Shipment",
             "condition": [[{"attribute": "source", "comparison": "=", "value": "TartuWarehouse"}],
                           [{"attribute": "weight", "comparison": "in", "value": [0, 10]}]]},
        ],
    }

    model = parse_messages(section, bpmn, DECLARED)

    assert model.publish == (PublishPoint("Throw_OrderPlaced", "OrderPlaced", ("order", "city")),
                             PublishPoint("End_Closed", "OrderClosed", ()))
    assert model.consume[0] == ConsumePoint("Catch_Shipment", "Shipment",
                                            ((ConditionTerm("order_id", "=", case_attribute="order"),),))
    assert model.consume[1].condition[1] == (ConditionTerm("weight", "in", value=[0, 10]),)
    assert model.subscriptions() == ["Shipment"]


def test_a_consuming_point_without_a_condition_accepts_every_message(bpmn):
    assert parse_messages(consume(), bpmn, DECLARED).consume[0].condition is None


def test_no_section_gives_an_empty_model(bpmn):
    assert parse_messages(None, bpmn, DECLARED) == MessagingModel()
    assert MessagingModel().subscriptions() == []


def test_section_must_only_have_publish_and_consume(bpmn):
    assert "messages: unknown key 'subscribe'; allowed: consume, publish" in rejected(
        {"publish": [], "subscribe": []}, bpmn)


def test_event_id_must_exist_in_the_bpmn(bpmn):
    assert "'Throw_Typo' is not an element of the BPMN model" in rejected(publish("Throw_Typo"), bpmn)


@pytest.mark.parametrize("event_id, found", [
    ("Catch_Shipment", "a message intermediateCatchEvent"),
    ("Place_Order", "a task"),
    ("Throw_Plain", "an intermediateThrowEvent"),  # a throw event without a message definition
])
def test_publishing_needs_a_message_throw_or_end_event(bpmn, event_id, found):
    reason = rejected(publish(event_id), bpmn)

    assert f"{event_id!r} is {found}, expected an intermediate message throw event or a message end event" in reason


@pytest.mark.parametrize("event_id, found", [
    ("Throw_OrderPlaced", "a message intermediateThrowEvent"),
    ("End_Closed", "a message endEvent"),
    ("Timer_Cancel", "an intermediateCatchEvent"),  # a timer, not a message
])
def test_consuming_needs_a_message_catch_event(bpmn, event_id, found):
    reason = rejected(consume(event_id), bpmn)

    assert f"{event_id!r} is {found}, expected an intermediate message catch event" in reason


def test_a_plain_start_event_may_stand_next_to_a_message_start_event(bpmn):
    # the test model has a plain start event, the scheduled start, next to the message start event
    model = parse_messages(consume("Start_Message"), bpmn, DECLARED)

    assert [(point.event_id, point.starts_case) for point in model.consume] == [("Start_Message", True)]


def test_a_start_event_without_a_message_definition_cannot_start_cases(bpmn):
    assert "'Start' is a startEvent, expected an intermediate message catch event or a message start event" \
        in rejected(consume("Start"), bpmn)


@pytest.mark.parametrize("section", [publish(type=""), consume(type="   "), {"publish": [{"event_id": "Throw_OrderPlaced"}]}])
def test_type_must_be_non_empty(bpmn, section):
    assert "'type' must be a non-empty string" in rejected(section, bpmn)


def test_published_attributes_must_be_declared(bpmn):
    reason = rejected(publish(attributes=["order", "city", "cty", "zip"]), bpmn)

    assert reason.endswith("messages.publish[0]: 'cty', 'zip' not declared as a case, global or event attribute")


WAITS_ONCE = ("has 2 incoming arrows; a catch event that waits for a message takes exactly one, since a case waits "
              "there once (waiting and collect are counted per case and event): draw one catch event per path, or a "
              "gateway before")


def test_a_catch_event_that_waits_for_a_message_needs_exactly_one_incoming_arrow(bpmn):
    assert rejected(consume("Catch_Merged"), bpmn).endswith(f"'Catch_Merged' {WAITS_ONCE} Catch_Merged")


def test_a_message_end_event_may_have_several_incoming_arrows(bpmn):
    model = parse_messages(publish("End_Merged"), bpmn, DECLARED)

    assert [point.event_id for point in model.publish] == ["End_Merged"]


def test_published_attributes_must_be_names(bpmn):
    assert "'attributes' must be a list of attribute names" in rejected(publish(attributes="city"), bpmn)


@pytest.mark.parametrize("condition", [
    {"attribute": "order_id", "comparison": "=", "value": 1},  # a term, not a list of alternatives
    [{"attribute": "order_id", "comparison": "=", "value": 1}],  # one alternative, not a list of alternatives
    [],
    [[]],
])
def test_condition_must_be_a_list_of_alternatives_of_terms(bpmn, condition):
    assert "condition" in rejected(consume(condition=condition), bpmn)


@pytest.mark.parametrize("term, reason", [
    ({"comparison": "=", "value": 1}, "'attribute' must be a message attribute name or 'source'"),
    ({"attribute": "order_id", "comparison": "==", "value": 1}, "'comparison' must be one of =, !=, <, <=, >, >=, in"),
    ({"attribute": "order_id", "comparison": "="}, "give exactly one of 'value' and 'case_attribute'"),
    ({"attribute": "order_id", "comparison": "=", "value": 1, "case_attribute": "order"},
     "give exactly one of 'value' and 'case_attribute'"),
    ({"attribute": "weight", "comparison": "in", "case_attribute": "max_weight"}, "'in' needs a fixed 'value' [low, high]"),
    ({"attribute": "order_id", "comparison": "=", "value": 1, "attr": "x"}, "unknown key 'attr'; allowed: attribute, case_attribute, comparison, value"),
])
def test_condition_terms_use_the_branch_rule_format(bpmn, term, reason):
    assert reason in rejected(consume(condition=[[term]]), bpmn)


def test_the_engine_rejects_an_invalid_section_when_it_loads_a_model(tmp_path):
    # timer_with_task has a timer catch event, which can't consume messages
    with open("testing_scripts/assets/timer_with_task.json") as file:
        settings = json.load(file)
    settings["messages"] = consume("Event_056pdi5")
    json_path = tmp_path / "timer_with_task.json"
    json_path.write_text(json.dumps(settings))

    with pytest.raises(InvalidSimScenarioException, match="Event_056pdi5"):
        load_process("testing_scripts/assets/timer_with_task.bpmn", json_path, 1,
                     pytz.utc.localize(datetime(2024, 1, 1)))


def _load(tmp_path, bpmn_path, messages, **extra_settings):
    """Loads a model as the simulator does, with the test JSON settings plus the given sections."""
    with open("testing_scripts/assets/throw_events/two_tasks.json") as file:
        settings = json.load(file)
    settings.update(messages=messages, **extra_settings)
    json_path = tmp_path / "settings.json"
    json_path.write_text(json.dumps(settings))
    return load_process(bpmn_path, json_path, 1, pytz.utc.localize(datetime(2024, 1, 1)))


CITY = {"name": "city", "type": "discrete",
        "values": [{"key": "Tartu", "value": 0.5}, {"key": "Tallinn", "value": 0.5}]}


def test_a_model_publishing_an_undeclared_attribute_is_rejected(tmp_path):
    model = "testing_scripts/assets/throw_events/with_message_throw.bpmn"
    objects = {"order": {"created_by": "Throw", "single": True}}
    published = publish("Throw", attributes=["order", "city"])

    setup = _load(tmp_path, model, published, objects=objects, case_attributes=[CITY])
    assert setup.messaging.publish[0].attributes == ("order", "city")
    with pytest.raises(InvalidSimScenarioException, match="'city' not declared as a case, global or event attribute"):
        _load(tmp_path, model, published, objects=objects)


def test_declared_attributes_are_case_global_and_event_attributes():
    settings = {"case_attributes": [{"name": "city"}], "global_attributes": [{"name": "stock"}],
                "event_attributes": [{"event_id": "Task_A", "attributes": [{"name": "weight"}]}]}

    assert declared_attributes(settings) == {"city", "stock", "weight"}
    assert declared_attributes({}) == set()


def test_a_model_with_two_arrows_into_a_waiting_catch_event_is_rejected(tmp_path):
    with pytest.raises(InvalidSimScenarioException, match=f"'Catch' {re.escape(WAITS_ONCE)} Catch$"):
        _load(tmp_path, "testing_scripts/assets/messaging/two_arrows_into_catch.bpmn", consume("Catch"))


def test_a_message_end_event_with_two_arrows_publishes_once_per_token(tmp_path):
    # after an AND split into Task A and Task B, both arrows go into the message end event
    with open("testing_scripts/assets/throw_events/two_tasks.json") as file:
        settings = json.load(file)
    settings["objects"] = {"order": {"created_by": "Start", "single": True}}
    settings["messages"] = publish("End", attributes=["order"])
    (tmp_path / "settings.json").write_text(json.dumps(settings))
    spec = ProcessSpec("P", "testing_scripts/assets/messaging/two_arrows_into_end.bpmn",
                       str(tmp_path / "settings.json"), 20)
    config = SimulationConfig(one_organization([spec]), pytz.utc.localize(datetime(2024, 1, 1)), 1)

    report = run_multiprocess_simulation(config, tmp_path / "log.csv")

    ids = joined(report, "P", "order")
    with open(tmp_path / "log.csv") as file:
        task_ends = sorted((ids[int(row["case_id"])], datetime.fromisoformat(row["end_time"]))
                           for row in csv.DictReader(file))
    assert len(task_ends) == 40  # Task A and Task B of each of the 20 cases
    assert sorted((message.attributes["order"], message.time) for message in report.published) == task_ends


# carry: which later events of the case also link what an entry's messages link

def test_carry_is_true_or_a_list_of_activities_by_name_or_id(bpmn):
    model = parse_messages({**publish(qualifier="order", carry=True),
                            **consume(qualifier="shipment", carry=["Place_Order"])}, bpmn, DECLARED)

    assert model.publish[0].carry is True and model.consume[0].carry == ("Place_Order",)
    assert parse_messages(publish(), bpmn, DECLARED).publish[0].carry is False


def test_carry_may_name_a_message_event_whose_entry_has_a_qualifier(bpmn):
    model = parse_messages({**publish(qualifier="order"), **consume(qualifier="shipment", carry=["Throw_OrderPlaced"])},
                           bpmn, DECLARED)

    assert model.consume[0].carry == ("Throw_OrderPlaced",)


def test_carry_naming_a_message_event_without_a_qualifier_is_rejected(bpmn):
    # it writes no event, so the carried link would never appear
    message = "messages.consume[0]: carry names Throw_OrderPlaced, which writes no event: its entry has no qualifier"
    assert message in rejected({**publish(), **consume(qualifier="shipment", carry=["Throw_OrderPlaced"])}, bpmn)


def test_carry_without_a_qualifier_is_rejected(bpmn):
    assert "messages.publish[0]: carry needs a qualifier on the same entry; a carried link needs its role word" in \
        rejected(publish(carry=True), bpmn)


def test_carry_naming_an_unknown_activity_is_rejected(bpmn):
    message = "messages.consume[0]: carry names ['close order'], which are no tasks or message events of the process"
    assert message in rejected(consume(qualifier="shipment", carry=["close order"]), bpmn)


@pytest.mark.parametrize("carry", ["yes", 1, ["Place_Order", ""], [3], {"Place_Order": True}])
def test_carry_that_isnt_true_or_a_list_of_names_is_rejected(bpmn, carry):
    message = ("messages.publish[0]: 'carry' must be true or a list of activities (names or ids of tasks or message "
               "events)")
    assert message in rejected(publish(qualifier="order", carry=carry), bpmn)


@pytest.mark.parametrize("event", ["Catch_Shipment", "Start_Message"])
@pytest.mark.parametrize("fields, expected", [
    ({}, ()), ({"objects": []}, ()), ({"objects": ["order", "item"]}, ("order", "item")),
])
def test_reads_consume_objects(bpmn, event, fields, expected):
    (point,) = parse_messages(consume(event, **fields), bpmn, DECLARED).consume
    assert point.objects == expected


@pytest.mark.parametrize("objects, reason", [
    (None, "list"), ("order", "list"), ({}, "list"), ([None], "non-empty string"),
    ([""], "non-empty string"), ([" "], "non-empty string"), (["item", "item"], "'item' more than once"),
])
def test_invalid_consume_objects(bpmn, objects, reason):
    error = rejected(consume(objects=objects), bpmn)
    assert "messages.consume[0].objects" in error
    assert reason in error


@pytest.mark.parametrize("key, value", [
    ("objects", []), ("objects", ["item"]), ("object_attributes", {}), ("object_attributes", {"item": ["price"]}),
])
def test_consume_objects_conflicts_with_object_type(tmp_path, key, value):
    path = tmp_path / "settings.json"
    warehouse = "testing_scripts/assets/order_management_old_form/warehouse"
    with open(f"{warehouse}.json") as file:
        settings = json.load(file)
    settings["messages"]["consume"][0][key] = value
    path.write_text(json.dumps(settings))
    error = rf"Warehouse.*messages.consume\[0\].{key}.*object_type 'item'"
    with pytest.raises(InvalidSimScenarioException, match=error):
        load_process(f"{warehouse}.bpmn", path, None, pytz.utc.localize(datetime(2024, 1, 1)),
                     process="Warehouse", object_type="item")


@pytest.mark.parametrize("event", ["Catch_Shipment", "Start_Message"])
def test_reads_consume_object_attributes(bpmn, event):
    fields = {"item": ["weight", "price"], "order": ["price"], "customer": []}
    section = consume(event, objects=list(fields), object_attributes=fields, copy={"cost": "price"},
                      append={"prices": "price"}, aggregate={"total": {"sum": "price"}})
    (point,) = parse_messages(section, bpmn, DECLARED).consume
    assert point.object_attributes == (("item", ("weight", "price")), ("order", ("price",)), ("customer", ()))
    assert point.copy == (("cost", "price"),)
    assert point.append == (("prices", "price"),)
    assert point.aggregate == (("total", "sum", "price", None),)


@pytest.mark.parametrize("fields", [{}, {"object_attributes": {}}])
def test_consume_object_attributes_defaults_to_empty(bpmn, fields):
    (point,) = parse_messages(consume(**fields), bpmn, DECLARED).consume
    assert point.object_attributes == ()


@pytest.mark.parametrize("mapping, reason", [
    (None, "must map"), ([], "must map"), ({" ": []}, "type must be a non-empty string"),
    ({1: []}, "type must be a non-empty string"), ({"item": "price"}, "list of attribute names"),
    ({"item": [1]}, "non-empty string"), ({"item": [" "]}, "non-empty string"),
    ({"item": ["price", "price"]}, "'price' more than once"),
    ({"order": []}, "listed in this consume entry's 'objects'"),
])
def test_invalid_consume_object_attributes(bpmn, mapping, reason):
    error = rejected(consume(objects=["item"], object_attributes=mapping), bpmn)
    assert "messages.consume[0].object_attributes" in error
    assert reason in error
