"""
Unknown keys (docs/orchestrator.md, docs/messaging.md): a key the configuration readers don't know is a load error,
naming the key, where it is and the allowed keys, since ignored, a misspelled key would change the run without any
message. One test per place, each with a misspelled key.
"""
import json
import time
from datetime import datetime

import pytest
import pytz

from prosimos.exceptions import InvalidSimScenarioException
from prosimos.multiprocess.messaging.parser.objects import parse_objects
from prosimos.multiprocess.messaging.parser.reading import parse_messages
from prosimos.multiprocess.organization.catalogue.checks import checked_catalogue
from prosimos.multiprocess.organization.catalogue.model import CataloguePool
from prosimos.multiprocess.organization.prosimos_engine import load_process
from prosimos.multiprocess.organization.settings import ProcessSpec
from prosimos.multiprocess.runner.config import SimulationConfig
from testing_scripts.multiprocess.messaging.object_helpers import management_settings
from testing_scripts.multiprocess.messaging.test_messaging_parser import (bpmn,  # noqa: F401 (bpmn is a fixture)
                                                                          consume, publish)
from testing_scripts.multiprocess.messaging.test_quote_load_errors import QUOTE
from testing_scripts.multiprocess.messaging.test_quote_settings import section as quote_section
from testing_scripts.multiprocess.orchestrator_settings import (one_organization, read_configuration,
                                                                set_up_organizations, write_configuration)

START = pytz.utc.localize(datetime(2024, 1, 1, 9))
OM_SALES = "testing_scripts/assets/order_management/sales.bpmn"


def _config_rejected(tmp_path, message, change):
    """Order Management, simulation.json and Shop's file, after change(top, shop) changed the configuration's
    top-level keys and Shop's settings, is rejected with message."""
    top, organizations = read_configuration(management_settings(tmp_path))
    change(top, organizations["Shop"])
    path = write_configuration(tmp_path, organizations, **top)
    with pytest.raises(ValueError, match=message):
        set_up_organizations(SimulationConfig.from_json(path))


def _inline_rejected(tmp_path, message, change):
    """As _config_rejected, with Shop written inline in simulation.json."""
    top, organizations = read_configuration(management_settings(tmp_path))
    change(top, organizations["Shop"])
    path = tmp_path / "simulation.json"
    path.write_text(json.dumps({"organizations": [{"name": "Shop", **organizations["Shop"]}], **top}))
    with pytest.raises(ValueError, match=message):
        set_up_organizations(SimulationConfig.from_json(path))


# simulation.json

def test_the_top_level(tmp_path):
    def misspelled(top, shop):
        top["sead"] = top.pop("seed")

    _config_rejected(tmp_path, r"simulation.json: top level: unknown key 'sead'; allowed: consumer_groups, "
                               r"load_balancing, organizations, seed, start_time$", misspelled)


def test_processes_belong_to_an_organization_not_to_the_top_level(tmp_path):
    def at_the_top_level(top, shop):
        top["processes"] = shop.pop("processes")

    _config_rejected(tmp_path, r"simulation.json: top level: unknown key 'processes'; allowed: consumer_groups, "
                               r"load_balancing, organizations, seed, start_time$", at_the_top_level)


def test_an_organization_entry(tmp_path):
    # an organization written inline in simulation.json; in its own file, the file's top level (see
    # test_organization_files.py)
    def misspelled(top, shop):
        shop["proceses"] = shop.pop("processes")

    _inline_rejected(tmp_path, r"simulation.json: organizations\[0\]: unknown key 'proceses'; allowed: "
                               r"catalogue_access, catalogue_changes, catalogues, name, processes$", misspelled)


def test_a_process_entry(tmp_path):
    def misspelled(top, shop):
        shop["processes"][2]["json_pth"] = shop["processes"][2].pop("json_path")

    _config_rejected(tmp_path, r"processes\[2\]: unknown key 'json_pth'; allowed: arrivals, bpmn_path, json_path, name, "
                               r"references$", misspelled)


@pytest.mark.parametrize("key, value", [("object_type", "package"), ("qualifier", "packs"),
                                        ("qualifier_by_activity", {"Pack": "packs"}), ("ocel_attributes", [])])
def test_the_keys_that_gave_a_process_one_object_type_are_unknown(tmp_path, key, value):
    def given(top, shop):
        shop["processes"][2][key] = value

    _config_rejected(tmp_path, rf"processes\[2\]: unknown key '{key}'; allowed: arrivals, bpmn_path, json_path, name, "
                               r"references$", given)


def test_an_object_of_a_listed_catalogue(tmp_path):
    def misspelled(top, shop):
        customers = shop["catalogues"]["customer"]
        customers[2]["attribute"] = {}

    _config_rejected(tmp_path, r"shop\.json: catalogues.customer\[2\]: unknown key 'attribute'; allowed: attributes, "
                               r"id$", misspelled)


def test_a_pool(tmp_path):
    def misspelled(top, shop):
        shop["catalogues"]["customer"] = {"size": 10, "atributes": []}

    _config_rejected(tmp_path, r"shop\.json: catalogues.customer: unknown key 'atributes'; allowed: attributes, size$",
                     misspelled)


def test_count_is_no_key_of_a_pool(tmp_path):
    # size says how many objects a pool has
    def counted(top, shop):
        shop["catalogues"]["customer"] = {"count": 10, "attributes": []}

    _config_rejected(tmp_path, r"shop\.json: catalogues.customer: unknown key 'count'; allowed: attributes, "
                               r"size$", counted)


def test_a_catalogue_change(tmp_path):
    def misspelled(top, shop):
        shop["catalogue_changes"] = [{"catalogue": "product", "attribute": "price",
                                                          "every": {"days": 60}, "multiply": 1.03, "rond": 2}]

    _config_rejected(tmp_path, r"shop\.json: catalogue_changes\[0\]: unknown key 'rond'; allowed: add, at, "
                               r"attribute, catalogue, every, multiply, objects, round, set$", misspelled)


def test_the_period_of_a_catalogue_change(tmp_path):
    def misspelled(top, shop):
        shop["catalogue_changes"] = [{"catalogue": "product", "attribute": "price",
                                                          "every": {"day": 60}, "multiply": 1.03}]

    _config_rejected(tmp_path, r"shop\.json: catalogue_changes\[0\].every: unknown key 'day'; allowed: days, "
                               r"hours, weeks$", misspelled)


def test_a_reference(tmp_path):
    def misspelled(top, shop):
        reference = shop["processes"][0]["references"][1]
        reference["quantty"] = reference.pop("quantity")
        reference["wth"] = reference.pop("with")

    _config_rejected(tmp_path, r"processes\[0\].references\[1\]: unknown keys 'quantty', 'wth'; allowed: as, "
                               r"catalogue, pick, quantity, with$", misspelled)

def test_count_is_no_key_of_a_reference(tmp_path):
    # quantity says how many objects a pick chooses
    def counted(top, shop):
        shop["processes"][0]["references"][0]["count"] = 2

    _config_rejected(tmp_path, r"processes\[0\].references\[0\]: unknown key 'count'; allowed: ", counted)


def test_a_pick_object(tmp_path):
    def misspelled(top, shop):
        shop["processes"][0]["references"][0]["pick"] = {"weight": {"c1": 1}}

    _config_rejected(tmp_path, r"processes\[0\].references\[0\].pick: unknown key 'weight'; allowed: weights$",
                     misspelled)


def test_new_share_is_no_key_of_a_pick(tmp_path):
    def sharing(top, shop):
        shop["processes"][0]["references"][0]["pick"] = {"new_share": 0.3}

    _config_rejected(tmp_path, r"processes\[0\].references\[0\].pick: unknown key 'new_share'; allowed: weights$",
                     sharing)


def test_catalogues_and_references_are_keys_of_a_process_not_of_the_top_level(tmp_path):
    def at_the_top_level(top, shop):
        top["references"] = shop["processes"][0].pop("references")

    _config_rejected(tmp_path, r"simulation.json: top level: unknown key 'references'; allowed: ", at_the_top_level)


def test_a_reference_names_no_process_its_entry_is_its_process(tmp_path):
    def naming_its_process(top, shop):
        shop["processes"][0]["references"][0]["process"] = "Sales"

    _config_rejected(tmp_path, r"processes\[0\].references\[0\]: unknown key 'process'; allowed: ", naming_its_process)


# the messages section

def _messages_rejected(section, bpmn_path, message):
    with pytest.raises(InvalidSimScenarioException, match=message):
        parse_messages(section, bpmn_path, {"items", "city"}, object_types=("order",), single_types=("order",))


def test_a_publish_entry(bpmn):
    _messages_rejected(publish(atributes=["order"]), bpmn,
                       r"messages.publish\[0\]: unknown key 'atributes'; allowed: attributes, deadline, event_id, "
                       r"fan_in, fan_out, object_attributes, quote, same, type$")


@pytest.mark.parametrize("section, where", [(publish(count=3), r"messages.publish\[0\]"),
                                            (consume(count=3), r"messages.consume\[0\]")])
def test_count_is_no_key_of_a_message_entry(bpmn, section, where):
    # fan_out says how many messages a publish entry sends
    _messages_rejected(section, bpmn, rf"{where}: unknown key 'count'; allowed: ")


def test_a_consume_entry(bpmn):
    _messages_rejected(consume(colect="all"), bpmn,
                       r"messages.consume\[0\]: unknown key 'colect'; allowed: aggregate, append, capacity, collect, "
                       r"condition, copy, event_id, object_attributes, objects, same, type$")


@pytest.mark.parametrize("section, where", [(publish, r"messages.publish\[0\]"), (consume, r"messages.consume\[0\]")])
@pytest.mark.parametrize("key, value", [("qualifier", "order"), ("carry", True), ("o2o", "comprises")])
def test_the_keys_that_linked_the_two_ends_of_a_message_are_unknown(bpmn, section, where, key, value):
    _messages_rejected(section(**{key: value}), bpmn, rf"{where}: unknown key '{key}'; allowed: ")


def test_a_fan_out_object(bpmn):
    _messages_rejected(publish(fan_out={"case_atribute": "items"}), bpmn,
                       r"messages.publish\[0\].fan_out: unknown key 'case_atribute'; allowed: as, case_attribute, list$")


def test_a_collect_object(bpmn):
    _messages_rejected(consume(collect={"vale": 3}), bpmn,
                       r"messages.consume\[0\].collect: unknown key 'vale'; allowed: case_attribute, max, min$")


def test_a_capacity_object(bpmn):
    _messages_rejected(consume(capacity={"atribute": "seats"}), bpmn,
                       r"messages.consume\[0\].capacity: unknown key 'atribute'; allowed: attribute, max, min$")


def test_fan_out_on_a_consume_entry_keeps_its_own_reason(bpmn):
    _messages_rejected(consume(fan_out=2), bpmn, r"fan_out is only for publish entries")


# a process's JSON settings

SALES = "testing_scripts/assets/order_management/sales"


def _settings_rejected(tmp_path, message, change):
    with open(f"{SALES}.json") as file:
        settings = json.load(file)
    change(settings)
    (tmp_path / "sales.json").write_text(json.dumps(settings))
    with pytest.raises(ValueError, match=message):
        load_process(f"{SALES}.bpmn", str(tmp_path / "sales.json"), 1, START)


def test_the_top_level_of_a_processs_settings(tmp_path):
    def misspelled(settings):
        settings["mesages"] = settings.pop("messages")

    _settings_rejected(tmp_path, r"sales.json: top level: unknown key 'mesages'; allowed: arrival_time_calendar, "
                                 r"arrival_time_distribution, .*, case_attributes, .*, messages, .*$", misspelled)


# Prosimos's own names for what the configuration names after objects are no keys of it

def test_total_cases_is_no_key_of_a_process_entry(tmp_path):
    def prosimos_name(top, shop):
        shop["processes"][0]["total_cases"] = shop["processes"][0].pop("arrivals")

    _config_rejected(tmp_path, r"processes\[0\]: unknown key 'total_cases'; allowed: arrivals, ", prosimos_name)


def test_carry_links_is_no_key_of_a_process_entry(tmp_path):
    # carry is set on the message entry whose links it passes on
    def on_the_process(top, shop):
        shop["processes"][0]["carry_links"] = True

    _config_rejected(tmp_path, r"processes\[0\]: unknown key 'carry_links'; allowed: arrivals, ", on_the_process)


def test_case_attribute_is_no_key_of_a_reference(tmp_path):
    def prosimos_name(top, shop):
        shop["processes"][0]["references"][0]["case_attribute"] = "customer"

    _config_rejected(tmp_path, r"processes\[0\].references\[0\]: unknown key 'case_attribute'; allowed: as, ",
                     prosimos_name)


# case values are case attributes, as in Prosimos: object_attributes and object_attribute are no keys for them

def test_object_attributes_is_no_section_of_a_processs_settings(tmp_path):
    def old_name(settings):
        settings["object_attributes"] = settings.pop("case_attributes")

    _settings_rejected(tmp_path, r"sales.json: top level: unknown key 'object_attributes'; allowed: ", old_name)


@pytest.mark.parametrize("section, where", [
    (publish(fan_out={"object_attribute": "items"}), r"messages.publish\[0\].fan_out"),
    (publish(fan_in={"object_attribute": "items"}, same=["order"]), r"messages.publish\[0\].fan_in"),
    (consume(collect={"object_attribute": "items"}), r"messages.consume\[0\].collect"),
    (consume(collect={"min": {"object_attribute": "items"}}), r"messages.consume\[0\].collect.min"),
    (consume(condition=[[{"attribute": "order_id", "comparison": "=", "object_attribute": "order_id"}]]),
     r"messages.consume\[0\].condition\[0\]\[0\]"),
    (quote_section(**{**QUOTE, "quantity": {"object_attribute": "items"}}), r"messages.publish\[0\].quote.quantity"),
    (quote_section(**{**QUOTE, "quantity": 2, "within": {"days": {"object_attribute": "items"}}}),
     r"messages.publish\[0\].quote.within.days"),
])
def test_object_attribute_is_no_key_of_the_messages_section(bpmn, section, where):
    _messages_rejected(section, bpmn, rf"{where}: unknown key 'object_attribute'; allowed: ")


def test_object_attribute_is_no_key_of_an_object_types_quantity():
    with pytest.raises(InvalidSimScenarioException, match=r"unknown key 'object_attribute'; allowed: as, between, "
                                                           r"case_attribute, list, weights"):
        parse_objects({"order": {"quantity": {"object_attribute": "items"}}}, OM_SALES, "Sales")


def test_object_attribute_is_no_key_of_a_references_quantity(tmp_path):
    with pytest.raises(ValueError, match=r"processes\[0\].references\[1\].quantity: unknown key 'object_attribute'; "
                                         r"allowed: case_attribute$"):
        top, organizations = read_configuration(management_settings(tmp_path))
        organizations["Shop"]["processes"][0]["references"][1]["quantity"] = {"object_attribute": "items"}
        set_up_organizations(SimulationConfig.from_json(write_configuration(tmp_path, organizations, **top)))


def test_case_id_is_no_reserved_name_of_a_message(bpmn):
    _messages_rejected(publish(attributes=["case_id", "city"]), bpmn,
                       r"messages.publish\[0\]: 'case_id' not declared as a case, global or event attribute")


def test_object_id_is_no_reserved_name_of_a_message(bpmn):
    _messages_rejected(publish(attributes=["object_id", "city"]), bpmn,
                       r"messages.publish\[0\]: 'object_id' not declared as a case, global or event attribute")


@pytest.mark.parametrize("key, entry", [
    ("copy", {"object_id": "order_id"}),
    ("append", {"object_id": "order_id"}),
    ("aggregate", {"object_id": {"sum": "weight"}}),
])
def test_a_consume_entry_may_set_a_case_attribute_named_object_id(bpmn, key, entry):
    [point] = parse_messages(consume(**{key: entry}), bpmn, {"items", "city"}).consume

    assert [target for target, *_ in getattr(point, key)] == ["object_id"]


@pytest.mark.parametrize("section, sent_as", [
    (publish(fan_out={"list": "items", "as": "object_id"}), lambda point: point.fan_out_as),
    (quote_section(**{**QUOTE, "quantity": {"list": "items", "as": "object_id"}}),
     lambda point: point.quote.quantity_as),
], ids=["fan_out", "quantity"])
def test_a_list_entry_may_be_sent_as_object_id(bpmn, section, sent_as):
    [point, *_] = parse_messages(section, bpmn, {"items", "order"}, single_types=("order",)).publish

    assert sent_as(point) == "object_id"


# duplicate ids

def test_a_pool_of_100000_passes_the_catalogue_check_well_under_a_second():
    assets = "testing_scripts/assets/order_management"
    specs = [ProcessSpec(name, f"{assets}/{name.lower()}.bpmn", f"{assets}/{name.lower()}.json")
             for name in ("Sales", "Warehouse", "Packaging")]

    started = time.perf_counter()
    [organization] = one_organization(specs, {"customer": CataloguePool(100_000, ())})
    checked_catalogue(organization)

    assert time.perf_counter() - started < 0.5
