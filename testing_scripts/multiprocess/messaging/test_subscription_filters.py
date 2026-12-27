"""
subscriptions() gives each message type a process consumes its filter: the alternatives of all its consume entries
of that type, each kept to its terms with a fixed value (a message attribute, or source, compared with a value). A
term against a case attribute, object types included, stays in the process; an entry without a condition, or an
alternative without a fixed term, lets every message through.
"""
from datetime import datetime, timezone

from prosimos.multiprocess.messaging.model import ConditionTerm, ConsumePoint, MessagingModel
from prosimos.multiprocess.orchestrator.protocol import Filter, FixedTerm
from prosimos.multiprocess.organization.prosimos_engine import ProsimosEngine
from prosimos.multiprocess.organization.settings import ProcessSpec

ROUTING = "testing_scripts/assets/order_routing"
TARTU = ConditionTerm("city", "=", "Tartu")
TAPA = ConditionTerm("city", "=", "Tapa")
NARVA = ConditionTerm("city", "=", "Narva")
SAME_ORDER = ConditionTerm("order", "=", case_attribute="order")  # order: an object type of the process


def _filters(*entries):
    """The filters of a process with one consume entry per (message type, condition)."""
    return MessagingModel(consume=tuple(ConsumePoint(f"Catch_{number}", message_type, condition)
                                        for number, (message_type, condition) in enumerate(entries))).subscriptions()


def _fixed(term):
    return FixedTerm(term.attribute, term.comparison, term.value)


def test_one_entry_gives_its_alternatives():
    assert _filters(("OrderPlaced", ((TARTU,), (TAPA,)))) == {
        "OrderPlaced": Filter(((_fixed(TARTU),), (_fixed(TAPA),)))}


def test_two_entries_of_a_type_give_the_alternatives_of_both():
    assert _filters(("OrderPlaced", ((TARTU,),)), ("OrderPlaced", ((NARVA,), (TARTU,)))) == {
        "OrderPlaced": Filter(((_fixed(TARTU),), (_fixed(NARVA),)))}


def test_an_entry_without_a_condition_lets_every_message_through():
    assert _filters(("OrderPlaced", None)) == {"OrderPlaced": Filter()}
    assert _filters(("OrderPlaced", ((TARTU,),)), ("OrderPlaced", None)) == {"OrderPlaced": Filter()}
    assert Filter().lets_everything_through


def test_a_term_against_the_case_stays_in_the_process_and_the_fixed_terms_go_into_the_filter():
    weight = ConditionTerm("weight", "in", [0, 10])
    filters = _filters(("ItemReady", ((SAME_ORDER, TARTU, weight), (NARVA,))))

    assert filters == {"ItemReady": Filter(((_fixed(TARTU), _fixed(weight)), (_fixed(NARVA),)))}
    assert not filters["ItemReady"].lets_everything_through


def test_only_terms_against_the_case_let_every_message_through():
    assert _filters(("ItemReady", ((SAME_ORDER,),))) == {"ItemReady": Filter()}
    # one alternative without a fixed term is enough
    assert _filters(("ItemReady", ((TARTU,), (SAME_ORDER,)))) == {"ItemReady": Filter()}


def test_a_term_on_the_source_with_a_fixed_value_goes_into_the_filter_and_one_against_the_case_stays():
    from_tartu = ConditionTerm("source", "=", "TartuWarehouse")
    shipped_by = ConditionTerm("source", "=", case_attribute="shipped_by")

    assert _filters(("Delivered", ((from_tartu, shipped_by),))) == {"Delivered": Filter(((_fixed(from_tartu),),))}


def test_each_type_gets_its_own_filter_in_type_name_order():
    filters = _filters(("Shipment", ((SAME_ORDER,),)), ("OrderPlaced", ((TARTU,),)))

    assert list(filters) == ["OrderPlaced", "Shipment"]
    assert filters == {"OrderPlaced": Filter(((_fixed(TARTU),),)), "Shipment": Filter()}


def test_a_prosimos_engine_subscribes_with_its_models_filters():
    start = datetime(2024, 1, 1, 9, tzinfo=timezone.utc)
    tartu = ProsimosEngine(ProcessSpec("TartuWarehouse", f"{ROUTING}/tartu_warehouse.bpmn",
                                       f"{ROUTING}/tartu_warehouse.json"), start, seed=1)
    sales = ProsimosEngine(ProcessSpec("Sales", f"{ROUTING}/sales.bpmn", f"{ROUTING}/sales.json", 1), start, seed=1)

    assert tartu.subscriptions() == {"OrderPlaced": Filter(((FixedTerm("city", "=", "Tartu"),),
                                                            (FixedTerm("city", "=", "Tapa"),)))}
    # Sales takes the Shipment of its own order: a term against the case
    assert sales.subscriptions() == {"Shipment": Filter()}
    tartu.finish()
    sales.finish()
