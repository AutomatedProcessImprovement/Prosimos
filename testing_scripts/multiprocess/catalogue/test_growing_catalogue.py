"""
Growing catalogues (docs/catalogue.md, "Growing"): a catalogue with only attributes starts empty,
and a reference that picks "new" creates an object for every case, or with new_share for that share of them,
the rest reusing one created so far.
"""
from collections import Counter

import pytest

from prosimos.orchestration.catalogue.model import GrowingCatalogue, NewShare
from prosimos.orchestration.catalogue.picks import NewPick
from prosimos.orchestration.config import SimulationConfig
from testing_scripts.multiprocess.catalogue.test_catalogue import config_with
from testing_scripts.multiprocess.catalogue.test_pick import PICKING, POOL, customers_of_cases, loans_config, run

CUSTOMERS = GrowingCatalogue(POOL.attributes)  # segment and credit_limit


def _created(ocel):
    return {obj["id"]: obj for obj in ocel["objects"] if obj["type"] == "customer"}


# new_share

def test_new_share_creates_in_its_share_and_reuses_uniformly():
    pick = NewPick("customer", "customer", 0.3, seed=1, process="P")

    values = [pick.get_next_value() for _ in range(30000)]

    assert values[0] == "customer-1"  # the first case always creates one
    assert round(len(set(values)) / 30000, 2) == 0.3 and pick.created == len(set(values))


@pytest.fixture(scope="module")
def share_run(tmp_path_factory):
    """2,000 loans, 30% of them creating a customer."""
    return run(loans_config(2000, CUSTOMERS, NewShare(0.3)), tmp_path_factory.mktemp("share"))


def test_reuse_picks_uniformly_among_those_created_so_far(share_run):
    # the first customers are reused most, since they are among the candidates longest
    report, _, _ = share_run

    orders = Counter(customers_of_cases(report, "Loans").values())

    first, last = sum(orders[f"customer-{number}"] for number in range(1, 51)), \
        sum(orders[f"customer-{number}"] for number in range(len(orders) - 49, len(orders) + 1))
    assert first > 3 * last


def test_the_same_seed_gives_the_same_objects(tmp_path):
    first, _, first_ocel = run(loans_config(300, CUSTOMERS, NewShare(0.3)), tmp_path, "first")
    again, _, again_ocel = run(loans_config(300, CUSTOMERS, NewShare(0.3)), tmp_path, "again")
    other, _, other_ocel = run(loans_config(300, CUSTOMERS, NewShare(0.3), seed=2), tmp_path, "other")

    assert customers_of_cases(first, "Loans") == customers_of_cases(again, "Loans")
    assert _created(first_ocel) == _created(again_ocel)
    assert customers_of_cases(first, "Loans") != customers_of_cases(other, "Loans")
    assert _created(first_ocel) != _created(other_ocel)


# load errors

GROWING = {"customer": {"attributes": []}}
SALES = r"organizations\[0\].processes\[0\].references"


def test_a_growing_catalogue_reads_from_attributes_without_a_count(tmp_path):
    path = config_with(tmp_path, catalogues=GROWING, references={"Sales": [{**PICKING, "pick": {"new_share": 0.3}}]})

    config = SimulationConfig.from_json(path)
    [sales] = [spec for spec in config.processes if spec.name == "Sales"]

    assert config.organizations[0].catalogues == {"customer": GrowingCatalogue()}
    assert sales.references[0].pick == NewShare(0.3)


def _rejected(tmp_path, message, catalogues=None, references=None):
    """The Order Management configuration whose only catalogues are those of Sales, GROWING by default, and whose only
    references are those of Sales, a "new" pick of its customer by default, is rejected with message."""
    path = config_with(tmp_path, catalogues=catalogues or GROWING,
                       references={"Sales": references or [{**PICKING, "pick": "new"}]})
    with pytest.raises(ValueError, match=message):
        SimulationConfig.from_json(path)


def test_uniform_or_weights_on_a_growing_catalogue_are_rejected(tmp_path):
    _rejected(tmp_path, rf"{SALES}\[0\] picks from growing catalogue 'customer', which only takes \"new\"",
              references=[{**PICKING, "pick": "uniform"}])


@pytest.mark.parametrize("catalogue", [{"customer": [{"id": "c1"}]}, {"customer": {"size": 10}}])
def test_new_on_a_listed_catalogue_or_a_pool_is_rejected(tmp_path, catalogue):
    _rejected(tmp_path, rf"{SALES}\[0\] picks \"new\" or new_share from catalogue 'customer', which is no growing",
              catalogues=catalogue)


@pytest.mark.parametrize("share", [0, -0.1, 1.5, "0.3", True, None])
def test_a_new_share_not_above_0_and_at_most_1_is_rejected(tmp_path, share):
    _rejected(tmp_path, rf"{SALES}\[0\] new_share must be a number above 0 and at most 1",
              references=[{**PICKING, "pick": {"new_share": share}}])


def test_a_growing_catalogue_that_no_reference_creates_from_is_rejected(tmp_path):
    _rejected(tmp_path, r"growing catalogue 'customer' needs exactly one reference that creates its objects .*got 0",
              references=[PICKING])


def test_two_references_creating_from_one_growing_catalogue_are_rejected(tmp_path):
    _rejected(tmp_path, rf"growing catalogue 'customer' has more than one reference that creates its objects .*: "
                        rf"{SALES}\[0\], {SALES}\[1\]; one creates them, the others learn their ids from messages",
              references=[{**PICKING, "pick": "new"}, {"object_attribute": "buyer", "catalogue": "customer", "pick": "new"}])


def test_a_second_process_of_the_organization_creating_from_its_growing_catalogue_is_rejected(tmp_path):
    # Sales creates the customers; Packaging, of the same organization, would create its own under the same ids
    path = config_with(tmp_path, catalogues=GROWING,
                       references={"Sales": [{**PICKING, "pick": "new"}],
                                   "Packaging": [{"object_attribute": "recipient", "catalogue": "customer",
                                                  "pick": {"new_share": 0.5}}]})

    with pytest.raises(ValueError, match=r"growing catalogue 'customer' has more than one reference that creates its "
                                         r'objects \("new" or new_share\): organizations\[0\].processes\[0\].references'
                                         r"\[0\], organizations\[0\].processes\[2\].references\[0\]; one creates them, "
                                         r"the others learn their ids from messages"):
        SimulationConfig.from_json(path)


def test_ids_like_those_a_growing_catalogue_creates_are_rejected(tmp_path):
    _rejected(tmp_path, r"catalogue ids look like the ids growing catalogue 'customer' creates \(customer-<number>\): "
                        r"\['customer-2'\]",
              catalogues={**GROWING, "vips": [{"id": "customer-2"}, {"id": "customer-x"}]})


def test_growing_catalogue_attributes_prosimos_cant_parse_are_rejected(tmp_path):
    _rejected(tmp_path, r"catalogue 'customer': attributes\[0\]: .*probabilities' sum should be equal to 1",
              catalogues={"customer": {"attributes": [
                  {"name": "segment", "type": "discrete", "values": [{"key": "retail", "value": 0.5}]}]}})
