"""
The Order Management example in the old form (testing_scripts/assets/order_management_old_form/README.md), for the
tests of the old form's settings.
"""
import dataclasses
from collections import defaultdict

from prosimos.orchestration.config import SimulationConfig

ASSETS = "testing_scripts/assets/order_management_old_form"
CONFIG = f"{ASSETS}/simulation.json"  # 2,000 orders, 1,450 packing rounds; seed 1


def order_management_config(orders=100, rounds=100):
    """The configuration with orders Sales cases and rounds Packaging cases."""
    config = SimulationConfig.from_json(CONFIG)
    cases = {"Sales": orders, "Packaging": rounds}
    [shop] = config.organizations  # with its catalogues and their changes
    return dataclasses.replace(config, organizations=[dataclasses.replace(shop, processes=[
        dataclasses.replace(spec, arrivals=cases.get(spec.name, spec.arrivals)) for spec in shop.processes])])


def package_items(report):
    """Package case id -> the case ids of the items it took, in the order it claimed them."""
    claimer = {record.message_id: record.claimers[0].object_id for record in report.message_records if record.claimers}
    picked = {message.id: message for message in report.published if message.type == "ItemPicked"}
    packages = defaultdict(list)
    for message_id, process, _ in report.claims:
        if process == "Packaging":
            packages[claimer[message_id]].append(picked[message_id].attributes["object_id"])
    return dict(packages)
