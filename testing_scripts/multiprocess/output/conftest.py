"""The new-form Order Management run shared by the OCEL tests."""
import json

import pandas as pd
import pytest

from prosimos.orchestration.simulation import run_multiprocess_simulation
from testing_scripts.multiprocess.examples.test_order_management import order_management_config, package_items


@pytest.fixture(scope="session")
def management_run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("ocel")
    path = folder / "log.json"
    report = run_multiprocess_simulation(order_management_config(100), folder / "log.csv", ocel_out_path=path)
    log = pd.read_csv(folder / "log.csv", parse_dates=["end_time"])
    return report, log, json.loads(path.read_text()), path


@pytest.fixture(scope="session")
def packed_items(management_run):
    """Package object ID -> items claimed by its packing case."""
    report, *_ = management_run
    packages = {join.case_id: join.object_id for join in report.object_links["Packaging"][0]
                if join.object_type == "package"}
    return {packages[case]: items for case, items in package_items(report).items()}
