"""A case's values after each message it claimed, read from its engine: how the tests follow what a claim writes,
such as an append or an aggregate, from one claim to the next."""
import copy
from contextlib import contextmanager
from unittest import mock

from prosimos.multiprocess.orchestrator.protocol import Verdict
from prosimos.multiprocess.organization.prosimos_engine import ProsimosEngine


@contextmanager
def claimed_values(process):
    """A list that fills, while the block runs, with (case id, the case's values, time) after each message a case of
    process claimed."""
    claims, deliver = [], ProsimosEngine.deliver

    def recording(engine, message, now):
        verdict = deliver(engine, message, now)
        if verdict is Verdict.CLAIMED and engine._spec.name == process:
            values = engine._env.sim_setup.bpmn_graph.all_attributes
            claims.extend((case_id, copy.deepcopy(values[case_id]), now) for case_id, *_ in engine._env.claimed_by)
        return verdict

    with mock.patch.object(ProsimosEngine, "deliver", recording):
        yield claims


def history(claims, attribute):
    """(value, time as HH:MM) of attribute after each claim."""
    return [(values.get(attribute), when.strftime("%H:%M")) for _, values, when in claims]
