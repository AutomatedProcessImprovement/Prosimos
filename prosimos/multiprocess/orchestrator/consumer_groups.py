"""The consumer groups: which processes share each message (docs/orchestrator.md, "Message routing")."""
from prosimos.multiprocess.orchestrator.protocol import ORCHESTRATOR


def check_no_orchestrator(names):
    """No process is named orchestrator: the replies to quotes come from the orchestrator under that name."""
    if ORCHESTRATOR in names:
        raise ValueError(f"A process can't be named {ORCHESTRATOR}: the replies to quotes come from the "
                         f"orchestrator under that name")


def checked_consumer_groups(names, consumer_groups):
    """Checks the consumer groups: each process in exactly one; without groups, every process is its own group."""
    if consumer_groups is None:
        return {name: [name] for name in names}

    groups_of = {}
    for group, members in consumer_groups.items():
        for member in members:
            groups_of.setdefault(member, []).append(group)

    problems = []
    unknown = sorted(member for member in groups_of if member not in names)
    if unknown:
        problems.append(f"groups name unknown processes {unknown}")
    missing = sorted(name for name in names if name not in groups_of)
    if missing:
        problems.append(f"processes {missing} are in no group")
    repeated = {member: groups for member, groups in sorted(groups_of.items()) if len(groups) > 1}
    if repeated:
        problems.append(f"processes are listed more than once: {repeated}")
    if problems:
        raise ValueError("Invalid consumer_groups: " + "; ".join(problems))
    return consumer_groups
