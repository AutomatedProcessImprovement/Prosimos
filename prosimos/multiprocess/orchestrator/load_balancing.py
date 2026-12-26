"""The load balancer: the order a consumer group's members are offered a message in (docs/orchestrator.md,
"Message routing")."""
import numbers
from random import Random
from typing import Dict, List, Optional, Union

POLICIES = ("preferred", "weighted")  # a group without one is offered in random order


def offer_order(policy: Optional[Dict[str, Union[Dict[str, float], List[str]]]], candidates: List[str],
                rng: Random) -> List[str]:
    """The order to offer candidates a message in, under their group's policy: None (random), {"weighted":
    {member: weight}} or {"preferred": [members]}. Draws come from rng, the orchestrator's own generator."""
    if policy is None:
        order = list(candidates)
        rng.shuffle(order)
        return order
    [(name, spec)] = policy.items()
    if name == "preferred":
        return [member for member in spec if member in candidates]
    return _weighted(spec, candidates, rng)


def _weighted(weights, candidates, rng):
    # a weight says how often a member is asked first: each draw is among those not asked yet
    left = [member for member in candidates if weights[member] > 0]
    order = []
    while left:
        [member] = rng.choices(left, [weights[member] for member in left])
        order.append(member)
        left.remove(member)
    never_first = [member for member in candidates if weights[member] == 0]
    rng.shuffle(never_first)
    return order + never_first


def checked_load_balancing(consumer_groups, load_balancing):
    """Checks each group's policy, {"weighted": {member: weight}} or {"preferred": [members]}; without
    load_balancing, every group is offered in random order."""
    if load_balancing is None:
        return {}
    if not isinstance(load_balancing, dict):
        raise ValueError(f"Invalid load_balancing: it must map consumer groups to a policy, got {load_balancing!r}")
    problems = []
    for group, policy in load_balancing.items():
        where = f"group {group!r}"
        if group not in consumer_groups:
            problems.append(f"{where} is no consumer group (groups: {sorted(consumer_groups)})")
            continue
        members = consumer_groups[group]
        if not isinstance(policy, dict) or len(policy) != 1:
            problems.append(f'{where} needs exactly one policy, {{"weighted": {{<member>: <weight>}}}} or '
                            f'{{"preferred": [<members>]}}, got {policy!r}')
            continue
        [(name, spec)] = policy.items()
        if name not in POLICIES:
            problems.append(f"{where}: unknown policy {name!r}; allowed: {', '.join(POLICIES)}")
        elif len(members) == 1:
            problems.append(f"{where} has one member, {members[0]}, so there is nothing to choose")
        elif name == "weighted":
            problems.extend(f"{where}: weighted {problem}" for problem in _weights_problems(members, spec))
        elif not (isinstance(spec, list) and sorted(spec, key=str) == sorted(members)):
            problems.append(f"{where}: preferred must list each member of the group once, {members}, got {spec!r}")
    if problems:
        raise ValueError("Invalid load_balancing: " + "; ".join(problems))
    return load_balancing


def _weights_problems(members, weights):
    if not isinstance(weights, dict):
        return [f"must map each member to its weight, got {weights!r}"]
    problems = []
    strangers = [name for name in weights if name not in members]
    if strangers:
        problems.append(f"names {strangers}, which are not members of the group {members}")
    missing = [member for member in members if member not in weights]
    if missing:
        problems.append(f"gives no weight to {missing}")
    invalid = {name: weight for name, weight in weights.items() if not (_is_number(weight) and weight >= 0)}
    if invalid:
        problems.append(f"weights must be numbers of at least 0, got {invalid}")
    elif weights and not any(weights.values()):
        problems.append("weights are all 0: no member would be asked first")
    return problems


def _is_number(value):
    return isinstance(value, numbers.Real) and not isinstance(value, bool)
