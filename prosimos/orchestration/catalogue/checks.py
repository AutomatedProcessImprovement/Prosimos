"""The catalogue's load checks (docs/catalogue.md, "Errors and warnings")."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

from prosimos.case_attributes import CaseAttribute
from prosimos.control_flow_manager import BPMN
from prosimos.messaging.model import AGGREGATE_FUNCTIONS
from prosimos.messaging.parser.common import fail, is_number, is_whole_number
from prosimos.messaging.parser.objects import CopiedAttribute, PickedAttribute
from prosimos.messaging.parser.reading import writing_message_events
from prosimos.orchestration.catalogue.model import (CataloguePool, Computed, GrowingCatalogue, NewShare, QuantityFrom,
                                                    catalogue_ids)
from prosimos.simulation_properties_parser import parse_simulation_model


def _access_problems(where, organization):
    """What is wrong with an organization's catalogue_access: each entry names one of its catalogues and a non-empty
    list of its processes."""
    problems = []
    process_names = {spec.name for spec in organization.processes}
    for name, processes_allowed in organization.catalogue_access.items():
        if name not in organization.catalogues:
            problems.append(f"{where} names unknown catalogue {name!r}")
        elif not isinstance(processes_allowed, list) or not all(isinstance(process, str)
                                                                 for process in processes_allowed):
            problems.append(f"{where}.{name} must be a list of process names, got {processes_allowed!r}")
        elif not processes_allowed:
            problems.append(f"{where}.{name} is empty; leave catalogue {name!r} out to open it to every process")
        else:
            unknown = [process for process in processes_allowed if process not in process_names]
            if unknown:
                problems.append(f"{where}.{name} names {unknown}, which are no processes of organization "
                                f"{organization.name}")
    return problems


def checked_catalogue(organizations):
    """Raises one ValueError listing every problem of the organizations' catalogues, references and changes."""
    # (where it is in the configuration, process)
    placed = [(f"organizations[{number}].processes[{index}]", spec)
              for number, organization in enumerate(organizations) for index, spec in enumerate(organization.processes)]
    processes = [spec for _, spec in placed]
    problems = []
    owners = defaultdict(list)  # catalogue name -> the organizations declaring it
    for organization in organizations:
        for name in organization.catalogues:
            owners[name].append(organization.name)
    for name, declaring in owners.items():
        if len(declaring) > 1:
            problems.append(f"catalogue {name!r} is declared by more than one organization: {', '.join(declaring)}")
    catalogue = {name: entry for organization in organizations for name, entry in organization.catalogues.items()}
    # process name -> the catalogues of its organization, the ones its references may name
    catalogues_of = {spec.name: organization.catalogues for organization in organizations
                     for spec in organization.processes}
    # (where it is in the configuration, reference)
    references = [(f"{where}.references[{number}]", reference)
                  for where, spec in placed for number, reference in enumerate(spec.references)]
    for name, entry in catalogue.items():
        if not isinstance(entry, (CataloguePool, GrowingCatalogue)):
            continue
        if isinstance(entry, CataloguePool) and (not isinstance(entry.size, int) or isinstance(entry.size, bool)
                                                 or entry.size < 1):
            problems.append(f"catalogue {name!r}: size must be a whole number of at least 1, got {entry.size!r}")
        for number, attribute in enumerate(entry.attributes):
            try:
                CaseAttribute(attribute["name"], attribute["type"], attribute["values"])
            except Exception as error:  # Prosimos's own messages, as for object_attributes
                problems.append(f"catalogue {name!r}: attributes[{number}]: {type(error).__name__}: {error}")
    ids = [object_id for name, entry in catalogue.items() for object_id in catalogue_ids(name, entry)]
    repeated = sorted(object_id for object_id, times in Counter(ids).items() if times > 1)
    if repeated:
        problems.append(f"catalogue ids are repeated: {repeated}")
    object_types = {spec.object_type: spec.name for spec in processes if spec.object_type is not None}
    object_id = re.compile("|".join(rf"{re.escape(object_type)}-\d+" for object_type in object_types))
    like_object_ids = sorted({obj for obj in ids if object_types and object_id.fullmatch(obj)})
    if like_object_ids:
        problems.append(f"catalogue ids look like object ids (<object type>-<number>): {like_object_ids}")
    growing = [name for name, entry in catalogue.items() if isinstance(entry, GrowingCatalogue)]
    for name in growing:
        created_id = re.compile(rf"{re.escape(name)}-\d+")
        like_created = sorted({object_id for object_id in ids if created_id.fullmatch(object_id)})
        if like_created:
            problems.append(f"catalogue ids look like the ids growing catalogue {name!r} creates "
                            f"({name}-<number>): {like_created}")
        creators = [where for where, reference in references if reference.catalogue == name and reference.creates]
        if not creators:
            problems.append(f"growing catalogue {name!r} needs exactly one reference that creates its objects "
                            f'("new" or new_share), got 0')
        elif len(creators) > 1:
            # in an organization, one process creates the objects; the others learn their ids from messages
            problems.append(f"growing catalogue {name!r} has more than one reference that creates its objects "
                            f'("new" or new_share): {", ".join(creators)}; one creates them, the others learn their '
                            f"ids from messages")
    for name in catalogue:
        if name in object_types:
            problems.append(f"catalogue {name!r} is the object type of process {object_types[name]}")
    for number, organization in enumerate(organizations):
        problems.extend(_access_problems(f"organizations[{number}].catalogue_access", organization))
    # (organization, catalogue name) -> the processes that may name it
    allowed = {(organization.name, name): processes_allowed for organization in organizations
               for name, processes_allowed in organization.catalogue_access.items()
               if isinstance(processes_allowed, list)}
    organization_of = {spec.name: organization.name for organization in organizations
                       for spec in organization.processes}
    specs = {spec.name: spec for spec in processes}
    tasks_of = {}
    for where, reference in references:
        if reference.catalogue not in catalogues_of[reference.process]:
            # what another organization knows reaches this one only in messages
            problems.append(f"{where} names catalogue {reference.catalogue!r} of organization "
                            f"{', '.join(owners[reference.catalogue])}; a reference names a catalogue of its own "
                            f"organization"
                            if reference.catalogue in owners else f"{where} names unknown catalogue {reference.catalogue!r}")
            continue
        permitted = allowed.get((organization_of[reference.process], reference.catalogue))
        if permitted and reference.process not in permitted:
            problems.append(f"{where}: {reference.process} can't use catalogue {reference.catalogue!r}: "
                            f"{organization_of[reference.process]} allows only {', '.join(permitted)}")
            continue
        if reference.pick is None and reference.picked_into in _consumed_into(reference.process, specs,
                                                                              "aggregate"):
            # a number computed over the messages, not catalogue ids: nothing to link or to look up
            problems.append(f"{where} {reference.picked_into} is computed by aggregate; a reference needs an "
                            f"attribute holding catalogue ids (copy, append, drawn or picked)")
            continue
        if reference.link_events:
            if reference.process not in tasks_of:
                spec = specs[reference.process]
                graph = parse_simulation_model(spec.bpmn_path)
                with open(spec.json_path) as file:
                    messages = json.load(file).get("messages")
                tasks_of[reference.process] = ({key for info in graph.element_info.values() if info.type == BPMN.TASK
                                                for key in (info.id, info.name)},
                                               writing_message_events(spec.bpmn_path, messages))
            tasks, events = tasks_of[reference.process]
            named = [name for name in reference.link_events if name not in tasks]
            unknown = [name for name in named if name not in events]
            silent = [name for name in named if name in events and not events[name]]
            if unknown:
                problems.append(f"{where} link_events names {unknown}, which are no tasks or message events of process "
                                f"{reference.process}")
            elif silent:
                problems.append(f"{where} link_events names {silent[0]}, which writes no event: its entry has no "
                                f"qualifier")
        if reference.pick is not None:
            problems.extend(f"{where} {problem}"
                            for problem in _pick_problems(reference, catalogue[reference.catalogue], specs))
        if reference.quantity is not None:
            problems.extend(f"{where} {problem}" for problem in _quantity_problems(reference, specs))
    picked = [(reference.process, reference.picked_into) for _, reference in references if reference.pick is not None]
    for process, attribute in sorted({pair for pair in picked if picked.count(pair) > 1}):
        problems.append(f"more than one reference picks {attribute} of process {process}")
    brought = [(reference.process, name) for _, reference in references for name in brought_names(reference)]
    for where, reference in references:
        if reference.with_attributes and reference.catalogue in catalogues_of[reference.process]:
            problems.extend(f"{where} {problem}" for problem in _with_problems(
                reference, catalogue[reference.catalogue], specs, set(picked), brought))
    for number, organization in enumerate(organizations):
        for index, change in enumerate(organization.catalogue_changes):
            problems.extend(f"organizations[{number}].catalogue_changes[{index}] {problem}"
                            for problem in _change_problems(change, organization.catalogues, owners))
    if problems:
        raise ValueError("Invalid catalogue: " + "; ".join(problems))


def object_reference_names(objects, process, organization, references):
    """Checks catalogue name clashes and the quantity of picks of a single type, and returns picked types and the
    case names references give: those their with brings, and their as names."""
    picked = {ref.catalogue for ref in references if ref.pick is not None}
    for obj in objects:
        if organization and obj.name in organization.catalogues and obj.created_by is not None:
            fail(f"process {process!r}, objects[{obj.name!r}].created_by: {obj.name!r} is a catalogue of "
                 f"{organization.name}; its objects are picked or received, not created", section="objects")
    single = {obj.name for obj in objects if obj.single}
    for ref in references:
        if ref.pick is not None and ref.catalogue in single and ref.quantity not in (None, 1):
            fail(f"process {process!r}: a reference picks {ref.quantity!r} of catalogue {ref.catalogue!r}, whose "
                 f"type is single; its quantity must be 1", section="objects")
    names = {name for ref in references for name in brought_names(ref)}
    return picked, names | {ref.as_name for ref in references if ref.as_name is not None}


def check_object_catalogues(objects, process, organization):
    """Checks the catalogues used by a process's parsed object attribute sources."""
    catalogues = organization.catalogues if organization else {}
    access = organization.catalogue_access if organization else {}
    for object_type in objects:
        for name, source in object_type.attributes:
            if isinstance(source, PickedAttribute):
                catalogue, key = source.catalogue, "pick"
            elif isinstance(source, CopiedAttribute) and source.catalogue is not None:
                catalogue, key = source.catalogue, "catalogue"
            else:
                continue
            where = f"process {process!r}, objects[{object_type.name!r}].attributes[{name!r}]"
            if catalogue not in catalogues:
                fail(f"{where}.{key} names unknown catalogue {catalogue!r}", section="objects")
            if catalogue in access and process not in access[catalogue]:
                fail(f"{where}.{key}: {process} can't use catalogue {catalogue!r}", section="objects")
            entry = catalogues[catalogue]
            if isinstance(entry, GrowingCatalogue):
                fail(f"{where}.{key} cannot use growing catalogue {catalogue!r}", section="objects")
            if isinstance(source, PickedAttribute) and isinstance(source.how, tuple):
                if isinstance(entry, CataloguePool):
                    fail(f"{where}.how.weights cannot be used on pool {catalogue!r}; pools require a uniform pick",
                         section="objects")
                unknown = _unknown_weight_ids(source.how, entry)
                if unknown:
                    fail(f"{where}.how.weights names {unknown}, which are no ids of catalogue {catalogue!r}",
                         section="objects")
            missing = _missing_attributes([attribute for _, attribute in source.with_attributes], entry)
            if missing:
                fail(f"{where}.with names {missing}, which not every object of catalogue {catalogue!r} has",
                     section="objects")


def _unknown_weight_ids(weights, entry):
    ids = {obj.id for obj in entry}
    return [object_id for object_id, _ in weights if object_id not in ids]


def _missing_attributes(sources, entry):
    if isinstance(entry, CataloguePool):
        names = {attribute.get("name") for attribute in entry.attributes}
        return [name for name in sources if name not in names]
    return [name for name in sources if not all(name in dict(obj.attributes) for obj in entry)]


def _change_problems(change, catalogues, owners):
    """catalogues: those of the change's organization; owners: catalogue name -> the organizations declaring it."""
    name = change.catalogue
    if name not in catalogues:
        return [f"changes catalogue {name!r} of organization {', '.join(owners[name])}; an organization changes "
                f"its own catalogues" if name in owners else f"changes unknown catalogue {name!r}"]
    entry = catalogues[name]
    arithmetic = change.operation in ("multiply", "add")
    if change.objects is not None:
        if isinstance(entry, GrowingCatalogue):
            return [f"names objects {list(change.objects)} of growing catalogue {name!r}, which has none when the run "
                    f"starts; without objects, the change applies to every object it creates"]
        unknown = [object_id for object_id in change.objects if object_id not in catalogue_ids(name, entry)]
        if unknown:
            return [f"names objects {unknown}, which are no ids of catalogue {name!r}"]
    if isinstance(entry, list):
        changed = [obj for obj in entry if change.objects is None or obj.id in change.objects]
        missing = [obj.id for obj in changed if change.attribute not in dict(obj.attributes)]
        if missing:
            return [f"changes {change.attribute!r}, which objects {missing} of catalogue {name!r} don't have"]
        not_numbers = [obj.id for obj in changed if not is_number(dict(obj.attributes)[change.attribute])]
        if arithmetic and not_numbers:
            return [f"{change.operation} needs a number, and {change.attribute!r} of objects {not_numbers} of catalogue "
                    f"{name!r} isn't one"]
        return []
    specs_of = {attribute.get("name"): attribute for attribute in entry.attributes}
    if change.attribute not in specs_of:
        return [f"changes {change.attribute!r}, which catalogue {name!r} doesn't draw in its attributes"]
    if arithmetic and not _drawn_as_numbers(specs_of[change.attribute]):
        return [f"{change.operation} needs a number, and catalogue {name!r} doesn't always draw {change.attribute!r} "
                f"as one"]
    return []


def _pick_problems(reference, entry, specs):
    if isinstance(entry, GrowingCatalogue) and not reference.creates:
        return [f'picks from growing catalogue {reference.catalogue!r}, which only takes "new" or {{"new_share": ...}}']
    if reference.creates:
        if entry is not None and not isinstance(entry, GrowingCatalogue):
            return [f'picks "new" or new_share from catalogue {reference.catalogue!r}, which is no growing catalogue']
        share = reference.pick.share if isinstance(reference.pick, NewShare) else 1
        if not isinstance(share, (int, float)) or isinstance(share, bool) or not 0 < share <= 1:
            return [f"new_share must be a number above 0 and at most 1, got {share!r}"]
    elif reference.pick != "uniform":
        if not isinstance(reference.pick, tuple):
            return ['pick must be "uniform", {"weights": {id: weight, ...}}, "new" or {"new_share": share}']
        if isinstance(entry, CataloguePool):
            return [f"has weights on pool {reference.catalogue!r}; a pool can only be picked from uniformly"]
        if entry is not None:
            unknown = _unknown_weight_ids(reference.pick, entry)
            if unknown:
                return [f"weights name {unknown}, which are no ids of catalogue {reference.catalogue!r}"]
        weights = [weight for _, weight in reference.pick]
        if not all(isinstance(weight, (int, float)) and not isinstance(weight, bool) and weight >= 0
                   for weight in weights) or sum(weights) <= 0:
            return [f"weights must be numbers of at least 0, not all 0, got {dict(reference.pick)}"]
    return _settings_problems("picks", reference.picked_into, reference.process, specs)


def _quantity_problems(reference, specs):
    quantity = reference.quantity
    if reference.pick is None:
        return ["has quantity but no pick; quantity says how many objects the pick chooses"]
    if reference.creates:
        return ['has quantity with "new" or new_share; quantity works with "uniform" or weights, which choose among '
                'the objects there are']
    if isinstance(quantity, QuantityFrom):
        with open(specs[reference.process].json_path) as file:
            declared = {entry.get("name") for entry in json.load(file).get("object_attributes", [])}
        if quantity.object_attribute not in declared:
            return [f"quantity reads {quantity.object_attribute!r}, which process {reference.process} doesn't draw in "
                    f"its object_attributes; the quantity is read when the case is created"]
        return []
    if not is_whole_number(quantity, minimum=0):
        return [f'quantity must be a whole number of at least 0 or {{"object_attribute": <object attribute>}}, '
                f"got {quantity!r}"]
    return []


def _with_json(pairs):
    """with as the configuration wrote it, for messages."""
    if not isinstance(pairs, tuple):
        return pairs
    def written(source):
        if not isinstance(source, Computed):
            return source
        return {source.function: source.source, **({} if source.initial is None else {"initial": source.initial})}

    return {pair[0]: written(pair[1]) for pair in pairs if isinstance(pair, tuple) and len(pair) == 2}


def _drawn_as_numbers(attribute):
    """Whether a pool attribute always draws a number: a continuous one, or a discrete one with number keys."""
    if attribute.get("type") == "continuous":
        return True
    values = attribute.get("values")
    return isinstance(values, list) and all(isinstance(value, dict) and is_number(value.get("key")) for value in values)


def _settings_problems(verb, attribute, process, specs):
    """The problem, if any, of the process's settings also setting an attribute the orchestrator gives its cases."""
    with open(specs[process].json_path) as file:
        settings = json.load(file)
    declared = {entry.get("name") for entry in settings.get("object_attributes", [])}
    if attribute in declared:
        return [f"{verb} {attribute}, which process {process} also draws in its object_attributes"]
    # a copy would replace the given value, append makes it a list, and aggregate computes it
    messages = settings.get("messages")
    consume = messages.get("consume", []) if isinstance(messages, dict) else []
    for key, also in (("copy", "copies"), ("append", "appends to"), ("aggregate", "aggregates into")):
        found_at = [entry.get("event_id") for entry in consume if isinstance(entry, dict)
                    and isinstance(entry.get(key), dict) and attribute in entry[key]]
        if found_at:
            return [f"{verb} {attribute}, which process {process} also {also} from a message (consume entries at "
                    f"{found_at})"]
    return []


def _consumed_into(process, specs, key):
    """The attributes process's consume entries write with key, "append" or "aggregate"."""
    with open(specs[process].json_path) as file:
        messages = json.load(file).get("messages")
    consume = messages.get("consume", []) if isinstance(messages, dict) else []
    return {target for entry in consume if isinstance(entry, dict) and isinstance(entry.get(key), dict)
            for target in entry[key]}


def brought_names(reference):
    """The attributes a reference's with gives its cases (none if with is malformed, which _with_problems reports)."""
    pairs = reference.with_attributes
    return [pair[0] for pair in pairs if isinstance(pair, tuple) and len(pair) == 2] if isinstance(pairs, tuple) else []


def _with_problems(reference, entry, specs, picked, brought):
    """picked: (process, attribute) of every pick; brought: (process, attribute) of every attribute a with gives."""
    pairs = reference.with_attributes
    if isinstance(pairs, tuple):
        for name, source in (pair for pair in pairs if isinstance(pair, tuple) and len(pair) == 2):
            if isinstance(source, dict) and set(source) == {"initial"}:
                return [f"with {name!r} has initial but no function; initial is the first value a sum, count, min "
                        f"or max works over, and a plain copy has none"]
            initial = source.get("initial") if isinstance(source, dict) else getattr(source, "initial", None)
            if (isinstance(source, Computed) and initial is not None or isinstance(source, dict) and "initial" in source) \
                    and not is_number(initial):
                return [f"with {name!r} initial must be a number, got {initial!r}"]
    if not (isinstance(pairs, tuple) and all(
            isinstance(pair, tuple) and len(pair) == 2 and isinstance(pair[0], str) and pair[0]
            and (isinstance(pair[1], str) and pair[1]
                 or isinstance(pair[1], Computed) and pair[1].function in AGGREGATE_FUNCTIONS
                 and isinstance(pair[1].source, str) and pair[1].source) for pair in pairs)):
        return ['with must map attribute names to an attribute of the picked object or to one function of one, '
                f'{{"sum" | "count" | "min" | "max": <attribute>}}, got {_with_json(pairs)!r}']
    if isinstance(entry, GrowingCatalogue):
        return [f"has with on growing catalogue {reference.catalogue!r}; with doesn't read a growing catalogue yet, "
                f"a known limitation"]
    copied = [name for name, source in pairs if isinstance(source, str)]
    if reference.quantity is not None and copied:
        return [f"copies {copied} on a pick with quantity; a list pick needs a function over the picked objects, "
                f'e.g. {{"sum": "price"}}']
    if reference.pick is None and copied and reference.picked_into in _consumed_into(reference.process, specs,
                                                                                     "append"):
        return [f"copies {copied} from {reference.picked_into}, a list process {reference.process} appends to "
                f'from messages; a list needs a function over its objects, e.g. {{"sum": "price"}}, recomputed at '
                f"every claim"]
    sources = list(dict.fromkeys(source.source if isinstance(source, Computed) else source for _, source in pairs))
    numeric = list(dict.fromkeys(source.source for _, source in pairs
                                 if isinstance(source, Computed) and source.function != "count"))
    if entry is not None:
        missing = _missing_attributes(sources, entry)
        if isinstance(entry, CataloguePool):
            specs_of = {attribute.get("name"): attribute for attribute in entry.attributes}
            not_numbers = [name for name in numeric if name in specs_of and not _drawn_as_numbers(specs_of[name])]
        else:
            not_numbers = [name for name in numeric if name not in missing
                           and not all(is_number(dict(obj.attributes)[name]) for obj in entry)]
        if missing:
            return [f"with names {missing}, which not every object of catalogue {reference.catalogue!r} has"]
        if not_numbers:
            return [f"with sums, or takes the min or max of, {not_numbers}, which not every object of catalogue "
                    f"{reference.catalogue!r} has as a number"]
    problems = []
    for name, _ in pairs:
        if name == "object_id":
            problems.append("brings object_id, which is reserved for the object's own id")
        elif (reference.process, name) in picked:
            problems.append(f"brings {name}, which process {reference.process} also picks")
        elif brought.count((reference.process, name)) > 1:
            problems.append(f"brings {name}, which another with also brings to process {reference.process}")
        else:
            problems.extend(_settings_problems("brings", name, reference.process, specs))
    return problems
