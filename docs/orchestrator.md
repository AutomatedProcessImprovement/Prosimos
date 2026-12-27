# Multi-process simulation

A multi-process run simulates several processes side by side on one shared clock. Each process is
simulated by its own engine, usually a Prosimos simulation of a BPMN model. The orchestrator, an app of its own,
repeatedly steps the engine whose next event is earliest and passes the messages engines publish to the
processes that consume them; the runner starts the run and writes one merged event log. Who calls whom and what each
role sees is in [architecture.md](architecture.md).

How a process model publishes and waits for messages is described in [messaging.md](messaging.md).
There are three examples: the [Order Routing example](order-routing.md), with orders, invoices and shipments, the
[Order Management example](order-management.md), after a real OCEL 2.0 event log, and the
[Stock Reservation example](stock-reservation.md), with quotes.

## Quick start

A configuration file lists the organizations, each by its name and its own file, the shared start time and,
optionally, a seed and the consumer groups. This is the [Order Routing example](order-routing.md)'s,
`testing_scripts/assets/order_routing/simulation.json`: Sales's orders are billed by Billing and
packed by one of two warehouses, which are started by those orders, so they have no `arrivals`:

```json
{
  "organizations": [
    {"name": "Shop", "file": "shop.json"},
    {"name": "Tallinn partner", "file": "tallinn_partner.json"}
  ],
  "seed": 1,
  "start_time": "2024-01-01T09:00:00+00:00",
  "consumer_groups": {
    "Sales": ["Sales"],
    "Billing": ["Billing"],
    "Warehouses": ["TartuWarehouse", "TallinnWarehouse"]
  }
}
```

Each organization's file, next to it, lists its processes, with the model paths relative to that file. Shop's,
`shop.json`:

```json
{
  "processes": [
    {"name": "Sales", "bpmn_path": "sales.bpmn", "json_path": "sales.json", "arrivals": 20},
    {"name": "Billing", "bpmn_path": "billing.bpmn", "json_path": "billing.json"},
    {"name": "TartuWarehouse", "bpmn_path": "tartu_warehouse.bpmn", "json_path": "tartu_warehouse.json"}
  ]
}
```

and the Tallinn partner's, `tallinn_partner.json`:

```json
{
  "processes": [
    {"name": "TallinnWarehouse", "bpmn_path": "tallinn_warehouse.bpmn", "json_path": "tallinn_warehouse.json"}
  ]
}
```

Run it from the repository's root folder:

```
poetry run prosimos start-orchestration --config testing_scripts/assets/order_routing/simulation.json \
  --log_out_path merged_log.csv --report_out_path report.json --ocel_out_path order_routing.json
```

`--log_out_path` (the merged event log), `--report_out_path` (the run report as JSON),
`--ocel_out_path` (the run as an OCEL 2.0 JSON file), and `--process_log_folder` (a CSV log and an OCEL file per
process; see "Output" for all the files) are optional, and `--seed` overrides
the configuration's seed. The command prints a short summary:

```
Messages: 37 published, 54 claims, 0 discards, 0 unclaimed
Stalled cases:
  Sales: 3 (Sales-2, Sales-6, Sales-7)
Warnings: none
```

The summary uses `Sales-2` for the CSV pair `process=Sales`, `case_id=2`.

The same configuration also runs from Python.

```python
from prosimos.multiprocess.runner.config import SimulationConfig
from prosimos.multiprocess.runner.run import run_multiprocess_simulation

config = SimulationConfig.from_json("testing_scripts/assets/order_routing/simulation.json")
report = run_multiprocess_simulation(config, log_out_path="merged_log.csv", ocel_out_path="order_routing.json")

print(report.stalled)    # cases still waiting for a message at the end
print(report.warnings)   # e.g. messages nobody could use
```

Extra engines (see "Configuration") can only be passed from Python.

## Configuration

`run_multiprocess_simulation` takes a `SimulationConfig`, built in code or loaded with
`SimulationConfig.from_json(path)`:

| Field | Meaning |
|---|---|
| `organizations` | Each has a unique `name` and a `file` that holds its settings (see below). |
| `start_time` | the simulation's start, shared by all processes; a time without a time zone is taken as UTC |
| `seed` | Optional. Each process has its own random generators based on the seed and process name. |
| `consumer_groups` | Optional mapping of groups to processes. Each process defaults to its own group. |
| `load_balancing` | Optional routing policy per group. Defaults to random order. |

An organization's file holds its settings, and nothing about any other organization:

| Field | Meaning |
|---|---|
| `processes` | the organization's process models, arrivals, and catalogue references |
| `catalogues` | Optional. Its shared [catalogues](catalogue.md). |
| `catalogue_changes` | Optional. How its catalogues' attributes change over the run ([catalogue.md](catalogue.md)). |
| `catalogue_access` | Optional. Which of its processes may use each catalogue ([catalogue.md](catalogue.md)). |

```json
{
  "organizations": [
    {"name": "Shop", "file": "shop.json"},
    {"name": "Tallinn partner", "file": "tallinn_partner.json"}
  ],
  "start_time": "2024-01-01T09:00:00+00:00",
  "seed": 1
}
```

The runner keeps only each organization's `name` and `file`: it hands the file to the organization's setup, which
reads and checks it and builds its engines, and gets back only the engines. An organization's settings belong in
its file: an entry without a `file`, e.g. one holding its `processes` next to its `name`, is a load error naming
the form `{"name": ..., "file": ...}`.

Each process has a unique `name`, a `bpmn_path`, a `json_path`, and `arrivals` unless messages start its cases.
Its OCEL objects are those of its `objects` section (see "Output" below).
A process's `references` pick catalogue objects that join its cases' objects ([catalogue.md](catalogue.md)).

File paths are relative to the folder of the file they are in: an organization's `file` to the configuration
file's, a process's `bpmn_path` and `json_path` to its organization's file's. A configuration is rejected when it
is loaded if organization names repeat. Each organization's setup rejects its settings if its process names repeat
or its catalogues and references break one of the rules listed in [catalogue.md](catalogue.md). When the run starts,
the engines the setups returned are checked: the run is rejected if process names repeat across organizations (or
with an extra engine), a process is named `orchestrator` (see "Quotes"), a process is in no group or in more than
one, or a group names a process that doesn't exist. In `load_balancing`, each entry names a consumer group with more
than one member and has exactly one policy; a weighted policy gives every member, and only members, a weight that is
a number of at least 0, not all 0, and a preferred one lists each member exactly once.
It is also rejected for a key it doesn't know, at the top level (a top-level `processes`, for example: processes
belong to an organization), in an organization entry or an organization's file, a process entry, a catalogue (a
listed object or a pool), a reference or its `pick`, since a misspelled key would otherwise be ignored and change
the run without any message, and every message names the file and where in it the key is:
`shop.json: processes[0].references[0]: unknown key 'quantty'; allowed: as, catalogue, pick, quantity, with`.

**Organizations.** An organization is a box around a business's processes and its data: inside, its processes
share its catalogues; between organizations, only messages pass. Messages, routing and consumer groups don't
depend on organizations: a group may name processes of any organization, e.g. a partner's warehouse competing
with a business's own (the Order Routing example's Warehouses group holds Shop's TartuWarehouse and Tallinn partner's
TallinnWarehouse). At setup each engine gets the objects and changes of only the catalogues its process may use
(`catalogue_access`), and the names of the others. Each process draws its own picks.
Catalogue ids are short in the organization's settings and appear as `<organization>-<catalogue>-<id>` in
the output. The runner supplies no organization or catalogues to ready-made engines passed as `extra_engines`.

**A process's JSON file** (`json_path`) holds its Prosimos simulation settings, with the attributes drawn for each
new case under `case_attributes`, as in Prosimos, and the `messages` and `objects` sections
([messaging.md](messaging.md)). A top-level key that isn't one of Prosimos's sections, `messages` or `objects` is
rejected: `sales.json: top level: unknown key 'case_atributes'; allowed: arrival_time_calendar, ...`. The process
entry's `arrivals` is Prosimos's `total_cases`, which single-process Prosimos (`start-simulation`) takes as
`--total_cases`.

### Objects and links

The optional `objects` section of each process's settings JSON defines all its object types and links.
Objects join a case by creation, receipt in a message, or a catalogue pick. In Order Management, Packaging
receives items and creates a package. Its weight is the sum of the received items' weights.

From `testing_scripts/assets/order_management/packaging.json`

```json
{
  "objects": {
    "package": {
      "created_by": "Create_Package",
      "single": true,
      "attributes": {
        "weight": {
          "sum": "weight",
          "of": "item"
        }
      },
      "qualifier": {
        "default": "shipped package",
        "by_activity": {
          "Create_Package": "creates"
        }
      },
      "o2o": {
        "item": {
          "qualifier": "contains"
        }
      }
    },
    "item": {}
  }
}
```

Each entry accepts
`created_by`, an optional BPMN id for a task, start event, intermediate event, or end event, and optional `quantity`,
`attributes`, `link_events`, `qualifier`, `o2o`, and `single` settings.
An empty `objects` section is valid, and a process without one is read as one with an empty section.

The optional boolean `single` defaults to `false`. A type with `"single": true` requires a fixed quantity of 1,
which can be written explicitly or supplied by the default.

Quantity defaults to 1. Specify a nonnegative integer, an inclusive range with `between`, relative
`weights` by count, a `case_attribute`, or a `list` with an `as` name to create one object per entry.
Range bounds and weighted counts are non-negative whole numbers. Weights must be non-negative with at least
one positive weight. Attribute and list names must be non-empty, and `as` reserves `index`.

The `attributes` setting maps each attribute name to its source. For a drawn attribute, use the same `type` and
`values` as a process `case_attributes` entry. The map key supplies its name. Use `copy` to read a case value.
On a type with a list quantity,
the `as` name is reserved for the list entry and cannot also be declared in `attributes`.

A `pick` attribute selects an object from a named organization catalogue. The optional `how` defaults to
`uniform`. For a list catalogue, `weights` can assign relative weights to ids. Weights must be nonnegative
and at least one must be positive. Pool picks must be uniform.

On a pick or a copy, the optional `with` maps each additional attribute name to a plain catalogue attribute name.
On a copy, `catalogue` and `with` must appear together. In `testing_scripts/assets/order_management/warehouse.json`,
Warehouse copies the product id and looks up its weight and price. Catalogue access applies to both forms.
Every object in the catalogue must have each attribute named on the right of `with`.

A computed attribute specifies one function (`sum`, `count`, `min`, or `max`), the attribute it reads, and the
object type in `of`, as in the package weight above. The numeric `initial` is optional, as in `aggregate`.

The optional `link_events` list restricts event links to the listed element ids. Each id must be unique and
identify a task or a message event with a `publish` or `consume` entry in the process.
An empty list specifies no event links. The optional `qualifier` names the event-to-object link role. Use a
nonempty string for one role or supply a `default` with `by_activity`
overrides keyed by the same eligible ids. The object form requires `by_activity`. Without a `default`, unlisted
activities use the type's name, as does every link of a type without a `qualifier` (see "Output").

The optional `o2o` setting maps each target object type to a link definition. The package above links to each
item with the label `contains`. Each definition requires a nonempty `qualifier`. The optional boolean `reverse`
defaults to `false`. With `reverse` enabled,
the link points from the target object to the object declaring it.

Links are made when an object joins a case: created, received, or picked. Each `o2o` line of its type then links
it to every object of the target type the case holds at that moment, including objects that joined at the same
element. A received object can link to an object the case created earlier. An object created from a list
entry (`quantity` with `list`) links only to its own entry
when the target type is that list's type. An object never links to itself, and a link already made, e.g. declared
on both types, isn't made again.

A case holds a type if the process creates it, receives it through a consume entry's `objects`, or has a reference
that picks from the catalogue of that name. Each declared type, computed attribute's `of` type, and `o2o` target
must be held. A process may pick or receive objects of a type named after one of its organization's catalogues.
Declaring `created_by` for that type is a load error.
Type names must also be distinct from drawn case attributes, consume targets (`copy`, `append`, and `aggregate`),
and case attributes brought by references.

At a task's completion or an event's occurrence, the engine creates the types that name it in `created_by`.
Fixed, range, weighted, and case-attribute quantities determine the count. The engine reads the case attribute at
creation time. An invalid count creates zero objects and gives one warning per type. A list quantity reads its case
attribute at creation time too and creates one object per entry, in list order; each object gets its own entry as an
attribute named after `as`, e.g. `product = "Shop-product-Kindle"`. An empty list creates no objects. A missing
attribute, or a value that isn't a list, creates none and gives one warning per type.
Each case keeps its created ids in a list named after the type, which starts empty. A type marked `single` holds a
plain id instead: its case attribute starts as `None` and holds the id once its object is created. A second object
of a single type created in the same case, e.g. by its `created_by` in a loop, stops the run with an error naming the
process, the case, the type and the element: `process 'Warehouse', case 0: Inspect creates a second inspection,
which is single: the case already holds Warehouse-inspection-...`.
Each object gets its drawn and copied attributes at its creation, in the order its type declares them: a drawn
attribute draws a value of its own for every object, so two objects created together may differ, and a copied
attribute takes the case attribute's value at that moment. A copy of a case attribute that has no value, or is
`None`, leaves the object's attribute unset and gives one warning per type and attribute.
A picked attribute picks one object of its catalogue for every object: uniformly, by `how`'s weights, or for a pool
uniformly over its ids, and stores that object's id. Its `with`, and a copy's `with` with `catalogue`, copy the
catalogue values of that object as valid at the creation, catalogue changes included. A copied id the catalogue
doesn't have leaves the `with` values unset and gives one warning per type and attribute.
A computed attribute is worked out once, at the object's creation, after every object of every type its element
creates has been created, so an order made by the same task as its items sees them, whatever order the types are
declared in. It runs over the objects of the `of` type the case holds at that moment, its list or its single id,
reading each one's value, and works like `aggregate`: objects without the value are skipped (and for `sum`, `min`, and
`max`, those whose value isn't a number); `sum` and `count` give 0, or `initial`, over no values; a `min` or `max`
over none gives `initial`, or without it leaves the attribute unset and gives one warning per type and attribute.
Objects created later don't change it.
The engine keeps each object it knows, created or received, in its objects table, with only the object's own data:
its type, id, and attributes, for a list quantity its entry under the `as` name, and its drawn and copied values.
Each value is kept with the time it was set, as (attribute, value, time), like a case's attributes over time: a
created object's values at its creation, its computed ones included. An attribute's current value is the latest
set. The engine records when and where each object joins a case.

With a fixed seed, adding another process leaves the sequence of ids for an existing process unchanged.

Objects also join a case when it receives them. A consume entry's `objects` names types whose values in the message
are ids of objects of those types, one id or a list of ids. When the entry takes a message, at a catch event or a
message start event, and once per message of a `collect`, those ids join the case: they are appended to the type's
list, or set a single type's plain id. An object joins a case once. A case holds an object of most types once: an id
it already holds, received again or named twice in one message, is ignored. A type named like a catalogue of the
process's organization is the exception: its list keeps every id, repeats included, since a repeat is one unit more
of the object (see docs/catalogue.md, "References"). A single type holds one object, and
another one stops the run with an error naming the process, the case, the type and the event, as for a created
one.
A message without the value adds nothing and gives one warning per entry and type. A message start event that is
also a `created_by` both receives and creates. Catalogue objects a reference picks join the case at its start (see
docs/catalogue.md, "References"). The engine records every object joining a case,
created, received, or picked, with the case, type, id, element, time, and how it joined. A received object keeps
the values its consume entry's `object_attributes` names, from the message's objects part ([messaging.md](messaging.md),
"Objects in messages"); a picked object has no attribute values in the table.

**Extra engines.** Engines that aren't built from a BPMN and JSON file, such as the scripted engines
in the tests, can run alongside the configured ones. List their names in the configuration's
`extra_processes` (in code only, not in the JSON file), so that consumer groups can name them, and
pass the engines to `run_multiprocess_simulation(config, log_out_path, extra_engines={name: engine,
...})`. The engines given must be exactly the declared names.

## Output

A run writes only the output files asked for. On the command line, each option has the name of the parameter,
with `--`:

| Option | File | Written by |
|---|---|---|
| `log_out_path` | The merged log: one CSV of every configured process's tasks | The runner, after the run |
| `ocel_out_path` | The combined OCEL 2.0 file: the configured processes' events and the run's objects | The runner, after the run |
| `--report_out_path` (command line only) | The run report as JSON; from Python, `report.to_dict()` gives the same | The command, from the runner's report |
| `process_log_folder` | `<process>.csv` and `<process>.ocel.json` for each process: only that process's own log and OCEL file | Each organization's side, from its engine's own records |

**Merged log.** With `log_out_path`, the events of every configured process are written to one CSV,
sorted by start time. The first column is the process name; the other columns are the union of the
processes' log columns (`case_id`, the case's number within that process, `activity`, `enable_time`,
`start_time`, `end_time`, `resource`, plus any attribute and batch columns). A process leaves blank the columns it
doesn't produce. Each engine keeps its log during the run and hands it over in its final report, so the merged
log is built when the run is over; extra engines' logs are left out.

**Process logs.** Each `<process>.csv` (`process_log_folder` is also a parameter of each organization's setup,
`set_up`) is written as Prosimos writes a single process's log: only that process's columns and rows, without a
process column, in the order the engine logged them. The folder is created if missing. Each engine writes its rows
during the run and the last ones in `finish()`, so a row logged after the last step is in the file too. The runner
only passes the folder on to the setups and never opens these files. Together, the files hold exactly the merged
log's rows. Without a folder, no process files are written.

**Process OCEL files.** In the same folder, each organization's side writes one OCEL file per process,
`<process>.ocel.json`, once its engine finishes. It is built through the OCEL writer from that engine's own records
only: its task and message events, written as in the combined file, the objects its cases held, their joins, and
its own objects' o2o links. Other processes' events and objects its cases never held are absent. An object it
created has its values as it set them; a received one has only the values the process received, timed at the claim,
and one it received no values of appears with its id and type alone, so that every link points to an object in the
same file. A catalogue object has its values if the process may use the catalogue (`catalogue_access`); otherwise
its id, type, and any values the process received. Together, the files hold exactly the combined file's events,
apart from their ids. In Order Management, the Warehouse creates an item, looking its weight up in the products, and
sends it to Packaging with its weight. The Warehouse's file has the item as created:

```
{"id": "Warehouse-item-7ba38564", "type": "item",
 "attributes": [{"name": "product", "value": "Shop-product-iPad", "time": "2023-04-03T06:00:00.000000Z"},
                {"name": "weight", "value": 0.483, "time": "2023-04-03T06:00:00.000000Z"},
                {"name": "price", "value": 495, "time": "2023-04-03T06:00:00.000000Z"}],
 "relationships": [{"objectId": "Shop-product-iPad", "qualifier": "is a"},
                   {"objectId": "Sales-order-a27eb256", "qualifier": "part of"}]}
```

Packaging's file has only the weight, timed at its items received event, which took the item:

```
{"id": "Warehouse-item-7ba38564", "type": "item",
 "attributes": [{"name": "weight", "value": 0.483, "time": "2023-04-03T09:03:05.235343Z"}],
 "relationships": []}
```

**Joining the process OCEL files.** Each file has only its own process's ends of a message, and both ends carry the
same `message_id`, so the files join on it. The split and the join are the reader's own step: OCEL tools such as
pm4py know nothing about messages, and read `message_id` as a plain text attribute. An event with several messages
lists their ids in one text, so the ids are split first, one row per message. With pandas, in the folder of the
files:

```python
import json
from pathlib import Path

import pandas as pd

ends = pd.DataFrame({"process": path.name.removesuffix(".ocel.json"), "activity": event["type"],
                     "time": event["time"], **{a["name"]: a["value"] for a in event["attributes"]}}
                    for path in Path(".").glob("*.ocel.json") for event in json.loads(path.read_text())["events"])
ends = ends[ends["message"].notna()]  # message events only
ends = ends.assign(message_id=ends["message_id"].str.split(",")).explode("message_id")
sent, received = ends[ends["message"] == "sent"], ends[ends["message"] == "received"]
pairs = sent.merge(received, on="message_id", suffixes=("_sent", "_received"))
```

Each row of `pairs` is one message from a sending end to a receiving one; a message taken by several cases gives
one row per sender and receiver pair. In Order Management, every sent message has its receiver.
One of them is the Warehouse's
ItemPicked `m10`, which Packaging takes hours later, in one items received event with `m11`, `m12`, and `m13`, the
same customer's other items (`pairs[pairs["message_id"] == "m10"]`, some columns):

```
message_id                                   m10
message_type_sent                     ItemPicked
process_sent                           Warehouse
activity_sent                        item picked
time_sent            2023-04-03T09:08:15.458194Z
process_received                       Packaging
activity_received                 items received
time_received        2023-04-03T16:31:36.873550Z
```

A message with one end only joins nothing: a reply the orchestrator sends to a quote has no sending end in any file,
and a message no case takes has no receiving end.

**OCEL 2.0 output.** With `ocel_out_path` (`--ocel_out_path` on the command line), the run is also
written as an OCEL 2.0 JSON file, the format of the OCEL 2.0 sample logs, readable with
`pm4py.read_ocel2_json`:

- **Objects created with `created_by`.** The OCEL file contains one row per created object, even when no event
  links it. The creating process supplies its type, its original id, and each attribute value with the time it
  was set. Receiving the object in another case or process adds no row.
- **Event links.** Each task's start and completion and each message event link the objects its case
  holds. A process without an `objects` section writes its events as one with an empty section, linking nothing.
  There are no case objects. Links begin at the event where an object was created, received, or picked. An earlier
  event at the same clock time does not link it. Each link uses the object type's `qualifier` at that event: the string,
  the `by_activity` entry for the event's element, else the `default`, and without a `qualifier`, or without a `default`
  at an element `by_activity` doesn't list, the type's name. A type's `link_events` limits its links to those element
  ids. With `[]`, the event still appears and has no link to that type. A catalogue object that joins a case is written
  like the other catalogue objects.
- **Relationships:** an object's links to other objects, from the `o2o` links of an `objects` section's types (see
  above), go to the source object's relationships, whichever process or catalogue writes that object. The catalogue
  objects a case held are written too, with attributes only if an engine that held them had access (see
  [catalogue.md](catalogue.md)); one no case held isn't.
- **Events:** two per task, i.e. per row of the merged log, and one per case, element and moment a message end sent
  or took messages (see below). Events are listed in time order, and their ids (`e1`, `e2`, ...) follow it. At one
  moment, a message's sent event comes before the events that received it, also along a chain where a process sends
  on at once what it received; each process's own events keep their order; and among events that can come next, the one
  with the first process name comes first.
- **A task's start and complete events.** OCEL events are atomic: one time each, in OCEL 2.0 and in the 2.1
  pre-release. A simulated task takes time, so it is written as two ordinary events with the activity as event type:
  one at its start and one at its completion. Both have three attributes: `lifecycle` (`start` or `complete`),
  `instance_id`, which pairs them, and `resource`. The instance id is `<process>-<case_id>-<n>`, where n counts the
  case's task runs from 1 in start order, breaking ties by log row order. A task's start comes before its
  completion in the file, also when the task takes no time. Each event links what the case holds at its own time, so
  an object the task creates is linked by the complete event only, also when the task takes no time. In Order
  Management, the packer's create package:

  ```
  {"id": "e17", "type": "create package", "time": "2023-04-03T09:03:05.235343Z",
   "attributes": [{"name": "lifecycle", "value": "start"}, {"name": "instance_id", "value": "Packaging-0-1"},
                  {"name": "resource", "value": "Packer"}],
   "relationships": [{"objectId": "Warehouse-item-7ba38564", "qualifier": "item"}]}
  {"id": "e33", "type": "create package", "time": "2023-04-03T09:14:57.065625Z",
   "attributes": [{"name": "lifecycle", "value": "complete"}, {"name": "instance_id", "value": "Packaging-0-1"},
                  {"name": "resource", "value": "Packer"}],
   "relationships": [{"objectId": "Warehouse-item-7ba38564", "qualifier": "item"},
                     {"objectId": "Packaging-package-17925736", "qualifier": "creates"}]}
  ```

  The start links the item the packing round took; the package, created at the completion, is linked by the
  complete event only. An object that joins the case at the exact moment a waiting task starts is linked by the
  task's completion only. A task's enable time is only in the CSV log.
- **Message events.** A message event is one event, at the moment it sent or took its messages, with no resource, as
  nobody performs it. It has three attributes: `message` (`sent` or `received`), `message_type`, and `message_id`, the
  id the orchestrator stamped on the message, so both ends of a message carry the same id. An event with several
  messages, such as a fan-out throw or a collect taking several at once, stays one event: its ids are one
  comma-separated text in the order they were published, and its types are listed once each, comma-separated, in
  the order of their first message. Task events don't have these attributes, and only message event types declare
  them. In Order Management, place order sends the order's 5 ProductOrdered messages, and item ordered takes the
  first one, starting its Warehouse case:

  ```
  {"id": "e1", "type": "place order", "time": "2023-04-03T06:00:00.000000Z",
   "attributes": [{"name": "message", "value": "sent"}, {"name": "message_type", "value": "ProductOrdered"},
                  {"name": "message_id", "value": "m1,m2,m3,m4,m5"}],
   "relationships": [{"objectId": "Shop-customer-c4", "qualifier": "customer"},
                     {"objectId": "Sales-order-a27eb256", "qualifier": "order"}]}
  {"id": "e2", "type": "item ordered", "time": "2023-04-03T06:00:00.000000Z",
   "attributes": [{"name": "message", "value": "received"}, {"name": "message_type", "value": "ProductOrdered"},
                  {"name": "message_id", "value": "m1"}],
   "relationships": [{"objectId": "Shop-product-Fire Stick 4K", "qualifier": "product"},
                     {"objectId": "Warehouse-item-2606cdcb", "qualifier": "item"}]}
  ```
- `objectTypes` and `eventTypes` list each type with its attributes; object attribute types are inferred
  from their values. Event attributes are strings.

**Objects without events: the catalogue.** Some objects never have events of their own: customers,
products, suppliers. An organization's `catalogues` declare them (each a list or a generated pool), shared by
its processes. Each reference picks objects when a case starts. The process declares links in its settings
under `objects`. A process learns about another organization's objects through
messages. Each catalogue object is written once, whichever processes link it.
The catalogue's objects are written with the catalogue name as type. All keys, with examples, the Order
Management configuration as a worked example, and every error and warning are in
[catalogue.md](catalogue.md).

**Message event names and links.** Each throw, catch, start or end event that sends or takes messages uses
its BPMN name (its id without one) and links the objects its case holds, as a task's does:

- **Publishing** (throw or end event): one event for the messages a case sends at once. In Order Management,
  place order sends one ProductOrdered per product and writes one event. With `fan_in`, each member writes its own
  event for its part.
- **Claiming** (start or catch event): one event per moment the case takes messages. Items received collecting
  ItemPicked ×6 writes one event if the 6 come at once, or one per claim time. A message taken on a race branch that
  later lost the race is still written. With `capacity`, each resumed case writes its own event.

The CSV log stays a log of tasks: message events are only in the OCEL file.

**Run report.** `run_multiprocess_simulation` (and `run_engines`, for engines built in code) return a
`SimulationReport`: the orchestrator's own `RunReport`, from `orchestrate`, with what each engine
reported at the end of the run joined in by the runner (`stalled`, `engine_warnings`,
`message_records`). `SimulationReport.to_dict()` gives it as plain lists and dicts with record times as ISO
strings. The command also converts times in message attributes to strings when it saves `--report_out_path`:

| Field | Content |
|---|---|
| `executed` | (time, process) for every step |
| `published` | each message's id, type, source, time and attributes, plus nonempty `objects`. The quote envelope is omitted. |
| `copies` | (message id, group) for every copy put in the pool |
| `claims` | (message id, process, time) for every claim |
| `discards` | (message id, process, time) for every `DISCARDED` answer; a member its filter skipped gave none |
| `unclaimed` | (group, message) for the copies still in the pool at the end |
| `warnings` | Routing and quote warnings, including messages no subscriber could take |
| `stalled` | (process, `StalledCase`) for every case still waiting for a message at the end |
| `engine_warnings` | (process, warning) for the warnings raised inside each engine |
| `discarded_counts` | discards per (message type, process) |
| `message_records` | per message, in publishing order: who published it and who took it (see below) |
| `quotes` | Outcome counts per quote type (see below) |
| `broken_promises` | Late and undelivered portions per quote type (see below) |

A `StalledCase` has `case_id` (the case's number, as in the CSV log's `case_id` column), `event_id` (the
catch event it waits at, or the event-based gateway for a case waiting in a race, reported once with the types of
all its message branches), `message_types` (the types it waits for: any one of them resumes it), `waiting_since`,
and `collected` of `needed` (how many messages it had collected there of the ones it needed; more than one
with `collect`, see [messaging.md](messaging.md)). The "discarded by every recipient" warning appears even when the
discard
is expected, for example a shipment for an order that was canceled.

**Quotes in the report.** `quotes` and `broken_promises` are only in the report of a run with quotes, so a run
without keeps its report. Each counts per quote type: a quote counts as `accepted` or `declined`, a modify as
`modified_accepted` or `modified_declined`, a quote declined at once because one of the same type is open as
`declined_as_second`, and a cancel as `canceled` or, once some portion has moved on, `cancel_too_late`.
A promise is kept or broken per member's portion: a portion that moves on after the `ready_by` of its quote's
last accepted reply is late, by that much; a quote a later one replaced keeps its promise. A portion of an open or
locked quote still not moved on when the run ends, past its `ready_by`, is undelivered; `most_overdue` is how long
past it the run ended, a lower bound. A portion promised after the end of the run, or of a canceled quote, isn't
counted. The engines say when each portion moved on in `finish()`; durations are seconds in `to_dict()`.

**Message records.** Each engine keeps its own records of which of its cases and elements published
and took each message, and hands them over in `finish()`, at the end of the run; the runner joins
them on the message id only then. No routing decision uses these records.
A `MessageRecord` has the message's `message_id` and `type`, its `publishers`, and its
`claimers`, each a `CaseElement` (`process`, `case_id`, `element_id`, for the OCEL output its event's
`activity` and `at`, the moment it sent or took the message, and `enabled`, when its case reached the element):

- **publishers**: the case and the throw or end event that published it; with `fan_in`, every case that
  handed in a part, in the order the parts came in, each with its own publish record;
- **claimers**: at a start event, the case the message started; at a catch event or race branch, the
  waiting case and that catch event; with `capacity`, every case the message resumed; with `collect`,
  the collecting case, once for each message it claimed. A message that was discarded or never claimed
  has no claimers.
- **quotes**: a reply's publisher is the orchestrator (`process` `orchestrator`, `case_id` null, no element) and
  its claimer the case that caught it; a quote's or modify's claimers are the items that took its lines, at the
  moment their portion moved on. The warehouse settings define the links. A case that
  ends with an open quote publishes its cancel where it ended, at the end event (or the terminate end event, or
  the timer's branch it was on), not at the cancel's own throw event, which it never passed.

An engine that keeps no records, such as a scripted test engine, leaves `publishers` empty for its
messages and appears in no `claimers`.

## Message routing

A `Message` has a `type`, `attributes`, and `objects`, set by the publishing process: `objects` holds the
values of the objects the message is about, object id -> {attribute: value}, and is empty by default
([messaging.md](messaging.md), "Objects in messages"). The orchestrator stamps it with an `id` (`m1`, `m2`, ...),
its `source` process and the `time` of the step that published it. Of its content, it reads only the attributes
the filters of its group's members name ("Filters" below), and of a quote's lines, those the filters name ("Quotes");
it never reads or changes `objects`.

- **Consumer groups.** Each process belongs to exactly one group. Every group whose members
  subscribe to a message type gets its own copy of each such message, and only one member of the
  group can claim it. Two warehouses in one group compete for an order; a separate Billing group
  gets its own copy.
- **Never back to its publisher.** A message is never offered to the process that published it, i.e.
  the process named in its `source`; the other members of its group are offered it as usual. In BPMN,
  message flows connect different participants: a process handing things to itself, e.g. a Workshop
  freeing parts for its later cases, needs a second process, e.g. a parts Stock. Two warehouses that
  forward orders to each other publish and consume the same type, and each gets the other's orders.
- **Routing table**, built once at the start: for each message type, the groups with at least one
  member subscribed to it. A message gets a copy for each of these groups with a subscribed member
  other than its publisher, so a group whose only subscribed member is the publisher gets none.
- **Pool.** Copies wait in a pool until a member claims them, or until every eligible member
  has been skipped by its filter or has discarded them. A message that gets no copy at all comes with
  a warning: `Newsletter m1 from P has no subscribers` when nobody subscribes to its type, and
  `PartFreed m1 from Workshop: no subscriber other than its publisher` when only the publisher does.
  Unclaimed copies and stalled cases at the end are the other signs of such a model; none of this is a
  load error.
- **Offers.** After each step, the orchestrator offers the new copies and the pooled copies of the stepping
  engine's group and any group where lines were released, oldest first, to the group's members in policy order
  (see "Load balancing"), at the step's time, until one claims it. A member is offered copies only of the types it
  subscribes to, and never a copy it discarded before. An engine is offered new copies even when it has no next
  event of its own.
- **Filters.** Each member subscribes to a type with a filter ("Engine interface"). The group's policy orders all
  the members a copy could go to, as without filters, so its random draws stay the same; then a member whose filter
  the message fails is skipped, as if it had discarded the copy unasked: no case of its could take the message, so
  it is never offered it, nor offered it again, and no discard is recorded. When every member is skipped or
  discards it, the copy is dropped at once. The "discarded by every recipient" warning appears only
  when the last copy is dropped without any claim. In Order Routing, only TallinnWarehouse can take
  a Tallinn order in the Warehouses group. Neither warehouse is offered a Pärnu order.
  The orchestrator checks a filter with its own copy of the comparisons of branch
  rules (`orchestrator/filters.py`): `source` is the message's publisher, even when the message has an attribute
  of that name, and a term on an attribute the message lacks fails. A comparison branch rules can't make, e.g. of a
  text with a number, lets the message through: its engine, which still checks its full condition, decides. For
  quotes, see "Quotes".
- **Randomness.** The member order comes from the orchestrator's own random generator, seeded from
  the simulation seed, so choosing a member never changes the engines' own random draws.

**Load balancing.** A group's policy in `load_balancing` decides only the order in which its members are offered
a copy; the round itself is the same for every policy (only subscribed members, never the publisher or a member
that discarded the copy, one by one, the first claim wins, a PENDING answer passes it to the next):

| Policy | The order of the members asked | Example |
|---|---|---|
| random (default) | a fresh shuffle | Tartu or Tallinn first, 50/50 |
| `weighted` | Draw by weight from remaining members | Weights of 8 and 2 give Tartu an 80% chance to go first |
| `preferred` | Fixed ranking | Try Tartu first, then Tallinn |

- **A weight is a preference, not a quota:** it says how often a member is asked first. Weights are relative
  (8 and 2 mean 80% and 20%), and members with weight 0 are asked last, in random order. A member that discards
  a copy or answers PENDING passes it on, so its share of the messages handled can end up lower: with 8/2 and
  Tartu unable to take every other order yet, Tartu handles about 40% of them.
- **Preferred is a ranking, not just a favorite:** with two members it equals weights 100/0, with three or more
  it also fixes the fallback order. Members not asked in a round are left out of it.
- **Decided at every offer round:** a copy waiting in the pool gets a fresh order each time it is offered: a new
  draw (weighted), the same ranking (preferred) or a new shuffle (random). Every draw comes from the
  orchestrator's generator, so the same seed gives the same run, and a configuration without `load_balancing`
  makes exactly the draws it made before policies existed.
- **Order of steps.** The engine with the earliest next event steps first; ties are broken by
  process name. Each organization builds its engines in name order. Together with the seed, this makes runs repeatable.

## Quotes

A process can ask a quote instead of throwing a message and hoping someone claims it: "can you deliver an iPhone
and two iPads within 3 days?" Members whose filter passes for at least one line
answer when they could have each line ready, and the orchestrator either books the items and replies accepted,
with the promised date, or books nothing and replies declined. The requester gets no individual estimates.
Members receive the stamped quote, including its limit. Prosimos uses the type, source and lines to estimate.
How a model asks a quote, and how a
Prosimos engine answers and holds its items, is in [messaging.md](messaging.md), "Quotes"; the
[Stock Reservation example](stock-reservation.md) runs it end to end.

**One step.** A message from `step()` that carries a quote (`message.quote`) is stamped as usual, and its lines
get ids of their own (`l1`, `l2`, ...), but it isn't put in the pool. In the same step, the orchestrator:

1. asks each member of the group that subscribes to the quote type, other than the requester, whose filter for the
   quote type passes for at least one of its lines, for its slots: `estimate()` answers, per line, when its first,
   second, ... matching item not promised yet would be ready. A line is checked as an engine estimates it: its
   attributes, with `source` the requester. A member asked gets the whole quote, and its estimate still decides
   line by line; a member not asked has no item that could match any line, and isn't reserved at;
2. plans the lines by the slot rule: each line takes the earliest unused slot across the members, and identical
   lines share one slot list, so they take its first, second, ... slot; a line with no slot makes the plan
   impossible. The plan's `ready_by` is when its latest line would be ready, and never before the quote's own time;
3. compares it with the limit, the quote's time plus its `within`, a date fixed once, when the quote is made;
   without `within` there is no limit (a backorder);
4. within the limit, books each line at its member (`reserve()`) and publishes the accepted reply; otherwise
   books nothing and publishes the declined one.

Asking, comparing, and booking happen at one moment, so no answer is stale. If no member passes, no member is asked
and the quote is declined, as when no member can serve it. `load_balancing` plays no part: it
orders the offers of ordinary messages only.

| Reply | Attributes |
|---|---|
| accepted, e.g. `QuoteAccepted` | `request`, `ready_by`, and `portions` (how many members hold lines) |
| Declined | `request` and `earliest`, the first feasible time or `None` if any line has no slot |

Replies are ordinary messages, published by the orchestrator: their source is `orchestrator`, and they are routed
like any message, in the same step; the requester catches them with a condition on `request`. A process named
`orchestrator` is therefore a load error (`A process can't be named orchestrator: the replies to quotes come from
the orchestrator under that name`). A quote without lines is accepted at once, ready by its own time, with
`portions` 0 and a warning (`ItemQuote m1 from Sales has no lines`).

The reply's `request` is the id of the quote's named single object.

**The book.** The orchestrator keeps each quote by its requesting process, the requester's object, and the quote
type: its state, its limit date, and which member holds each line, booked by which message. It never learns that
a quote was delivered; it asks the members holding lines whether their portion has moved on (`moved()`, with the
message that reserved the lines there) when a second quote, a modify, or a cancel comes. Some portion moved on,
and the quote is locked; every portion, and it is complete.

- **A second quote** of the same type from a case whose quote is open, nothing of it moved on, is declined at
  once, with a warning to use modify. After a decline, or once something
  of the first has moved on, as for an order that loops and quotes again, the second is answered as usual and
  replaces the first.
- **A modify** (a message of the quote's modify type, with its new list) is declined once some portion has moved
  on. Otherwise the lines in both lists, matched by their attributes, stay where they are, at the same member and
  in the same place of its queue; the added lines get slots by the slot rule, from the members whose filter passes
  for at least one of them; and `ready_by` is the latest of the
  kept and added lines, checked against the original limit date. Within it, the dropped lines are released, the
  added ones reserved, and the reply is accepted, with the new `ready_by` and `portions`; otherwise nothing
  changes and it is declined, with `earliest`. After a declined quote, a modify is a fresh quote of its list
  against the original limit date. A modify without a previous quote is declined with a warning. The members
  holding lines are asked whether their portion moved on, and release dropped lines, whatever their filter.
- **A cancel** (a message of the cancel type) releases every line at its member (`release()`), unless some
  portion has moved on: then it is too late, and nothing is released. A cancel of a declined, complete, or
  unknown quote does nothing. A cancel gets no reply. A case that ends with an open quote cancels it
  automatically ([messaging.md](messaging.md), "Quotes").

So a quote is locked when the first member's portion moves on, even before shipment. It can be neither canceled
nor modified, and the rest still ships. After a release, the orchestrator offers the group's pooled messages
again, so a freed item can take an ordinary message already waiting.

**One group.** At most one group may subscribe to a quote type. Without one, a nonempty quote is declined.
The orchestrator checks the first quote of each type. More than one subscribing group stops the run
(`ItemQuote m1 from Sales asks a quote of type ItemQuote, which
the groups ['Outlets', 'Warehouses'] subscribe to: a quote type must reach exactly one group`).

## Engine interface

Everything the orchestrator may ask of an engine; nothing else crosses that boundary. It follows the
Orchestrator Protocol (kept outside this repository). In code it is the `SimulationEngine` class in
`prosimos/multiprocess/orchestrator/protocol.py`, and `ProsimosEngine` implements it for a Prosimos simulation. To
add another kind of engine, implement these nine methods.

Identify a case by `process` and `case_id`, as in the CSV log. Every engine must give each object it creates
an id that starts with the creator's process name and is unique within that engine. Prosimos uses
`<process>-<type>-<8 hex>`, for example `TartuWarehouse-shipment-4f5d0ddc`. A received or picked object keeps
its original id.

At the end of the run, the runner checks the ids each engine reports as created. If two processes
report creating the same id, the run stops before writing the merged CSV, combined OCEL or JSON report. The error
names the id and both processes. Requested process files have already been written by then.

Nobody outside an engine sees its inside: no process may read or change another process's cases, queues,
resources, attributes or logs, and the orchestrator doesn't look inside engines either. Anything
that passes between processes is a message: it leaves an engine as the result of `step()` and enters
another through `deliver()` for ordinary messages or the quote calls for quotes. Engines never call the orchestrator.

| Method | Returns | Called |
|---|---|---|
| `subscriptions()` | message type -> its filter | once, at the start |
| `next_event_time()` | date and time, or `None` | before every step |
| `step()` | list of published messages | to perform one event |
| `deliver(message, now)` | `CLAIMED`, `DISCARDED` or `PENDING` | to offer one message to an engine |
| `estimate(message, now)` | Ready times per line id, earliest first | Ask a member about a quote |
| `moved(message, now)` | Whether any line has moved on here | Check a reservation |
| `reserve(message, line_ids, now)` | nothing | to book a quote's lines at a member |
| `release(message, line_ids, now)` | nothing | to free lines a member booked |
| `finish()` | an `EngineReport` | once, after the loop stops |

The first four are the messaging calls; `estimate()`, `moved()`, `reserve()`, and `release()` are the quote
calls, for a process that asks the members of a group whether they could deliver. Like `deliver()`, they take
the stamped message, with its id and source, and the quote it asks is `message.quote`. `finish()` is a lifecycle
call that publishes and delivers nothing.

**`subscriptions()`**: the message types this process consumes. For a Prosimos engine, the types
under `consume` in its model ([messaging.md](messaging.md)). Each type comes with a filter (`Filter`): alternatives
of fixed terms, each a message attribute, or `source` for its publisher, compared with a fixed value
(`FixedTerm`: attribute, comparison, value); a message passes when it meets every term of at least one alternative.
A Prosimos engine builds it from all its `consume` entries of the type, each condition kept to its terms with a
fixed value: a term against a case attribute, object types included, stays in the process, so an entry without a
condition, or an alternative without a fixed term, lets every message through (`Filter()`). In Order Routing,
TartuWarehouse's filter for OrderPlaced is `city = Tartu` or `city = Tapa`, and Sales's for Shipment lets every
message through. The orchestrator offers a message only to members whose filter it passes ("Message routing").

**`next_event_time()`**: the date and time of what the engine will do on its next `step()`, or `None`
when it has nothing to do right now. `None` doesn't mean finished: cases waiting for a message don't
count, and a delivered message can give the engine work again. Work waiting in a batch to fire does
count. Times are absolute dates, so answers from different engines can be compared; all engines get
the same start time. An engine handles its events strictly in time order, so it never goes back in
time. The first call prepares a Prosimos engine (it generates the arrival times of all its cases);
after that, asking twice gives the same answer.

**`step()`**: performs exactly one event and returns the messages it published (often none). This is
the only way to publish. The orchestrator calls it only after `next_event_time()` returned a time.
A Prosimos engine may instead release messages it held until they were due; `next_event_time()`
announces that step like any other.

**`deliver(message, now)`**: offers one message at time `now` and returns a `Verdict`:

- **`CLAIMED`** is a commitment: one or more cases take the message at `now`, and
  this copy is never offered to anyone again.
- **`DISCARDED`** is permanent: the engine will never want this message, even after its state
  changes, so it is never offered to this engine again.
- **`PENDING`**: not now; it may be offered again later. An engine that isn't sure must answer
  `PENDING`.

It is the same per-message acknowledgment that message brokers such as RabbitMQ use (ack, reject,
requeue).

**`estimate(message, now)`**: per line id of `message.quote`, the times this member's matching items not yet
promised would be ready, earliest first (its `Slots`); a line it can't serve gets no times. It changes nothing.
How a Prosimos engine estimates is in [messaging.md](messaging.md), "Quotes".

**`moved(message, now)`**: whether some line that `message`, a quote or modify, reserved at this member has
already moved on by `now`; it changes nothing. A Prosimos engine's portion moves on all at once.

**`reserve(message, line_ids, now)`** books those lines of the quote at this member, for its requester;
**`release(message, line_ids, now)`** frees lines it booked. A Prosimos engine opens booked lines in a queue that
its items take in order, and returns a freed line's item to the shelf ([messaging.md](messaging.md), "Quotes").

**`finish()`**: called once on every engine after the loop stops, i.e. when no engine has a next
event. It returns an `EngineReport` with the engine's stalled cases, the warnings it raised during the
run (including while it was built), its message records (`published` and `claimed`, each a list of `MessageSide`:
the message id, case id, element id, and the end's `activity`, `at`, and `enabled`),
the objects it created (`created_objects`), the objects of its organization's catalogues its cases held, each
attribute with values through the last logged task completion, and without values for a catalogue
its process may not use (`catalogue_access`) (`catalogue_objects`), the element id
of each log row (`logged_elements`), the log itself (`log_columns`, `log_rows`),
every object joining one of its cases (`joined_objects`), the place
of each log row's completion among the events at its time (`logged_orders`) and of its start
(`logged_start_orders`), each type's `link_events` and qualifiers (`link_qualifiers`), the object links (`o2o_links`),
and when each quote's portion held here moved on (`moved`, by the id of the message that reserved it).
The runner adds the stalled cases
and warnings to the run report, tagged with the process name, joins the records into `message_records`, and uses the
objects and rows for the OCEL output; the orchestrator uses the moves for the broken promises.

A Prosimos engine learns each message's id without any change to the interface: the orchestrator
stamps the id on the very `Message` objects `step()` returned, and `deliver()` receives the stamped
copy.

A Prosimos engine collects its own warnings: Prosimos writes warnings to one list shared by all
engines (`warning_logger`), so `ProsimosEngine` hands Prosimos its own list for the duration of each
of its methods, and two engines' warnings never mix. Prosimos's end-of-run usage statistics
(`find_issues`, e.g. "element used in less than 1% of cases") aren't included.

## Limitations

- **Outside the interface.** Building an engine (from a BPMN file, a JSON file, a number of cases and
  the start time) happens outside the nine methods; its log comes back in its final report (`finish`).
- **Quotes:** a quote is locked when its first portion moves on, so a later modify or cancel is too late even for
  the portions that haven't moved yet; at most one group subscribes to a quote type. Each requester can have one
  open quote per request object and quote type. The estimate's approximations are in
  [messaging.md](messaging.md), "Limitations".
- **Catalogue.** See [catalogue.md](catalogue.md) for its limitations.
