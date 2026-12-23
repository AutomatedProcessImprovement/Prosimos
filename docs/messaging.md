# Messages in a process model

In a multi-process simulation ([orchestrator.md](orchestrator.md)), Prosimos processes exchange
messages: an order placed in Sales is announced to the warehouses, and a Sales case waits until its
shipment arrives. A Prosimos process model is a BPMN file plus a JSON settings file, and messages
use both:

- the **BPMN model** says *where* a case publishes a message or waits for one, with standard BPMN
  message events;
- the **JSON settings** say *what* is published or accepted there, in a `messages` section.

A model without a `messages` section behaves exactly as before: it publishes nothing and
subscribes to nothing.

## BPMN: where

| BPMN element                                        | Meaning                                   |
|-----------------------------------------------------|-------------------------------------------|
| intermediate message throw event, message end event | the case publishes a message here         |
| intermediate message catch event                    | the case waits here for a message         |
| message start event                                 | a message starts a new case               |

An event is a message event when it has a `messageEventDefinition`.

Intermediate throw events take no time: a case passes them instantly, whether they are message
events or have no definition at all (a milestone). They appear in the log only when intermediate
events are logged (`--is_event_added_to_log`). Signal, escalation, compensation and link throw
events are rejected when the model is loaded (`throw event <id> of kind <kind> is not supported`):
they stand for behaviour the simulator doesn't have, so silently passing them would change the
model.

## JSON: what

The Sales process of the [Order Routing example](order-routing.md) places an order, announces it, and
waits for the shipment of that order (model: `testing_scripts/assets/order_routing/`):

```
Start ──> Place order ──> (Throw_OrderPlaced) ──> (Catch_Shipment) ──> Close order ──> End
                              publishes               waits for
                              OrderPlaced             Shipment of this order
```

```json
"messages": {
  "publish": [
    {"event_id": "Throw_OrderPlaced", "type": "OrderPlaced",
     "attributes": ["object_id", "city"]}
  ],
  "consume": [
    {"event_id": "Catch_Shipment", "type": "Shipment",
     "condition": [[{"attribute": "order_id", "comparison": "=",
                     "case_attribute": "object_id"}]],
     "qualifier": "received shipment"}
  ]
}
```

`qualifier` names the OCEL link from Close order to the shipment (see **qualifier** below).

**publish**: each entry names a publishing event, the message `type`, and the `attributes` the
message carries (optional, default none). Their values are copied from the case when it passes the
event. `object_id` is a reserved name for the id of the case's object: its object type followed by its number,
e.g. `order-7` (`Sales-7` for a process without an object type, see [orchestrator.md](orchestrator.md)), so a
process's cases get unique ids without a new attribute. Processes sharing an object type each number their own
cases, so between them an id is unique only together with the process, the message's `source`; the OCEL output
gives every object an id of its own.
In a process with an `objects` section, `attributes` may also name any of its object types, created, received,
or picked, and the message carries the case's value for it: a single type's plain id, else the type's list (a
catalogue type's with its repeats). See "Objects in messages" for the values of those objects.

**consume**: each entry names a catch event (or the start event, see "Processes started by
messages"), the message `type` it accepts, and an optional `condition`; without one, any message of
that type is accepted. The process subscribes to every type listed under `consume`.

**copy** (optional, on any `consume` entry) maps case attributes to message attributes: when the
entry accepts a message, the listed message attributes are written into the case.
`"copy": {"order_id": "object_id"}` sets the case's `order_id` to the message's `object_id`; `source`
can be copied too. A copied name counts as declared, so the process can publish it later (e.g.
`Shipment{order_id}`). The target can't be `object_id`, which is reserved.

- **At a start event**, the values go into the new case, on top of its drawn case attributes, before
  it starts: the Tartu warehouse's case gets `order_id = order-3` and later publishes
  `Shipment{order_id: order-3}`.
- **At a catch event**, they go into the waiting case that claims the message, at the time of the
  claim, replacing earlier values. Sales waiting for `Shipment{order_id, tracking_no}` with
  `"copy": {"tracking_no": "tracking_no"}` can then publish `OrderClosed{object_id, tracking_no}`.

Copied values are ordinary case attribute values from then on: later gateways, conditions,
published messages and the log see them. To make a copied value such as a customer id an OCEL object,
see [catalogue.md](catalogue.md). Every copy target gets a column in the event log, even when
it isn't a declared attribute (like the warehouse's `order_id`); the cell stays empty until a value
is copied. A message without one of the listed attributes
leaves that case attribute unchanged, with one warning per event and attribute.

**append** (optional, on any `consume` entry) keeps every value instead of the last one. With `collect`,
`copy` overwrites: a package that collected items 12, 17 and 23 only remembers 23. `append` maps case
attributes to message attributes like `copy`, but adds the message attribute's value of every claimed
message to a list in the case. In Order Management, each item sends its own id (`object_id` is reserved: the
publishing object's own id), and the package keeps them all:

```
warehouse.json:  "publish": [{"event_id": "End_Picked", "type": "ItemPicked",
                              "attributes": ["order_id", "item_index", "customer", "object_id", "weight"]}]
packaging.json:  "consume": [{"event_id": "Catch_Items", "type": "ItemPicked", ..., "append": {"item_ids": "object_id"}}]
```

After the collect, `item_ids = ["item-12", "item-17", "item-23"]`, in claim order.

- Each message carries one value; the list exists only inside the receiving case.
- The list starts empty when the case is created, and grows by one value per claimed message, at a start
  event (the message that starts the case) and at a catch event alike. A message without the attribute adds
  nothing, with one warning per event and attribute.
- The list is an ordinary case attribute value: messages can publish it, and the log has a column for it,
  holding the list as JSON text, e.g. `["item-12", "item-17"]` (`[]` before the first claim). In the
  OCEL output it is an object attribute if the process lists it in `ocel_attributes`, also as JSON text since
  OCEL attribute values are single values, with one value per change.
- If the list holds catalogue ids, a reference on it links each of them ([catalogue.md](catalogue.md), "A list
  of ids").
- An appended attribute can't also be in the entry's `copy`, in another entry's `copy` (which would
  overwrite the list), or in the process's `case_attributes` (whose value is drawn, not a list that starts
  empty).

**aggregate** (optional, on any `consume` entry) writes a value computed over the messages claimed into
the case: `sum`, `count`, `min` or `max` of a message attribute. A package's weight is the sum of its
items' weights:

```
packaging.json:  "consume": [{"event_id": "Catch_Items", ..., "aggregate": {"weight": {"sum": "weight"}}}]
```

With items weighing 1.2, 0.8 and 2.1, the package weighs 1.2 after the first claim, then 2.0, then 4.1.

- The value is updated at every claim, so it is right after the last one. Entries aggregating into the same
  case attribute share its values, as with `append`: in a package started by its first item and collecting
  the rest at a catch event, the first item counts too. Each must use the same function.
- A sum or count starts at 0 when the case is created; a min or max has no value until the first message. The
  OCEL output leaves the starting 0 out, and writes only the last of several values at the same moment
  ([orchestrator.md](orchestrator.md), "Output").
- **initial** (optional, next to the function) is a number already in the pile before any message: the case
  starts with it, and the function works over it and the messages claimed. A count adds the messages to it; a
  sum, min or max takes it as one more value, so for a min it works as a ceiling, for a max as a floor. A
  package that weighs 0.5 empty:

  ```
  "aggregate": {"weight": {"sum": "weight", "initial": 0.5}}
  ```

  With items weighing 1.2, 0.8 and 2.1, it weighs 0.5 when created, then 1.7, 2.5 and 4.6. It is still a
  starting value no message wrote, so the OCEL output leaves it out until the first message, as the starting 0.
  Any number, negative too; every entry aggregating into one attribute gives the same initial, or none.

  | Function | `"initial": 5`, messages 476 and 99.99         | `"initial": 5`, no messages |
  |----------|------------------------------------------------|-----------------------------|
  | `sum`    | 580.99                                         | 5                           |
  | `count`  | 7                                              | 5                           |
  | `min`    | 5 (initial takes part: it works as a ceiling)  | 5                           |
  | `max`    | 476 (initial takes part: it works as a floor)  | 5                           |
- `count` counts the messages that have the attribute; `sum`, `min` and `max` take numbers. A message
  without the attribute, or with a value that isn't a number (for `sum`, `min` and `max`), is skipped, with
  one warning per event and attribute.
- A sum is rounded once, at the end, so it doesn't depend on the order of the messages: 1.2, 0.8 and 2.1
  add up to 4.1 in any order, where adding them one by one may give 4.1000000000000005. A sum of whole
  numbers is a whole number.
- The value is an ordinary case attribute value: messages can publish it, the log has a column for it, and
  in the OCEL output it is an object attribute if the process lists it in `ocel_attributes`, with one value per
  change.
- An aggregated attribute can't also be in the entry's `copy` or `append`, in another entry's `copy` or
  `append`, or in the process's `case_attributes`.

**Starting fresh on a loop back.** A case that reaches a catch event it already reached before, back through a
loop, starts the `append` lists and `aggregate` values of that event's entries over: `[]`, or the aggregate's
`initial` (0 for a sum or count without one, no value for a min or max), as at the first wait, and a `with` over a
restarted list follows it ([catalogue.md](catalogue.md)). A truck that loads packages, delivers them, and comes back
for more takes P1, P2 and P3 (30 kg) in round 1, and in round 2 `package_ids = ["P4", "P5"]` and `load = 12`, not
the five and 42. Values other entries, `copy`, or `with` wrote otherwise stay as they are. The OCEL output writes
each restarted value as cleared at the moment the case gets back to the event, so the file doesn't show the last
round's values while it waits; the new round's first message writes the new value
([orchestrator.md](orchestrator.md), "Output"). There is no setting: a running total across rounds would need an
attribute of its own.

**capacity** (optional, on a catch event's entry) says how many waiting cases one message resumes, as a
min and a max, the mirror of `collect`: while fewer than min cases are waiting, the message waits; with min
waiting, it resumes them and any others waiting, up to max, oldest first. It never waits to fill up to max.
Without `capacity`, a message resumes one case.

```
"capacity": {"min": 2, "max": 4}                   each bound a number, or {"attribute": ...} read from the message
"capacity": {"min": 2}                             without max: no limit
"capacity": 2                                      (1, 2)
"capacity": {"attribute": "capacity"}              (1, capacity)
```

For example, orders waiting at the dock and a truck taking at least 2 of them, up to its capacity:

```json
{"event_id": "Catch_Truck", "type": "Truck",
 "condition": [[{"attribute": "dock", "comparison": "=", "value": "Tartu"}]],
 "capacity": {"min": 2, "max": {"attribute": "capacity"}},
 "copy": {"truck_id": "object_id"}}
```

**collect** (optional, on a catch event's entry) says how many matching messages a case claims there
before it continues, as a min and a max: the case waits until it has claimed min messages; at that moment
it also takes every other matching message offered then, up to max, and continues. It never waits to fill
up to max; to wait for more but leave after a while, race the catch event with a timer (see "Races at
event-based gateways"). Without `collect`, one message is enough.

```
"collect": {"min": 2, "max": 5}                   each bound a number, or {"case_attribute": ...} read from the case
"collect": {"min": {"case_attribute": "items"}}   without max: no limit
"collect": 3                                      (3, 3)
"collect": {"case_attribute": "items"}            (items, items)
"collect": "all"                                  (1, no limit): the next message, and every other one offered then
"collect": 0                                      (0, 0): passes straight on
```

For example, an order waiting until an `ItemReady` has come for each of its items:

```json
{"event_id": "Catch_Items", "type": "ItemReady",
 "condition": [[{"attribute": "order_id", "comparison": "=", "case_attribute": "object_id"}]],
 "collect": {"case_attribute": "items"}}
```

**same** (optional, with `collect`) lists message attributes that every message a case collects there must
share: the first message it claims (the oldest waiting, or the first to arrive) sets their values, and every
later one must have the same. It works with any min and max. For example, a package taking the oldest
waiting item and then all waiting items of the same customer:

```json
{"event_id": "Catch_Items", "type": "ItemPicked",
 "collect": "all", "same": ["customer"], "copy": {"customer": "customer"}}
```

With items i1, i4 and i7 of customer c3 and i2 of customer c8 waiting, in that order, a package takes i1, i4
and i7; i2 stays for the next package. A message without one of the listed attributes doesn't match, with one
warning per event and attribute.

**fan_out** (optional, on a `publish` entry) publishes several messages at once, one per object: a
fixed number such as `3`, or `{"case_attribute": "items"}` to read it from the case when it passes the
event. Without it, the entry publishes one message. `index` is a reserved name for the message's
number, 1..N, and can only be listed on an entry with `fan_out`; together with `object_id` it identifies
the object (`order-7` item 2), e.g. for the receiver to copy into its new case. For example, an order
announcing each of its items, so that Picking starts one case per item:

```json
{"event_id": "Throw_Items", "type": "ItemOrdered",
 "fan_out": {"case_attribute": "items"},
 "attributes": ["object_id", "index"]}
```

This is how an object-centric event log records it: one event (e.g. Place order) linked to N new
objects. A loop publishing one message per round would put N extra events and a counter task into
the log, and would be discovered as a loop rather than as one event creating N objects. The fan-out
stays on the sending side: a start event still starts exactly one case per message.

The third form, `{"list": <case attribute>, "as": <attribute name>}`, is the mirror of `append`: it
publishes one message per entry of a list in the publishing case, each carrying its own entry under the
name `as`. The list is one that `append` filled, one copied from a message that carried a list, or one picked
by a reference with `quantity` ([catalogue.md](catalogue.md), "Quantity"), as Order Management's Sales sends one
`ItemOrdered` per product it picked, or an object type's list, where a catalogue type's repeats each send a
message of their own. For example, a package telling each of its items that it was packed, while
each item waits for its own:

```
packages.json:      "publish": [{"event_id": "Throw_Packed", "type": "Packed",
                                 "fan_out": {"list": "item_ids", "as": "item_id"}, "attributes": ["object_id", "index"]}]
packed_items.json:  "consume": [{"event_id": "Catch_Packed", "type": "Packed",
                                 "condition": [[{"attribute": "item_id", "comparison": "=", "case_attribute": "object_id"}]]}]
```

With `item_ids = ["item-0", "item-1", "item-2"]`, the package publishes 3 messages:
`Packed{object_id: package-0, index: 1, item_id: item-0}`, then `index: 2, item_id: item-1` and
`index: 3, item_id: item-2`, in the order of the list. Each item takes the one with its own id.

- `as` is added to every message; it isn't listed in `attributes`, and can't be `object_id` or `index`.
- `index` is the entry's position, 1..N, as with the other forms; list it in `attributes` to send it.
- A missing or empty list publishes nothing, with one warning per event.

**fan_in** (optional, on a `publish` entry) is the mirror of `fan_out`: the parts of several cases make one
message. Each case that passes the event hands in its part and moves on, and a group's message goes out once
it has `fan_in` parts: a fixed number, or `{"case_attribute": "items"}`, read from the case. With `same`, the
cases with the same values of its attributes form a group, one group per value. Without it, all parts of the
entry form one group at a time ("any 5 parcels"); once it is sent, the next part opens a new group. For
example, the items of an order, picked separately, sending one `OrderPicked` once all of them are picked:

```json
{"event_id": "Throw_OrderPicked", "type": "OrderPicked",
 "fan_in": {"case_attribute": "items"}, "same": ["order_id"],
 "attributes": ["order_id", {"item_ids": "object_id"}, {"total_weight": {"sum": "weight"}}]}
```

The attributes take the shapes of `copy` and `with` ([catalogue.md](catalogue.md)):

- a plain name, which must be in `same`, is sent once, since every member has the same value; without `same`,
  no attribute is sent by its plain name;
- `{"item_ids": "object_id"}` sends a list of the members' values, in the order their parts came in;
- `{"item_ids": "item"}` gathers IDs of the object type `item` in that same order. For a single type, each member
  contributes its ID if it holds one. For a list type, each member contributes its IDs in list order to one flat list.
  An empty list contributes no IDs, and repeated IDs are kept;
- `{"total_weight": {"sum": "weight"}}` sends a function over the members' values: `sum`, `count`, `min` or
  `max`, with an optional `initial`, as for `aggregate`.

`object_id` and `index` aren't sent by their names: the message has several publishers, and it is one
message, not one of a numbered series. A member's own id goes into a list, as `item_ids` above. Each member is
a publisher of the message, so `qualifier`, `o2o` and `carry` link each one, as for an ordinary message: each
item's throw event writes an event of its own for its part, linking the package, and the package's message start
links all its items.

`deadline` (optional, with `fan_in`) sends a group that isn't complete in time with the parts it has:
`{"weeks" | "days" | "hours": n}`, as for catalogue changes ([catalogue.md](catalogue.md)). A group isn't a case,
since its members have moved on, so BPMN has nowhere to draw the timer; the deadline is a setting of the entry.
Its clock starts at the group's first part. With `"deadline": {"hours": 1}`, an order whose items are picked
at 10:00, 10:40 and 11:20 sends `OrderPicked` with the first two at 11:00; the third opens a new group, which
is sent at 12:20 with that one item. A part handed in exactly at the deadline is in that message: the deadline
is inclusive, as a catalogue change is valid from its moment on, inclusive. Like a race timer, a deadline is due
one microsecond late, so its message goes out 1 µs after the deadline, after every part of that instant.

With a deadline, `fan_in` can also be `{"min": a, "max": b}`, each a whole number or `{"case_attribute": ...}`,
as for `collect`.
"Wait until 3 parcels are gathered, or leave with what you have after 2 days, but with at least 2":

```json
"fan_in": {"min": 2, "max": 3}, "same": ["route"], "deadline": {"days": 2}
```

1. a group with max parts is sent at once;
2. when the deadline passes with at least min parts, it is sent at the deadline;
3. when the deadline passes with fewer, it stays open and is sent the moment its min-th part comes in:

```
Mon 10:00  parcel-1 -> group opens, deadline Wed 10:00
Wed 10:00  deadline, only 1 parcel (< min 2) -> keeps waiting
Wed 16:00  parcel-2 -> min reached after the deadline -> the message goes out at Wed 16:00 with 2
```

A plain number or `case_attribute` means min = max, except that with a deadline min is 1 (any group is sent at
its deadline). The receiver can tell a short group from a full one by counting its parts, e.g.
`{"parcels": {"count": "object_id"}}` in the attributes.

**qualifier** (optional, on any entry) makes this end of the message write an OCEL event of its own per case,
element and moment, named after the event, with links it qualifies: on a `publish` entry, the links to the cases
that took the messages; on a `consume` entry, the links to the cases that published them
([orchestrator.md](orchestrator.md), "One event linked to many objects"). Without it, this end writes no event
and no links. Each process decides only about its own end: with `"qualifier": "item"` on the entry above, items
ordered writes one event, linked to each new item as `item`, and the items' message start writes an event linked
to their order only if the items' consume entry has a qualifier too. In Order Management it doesn't. It must be a
non-empty string.

**o2o** (optional, on any entry) links the objects of the cases on the two ends of each message
directly, as OCEL's object-to-object links, qualified by its value: on a `publish` entry, from the
publishing case's object to the object of every case that took the message; on a `consume` entry,
from the taking case's object to the publisher's. Without it, no such link is written. With
`"o2o": "comprises"` on the entry above, each order comprises the items it started; with
`"o2o": "contains"` on Packaging's `ItemPicked` entry, each package contains the items whose messages it
took. A link is written once, however many messages give it. It must be a non-empty string.

**carry** (optional, on an entry with a `qualifier`) passes this end's links on to the later events of the same
case ([orchestrator.md](orchestrator.md), "One event linked to many objects"): with `true`, every later event of
the case also links the objects this entry's messages linked; with a list of activities (names or ids of tasks or
message events, as in a reference's `link_events`), only those. Later means after the message's own event.
Without it, a link stays on its message event. In Order
Management, Sales's `ItemOrdered` entry and Packaging's `ItemPicked` entry have `"carry": true`: confirm order,
payment reminder and pay order link the order's items, and create package, send package and its delivery events
the package's items. A case with several entries carries only the links of those that say
so, e.g. an order's items to every later event but a shipment it received only to `["confirm delivery"]`. A
carried link needs its role word, so `carry` without a `qualifier` on the same entry is a load error, as is an
activity that isn't a task or message event of the model, or a message event whose entry has no `qualifier`: it
writes no event, so the link would never appear.

One event may appear in several entries: under `publish`, passing it publishes one message per
entry (or `fan_out` messages); under `consume`, a case waiting there accepts any of the entries' types. To wait
for all of them, use one catch event per message.

### Conditions

A condition uses the same format as Prosimos's branch rules: a list of alternatives, each a list of
terms. A message is accepted when all the terms of at least one alternative hold. Each term reads
"the message's `attribute` `comparison` X", where X is either a fixed `value` or an attribute of the
waiting case:

| Term                                                                          | Reads as                                                 |
|-------------------------------------------------------------------------------|----------------------------------------------------------|
| `{"attribute": "source", "comparison": "=", "value": "TartuWarehouse"}`       | the message was published by TartuWarehouse              |
| `{"attribute": "weight", "comparison": "in", "value": [5, 10]}`               | the message's `weight` is between 5 and 10               |
| `{"attribute": "order_id", "comparison": "=", "case_attribute": "object_id"}` | the message's `order_id` is this case's id (correlation) |
| `{"attribute": "price", "comparison": "<=", "case_attribute": "budget"}`      | the message's `price` is at most this case's `budget`    |

`attribute` is a message attribute, or `source` for the process that published the message.
Comparisons are those of branch rules: `=`, `!=`, `<`, `<=`, `>`, `>=` and `in` (with a fixed
`[low, high]`).

When `case_attribute` names a type in the process's `objects` section, `=` compares object IDs.
For a single type, the message value must equal the ID the case holds. For a list type, the message
may carry one ID or a list of IDs. It matches if the case holds at least one of them.

```json
"condition": [
  [ {"attribute": "order_id", "comparison": "=", "case_attribute": "object_id"},
    {"attribute": "status", "comparison": "!=", "value": "cancelled"} ],
  [ {"attribute": "source", "comparison": "=", "value": "HeadOffice"} ]
]
```

reads: (the shipment is for this case AND isn't cancelled) OR (it comes from HeadOffice).

## Validation

The section is checked when the model is loaded. An invalid section stops loading with an
`InvalidSimScenarioException` that names the entry, e.g.
`Invalid 'messages' section: messages.consume[0]: event_id 'Timer_Cancel' is an intermediateCatchEvent, expected an intermediate message catch event`.

- The section holds only `publish` and `consume`, each a list.
- No key is unknown: in the section, its entries, their `fan_out`, `fan_in`, `collect` and `capacity`, and
  condition terms. A misspelled key would otherwise be ignored and change the run without any message:
  `messages.consume[0]: unknown key 'colect'; allowed: aggregate, append, capacity, carry, collect, condition, copy, event_id, o2o, qualifier, same, type`.
- Every `event_id` exists in the BPMN model.
- A `publish` event is an intermediate message throw event or a message end event.
- A `consume` event is an intermediate message catch event or a message start event.
- `type` is a non-empty string.
- `attributes` is a list of names, each `object_id`, `index` (only with `fan_out`) or a declared case,
  global or event attribute, and not fan_out's `as`.
- `fan_out` is either a whole number of at least 0, `{"case_attribute": <declared attribute>}` or
  `{"list": <declared attribute>, "as": <name other than object_id and index>}`, and only on a `publish`
  entry: only throw and end events publish, and a start event starts exactly one case per message.
- `fan_in` is a whole number of at least 1 or `{"case_attribute": <declared attribute>}`, only on a
  `publish` entry, and not together with `fan_out`, since one turns several cases into one message and the
  other one case into several messages. Its `same`, if given, is a non-empty list of declared attributes, each
  listed once. Its `attributes` are plain names in `same`, `{<name>: <attribute>}` lists or `{<name>: {<function>:
  <attribute>}}` functions, each name sent once and each attribute declared or `object_id`; not `index`, and
  not `object_id` by its name. A plain name not in `same` (any plain name, without `same`) is rejected, since
  the members may differ in it: the error says to send it as a list or a function.
- `deadline` is `{"weeks" | "days" | "hours": n}`, n a number above 0.
- `fan_in` `{"min": a, "max": b}` has both, each a whole number of at least 1 or `{"case_attribute": <declared
  attribute>}`, and a fixed max isn't below a fixed min. It needs a `deadline`: without one, a group is sent
  only once it has max parts, so min would never count.
- A list or a function in `attributes`, `same` and `deadline` are only on an entry with `fan_in`.
- A catch event under `consume` has exactly one incoming arrow, since a case waits there once:
  waiting and `collect` are counted per case and event, so two tokens of one case can't wait at one
  event. Otherwise, the error says to draw one catch event per path, or a gateway before it. A message
  end event may have several incoming arrows; it publishes once per arriving token.
- After an event-based gateway with a branch that waits for a message (a race, see "Races at
  event-based gateways"), every branch is a message catch event or a timer, and no branch has a fixed
  `collect` of 0.
- A consume entry may declare `"objects": ["item", "order"]`. Each named message field holds one object ID or a list
  of IDs of that type. Type names must be distinct, non-empty strings. The list defaults to empty. A process with
  `object_type` cannot declare this key, even with an empty list. The loader currently only records these names.
- On a publish entry, `"object_attributes": {"item": ["weight"]}` declares the message values belonging to an
  object of each named type. Include a single type's ID in `attributes`. For a list type, use `fan_out` over
  that type's list. A fan-in entry may instead gather a type's ids from its members, e.g. `{"item_ids": "item"}` in
  `attributes`. The process must know each value from creating the object (including its list-entry attribute)
  or from a consume entry for that type. Different types may both name `weight`. Each type's list must contain
  distinct, non-empty names. The mapping defaults to empty and requires a process without `object_type`.
  The values travel in the message's objects part (see "Objects in messages").
- On a consume entry, `"object_attributes": {"item": ["weight", "price"]}` identifies message values belonging to
  the received item. Each type must appear in the same entry's `objects`, and its attribute names must be distinct,
  non-empty strings. The mapping defaults to empty. A process with `object_type` cannot declare this key.
  The values come from each received object's group in the message's objects part (see "Objects in messages").
  `copy`, `append`, and `aggregate` read only the flat attributes.
- `copy` maps case attribute names to message attribute names, and doesn't set `object_id`.
- `append` does the same; its attributes are in no entry's `copy` and not in `case_attributes`.
- `aggregate` maps case attribute names to one function (`sum`, `count`, `min` or `max`) and a message
  attribute, with `initial`, if given, a number, and doesn't set `object_id`; its attributes are in no entry's
  `copy` or `append`, not in `case_attributes`, and every entry aggregating into one attribute uses the same
  function and the same initial.
- `capacity` is a whole number of at least 1, `{"attribute": <name>}`, or `{"min": <bound>, "max":
  <bound>}` (max optional) with each bound a whole number of at least 1 or `{"attribute": <name>}`; a fixed
  min isn't above a fixed max. It is only on a catch event: a start message starts exactly one case.
- `collect` is a whole number of at least 0, `"all"`, `{"case_attribute": <name>}`, or `{"min": <bound>,
  "max": <bound>}` (max optional) with each bound a whole number of at least 0 or `{"case_attribute":
  <name>}`. A fixed min isn't above a fixed max, and a max of 0 doesn't come with a min read from a case
  attribute.
- `collect` is only on a catch event with exactly one `consume` entry: a case waiting there keeps one
  count, so it must be clear which messages it counts. To accept several variants of one type, use one
  entry with alternatives in its condition; to wait for several kinds, use one catch event per type.
- `collect` isn't on a start event: a start event turns one message into a new case, and before that
  case exists nothing holds the earlier messages or tells which ones belong together. Start on the
  first message instead, then collect the rest at a catch event right after the start (e.g. a picking
  batch: start on 1 order, then `"collect": 4`). The rest is a fixed number, or a case
  attribute holding the remaining count, since a count can't do arithmetic.
- `collect` and `capacity` aren't on the same entry (see "Many messages for many cases").
- `same` is a non-empty list of message attribute names, each listed once, on an entry with `collect`:
  without one, a case takes a single message, so there is nothing to compare it with.
- `qualifier` and `o2o`, where given, are non-empty strings; `carry` is `true`, `false` or a list of the model's
  tasks and message events (names or ids), a message event only if its entry has a `qualifier`, and `carry` only
  on an entry with a `qualifier`.
- A start event's condition (a `consume` entry on a start event) uses only fixed values and `source`,
  not `case_attribute`: there is no case yet to compare with.
- `quote` (see "Quotes") has no unknown key, in itself or its `within`; it needs `quantity`, `accepted`,
  `declined`, and `cancel`, each type a non-empty string, and the entry's own type and the quote's four types are
  all different. Its cancel and modify types each have a publish entry of their own in the process.
- `quantity` takes the forms of `fan_out`, a fixed number of at least 1 (a quote of zero lines makes no sense),
  and its `as` isn't `object_id` or `index`; `within` is a period as for a `deadline`, or one unit, weeks, days, or
  hours, with a `case_attribute` that is a declared case, global, or event attribute.
- A `quote` isn't on an entry with `fan_out` or `fan_in`, and its lines carry neither `index` (a modify matches
  lines by their attributes) nor `portion_size`, which is reserved for the item's claim, in `attributes` or as
  `as`.
- A `consume` entry for a quote's accepted or declined type, in the requesting process, has a condition on
  `request` in every alternative, else it would take the replies to other objects' quotes:
  `messages.consume[0]: QuoteAccepted at 'Quote accepted' has no condition on request: it would take the replies to other objects' quotes`.
- `condition` is a non-empty list of non-empty lists of terms.
- A term has `attribute`, a known `comparison`, and exactly one of `value` and `case_attribute`;
  `in` takes a fixed `value` `[low, high]`.

## Publishing

When a case passes an event listed under `publish`, the engine builds the message and returns it
from `step()` at the time the case passes the event. Several messages due at the same time (two
throw events in a row, one on each of two parallel branches, several cases at once) come out of one
step, ordered by case id, then by the order in which the case passed the events.

Attribute values are taken at that time. A declared attribute without a value yet for this case
(e.g. an event attribute of a task the case hasn't done) is sent as `None`, with one warning per
event and attribute in the engine's warnings.

An entry with `fan_out` reads the number at that time too, and publishes that many messages at once, in
order of `index` 1..N. A fan_out of 0 publishes nothing; a value that isn't a whole number of at least 0
(or no value) publishes one message, with one warning per event and attribute. Over a list, it publishes
one message per entry, in the order of the list; a missing or empty list publishes nothing, with one
warning per event.

An entry with `fan_in` publishes nothing for a single case. A case passing its event doesn't wait there: at
that time it hands in its part, its values of `same` and of the attributes the message lists or computes over,
and goes on. The part goes on the pile of its group, and the part that completes the pile publishes the one
message, at its own time:

```
item-1 picked 10:00 -> hands in its part, moves on
item-2 picked 11:30 -> hands in its part, moves on
item-3 picked 14:00 -> hands in its part -> at 14:00:
                       OrderPicked {order_id: "order-7", item_ids: ["item-1", "item-2", "item-3"], total_weight: 1.7}
```

- The first part of a group decides its size, and its min and max. A size that isn't a whole number of at
  least 1 (or no value) gives a size of 1 when its part opens a group, so that part goes out alone; a later part
  with another size, or with an invalid one, joins its group, which keeps its size: each with one warning per
  event and attribute. An invalid min counts as 1, a max below min, read from the case, counts as min, as for
  `collect`, and a later part with another min joins its group, which keeps its min: each with one warning per
  event and attribute.
- A part handed in after its group was sent opens a new group, with its own deadline.
- A function leaves out a value that isn't a number (`count` counts the values there are), with one warning
  per event and attribute; a `min` or `max` over no numbers has no value.
- A case ended by a terminate end event before it reaches the event hands in no part.
- At the end of the run, each group still short of its size, or past its deadline and short of its min, is
  one warning, e.g. `fan-in OrderPicked for order_id order-7: 2 of 3 parts, never sent`, or
  `fan-in Loaded for route r1: 1 of 3 parts (min 2), never sent`.

### Objects in messages

A message has, next to its flat `attributes`, an objects part: object id -> {attribute: value}. A publish entry's
`object_attributes` fills it with the values of the objects the message is about, so two objects may send attributes
with the same name:

```
warehouse.json:  "publish": [{"event_id": "End_Picked", "type": "ItemPicked", "attributes": ["item", "order"],
                              "object_attributes": {"item": ["weight"], "order": ["weight"]}}]

ItemPicked {item: "item-7", order: "order-3"}
  objects: item-7 -> {weight: 0.483}, order-3 -> {weight: 12.0}
```

- A message is about a single type's one object, and with `fan_out` over a type's list, about its own entry of
  that list: each message carries only its own object's values.
- The values are the current ones the object has in the engine's objects table when the case passes the event. A
  value the object doesn't have is left out, without a warning, and an object with none of the values named isn't
  in the part. A received object has the values its messages brought, so it can be sent on with them.
- A fan-in message's objects part is the union of its members' parts, each taken when its member handed in its
  part. A member's part is about the objects of the types named in `same` and of those whose ids the message
  gathers, its own: a shipment of three items with `"attributes": ["order", {"item_ids": "item"}]` and
  `"object_attributes": {"item": ["weight"]}` carries three items, each with its own weight.
- `copy`, `append`, `aggregate`, and conditions read only the flat attributes. The orchestrator stamps and routes
  the message as any other, without reading or changing its objects part.
- The run report writes the objects part of a published message only when it isn't empty.

On the receiving side, a consume entry's `object_attributes` names the values each received object keeps. When the
entry takes a message, each object of the types it names takes those values from its own group in the objects part
and keeps them, not in the case's attributes but in the engine's objects table, where every object the engine knows
has its row. Each value is kept with the time of the claim. A value its group doesn't have is left out, without a
warning. A value a later message brings is added with its own time, next to the earlier one, and becomes the current
value; the others stay current. A value equal to the current one adds nothing. Received objects without values are
known by their ids alone. Their current values are read like a created object's: by a later publish entry's
`object_attributes`, and by a computed attribute's `of`.

Publishing doesn't change the simulation itself: the log is the same with or without the `publish`
entries.

## Waiting

A case reaching a catch event listed under `consume` waits there until a matching message is
delivered, instead of getting a delay. It needs no `event_distribution` entry; one given anyway is
ignored, with a warning when the model is loaded (`duration of Catch_Shipment is ignored: it waits
for a message`). Catch events not listed under `consume` keep their delay drawn from
`event_distribution`. While a case waits, the process's other cases carry on.

Each message delivered to the process gets one of three answers:

- **`CLAIMED`**: it matches a waiting case's condition. That case continues from the catch event at
  the message's time. If several waiting cases match, the one waiting longest takes it; ties go to
  the lower case id. With a `capacity` max above 1, the message then also resumes the next matching
  cases waiting at the same entry, longest-waiting first, up to max, all at the message's time, and
  `copy` is applied to each. It doesn't wait to fill up: with a min of 1 (`"capacity": 2`), a truck
  that finds one order takes one, and a truck that finds none stays `PENDING` and takes the first
  order that starts waiting. With a min of 2, a truck that finds one order stays `PENDING`; the
  orchestrator offers it again at the process's next step, e.g. when another order starts waiting, and
  it takes both then. A truck still waiting when the run ends is reported unclaimed. A min read from the
  message that is missing or not a whole number of at least 1 counts as 1; a max (fixed, or read from the
  message) that isn't a whole number of at least min counts as min. Each comes with one warning per event
  and attribute. Only if no waiting case takes it, a matching start event does: it starts a new case (see
  "Processes started by messages").
- **`DISCARDED`**: no case can ever accept it: it fails every condition on the message alone (fixed
  values, `source`), or the case it names through `object_id` doesn't exist in this process or has
  already finished. A case that just hasn't started yet still counts, and so, in a process started
  by messages, does a case number beyond the cases created so far (e.g. `Warehouse-5` when there are
  5): a start message may still create it. A start event whose condition fails never accepts it
  either.
- **`PENDING`**: otherwise, e.g. its case hasn't reached the catch event yet, fewer cases than its
  `capacity` min are waiting, or its case doesn't exist yet in a process started by messages (if it never
  appears, the message ends the run unclaimed). The orchestrator offers it again later. A condition on a
  case attribute other than `object_id` never causes a discard, because the attribute can still change.

A case reaches a catch event, and can claim a message, only at the time it really gets there, not
while the task before it is still running. If its message was already waiting in the orchestrator's
pool, it is claimed at once and the wait lasts zero time.

When intermediate events are logged, a catch event a case waited at appears as lasting from the
case's arrival at the event until the message.

**Collecting.** With `collect`, min and max are read when the case reaches the catch event. Each matching
message is CLAIMED and bound to the case, and `copy`, `append` and `aggregate` are applied at every claim (a
later message overwrites an earlier copied value); the case stays parked until it has its min, then
continues at the time of the message that completed it. Messages that came earlier wait in the
orchestrator's pool and are claimed as soon as the case parks, oldest first, possibly several in one step.
When several waiting cases match, the one waiting longest gets it. With `same`, a message whose values
differ from the first one's doesn't match the case, so it goes to the next waiting case it matches, or waits.

The case takes the messages above min at the same instant: after the step whose offers gave it its min,
the orchestrator may still offer other messages of that step (several published at once, e.g. with
`fan_out`, or waiting in the pool), and the case takes them up to max. Its collection closes once the
orchestrator's offers for that step are done: a message published at the same time but in a later step
(e.g. by another process) is no longer taken. With a min of 0 and a max above 0, the case takes up to max of
the messages waiting when it arrives and goes on at once; with (0, 0) it passes straight on.

A min from a case attribute that isn't a whole number of at least 0 counts as 1; a max (fixed, or from a
case attribute) that isn't a whole number of at least min counts as min. Each comes with one warning per
event and attribute.

Cases still waiting when the run ends are reported as stalled cases ([orchestrator.md](orchestrator.md)),
with how many messages they had collected, e.g. `collected 2 of 3`.

## Many messages for many cases

`capacity` lets one message complete several cases (one → many), and `collect` lets several
messages complete one case (many → one). Both on one entry would mean several messages jointly
completing several cases in a single step. That is a design choice, not a missing feature: a model
expresses it as **two simple steps through an intermediate case**. The intermediate case collects the
messages (many → one), then publishes one message per target (one → many). For example, a truck
collects packages, then sends one Shipment per package.

The intermediate case is usually a real object (a truck, a package, a pallet). Making it explicit
puts it in the log with its own links, and keeps each step readable and discoverable.

## Races at event-based gateways

An event-based gateway whose branches include a catch event listed under `consume` is a race, e.g.
"the shipment or a 6-hour deadline, whichever comes first":

```
                 +--> (catch Shipment) --> Close order --+
Order placed --> <event-based gateway>                    <XOR> --> end
                 +--> (timer 6 h)      --> Cancel order --+
```

A race needs no new keys: the message branch is listed under `consume` like any catch event, and the timer
gets its delay from `event_distribution` (model: `testing_scripts/assets/messaging/sales_with_deadline`):

```json
"messages": {
  "consume": [
    {"event_id": "Catch_Shipment", "type": "Shipment",
     "condition": [[{"attribute": "order_id", "comparison": "=", "case_attribute": "object_id"}]]}
  ]
},
"event_distribution": [
  {"event_id": "Deadline", "distribution_name": "fix", "distribution_params": [{"value": 21600}]}
]
```

When a case reaches the gateway, every branch is armed at once: each timer is set to fire after its
delay (from `event_distribution`, as for any timer), and the case waits at the message branch as at
any catch event. The first to happen wins and the others are canceled:

- **The message comes first:** the case continues on the message branch at the message's time, and
  the timers never fire.
- **A timer fires first:** the case continues on that timer's branch, one microsecond after the
  timer's time, and stops waiting for the message, so a message for it that comes later finds a case
  that is no longer waiting (and is discarded once the case has finished). Only the timer's own log
  row shows its real time; what follows it (e.g. Cancel order) starts one microsecond later.
- **A message at exactly the timer's time** wins, even when it comes from another process that steps
  after this one at that time: that is what the microsecond is for (see
  [engine-internals.md](engine-internals.md)).

The other branches' tokens are removed, so the case continues on one branch only.

A race can have several message branches, with or without timers, e.g. "the quote is accepted or
rejected":

```
                 +--> (catch QuoteAccepted) --> Confirm order --+
Send quote --> <event-based gateway>                              <XOR> --> end
                 +--> (catch QuoteRejected) --> Archive quote --+
```

- **The first claim wins**, and the case stops waiting at the other branches, so a later message for
  them finds a case that is no longer waiting (and is discarded once the case has finished).
- **Two messages for different branches at the same instant:** whichever the orchestrator offers
  first wins; with the same seed, that order is always the same.
- **One message matching two branches** (the same type, with overlapping conditions, e.g. `Approval`
  with `decision = yes` on one branch and no condition on the other): the branch whose `consume` entry
  comes first in the JSON takes it, with one warning per gateway the first time it happens.

`capacity` and `collect` work on a race's message branches as on any catch event:

- **Capacity:** a truck that picks up several waiting orders wins the race of each one it takes (their
  timers never fire); orders that didn't fit keep waiting in their own races. A truck waiting for its min
  takes no order yet, so each order's timer can still win its race.
- **Collect: the complete set decides.** The race stays open until the case has claimed its min; only
  then does the message branch win (and takes the messages above min offered at that instant, up to
  max). If a timer fires first (e.g. after 1 of 3 items), the timer wins.
- A branch with a min of 0 has nothing to wait for, so it wins its race immediately when the case
  reaches the gateway. A fixed min of 0 on a race branch is therefore rejected at load ("a race
  branch with a fixed collect of 0 always wins its race; remove the race or the branch"); a `collect`
  read from a case attribute can still be 0 for some cases. If several branches have nothing to
  collect, the one whose `consume` entry comes first in the JSON wins, with one warning per gateway
  the first time it happens.

A case still waiting when the run ends is reported once, as stalled at the gateway, with the message
types of all its branches. An event-based gateway without a branch waiting for a message works as
before: it is decided as soon as a case reaches it, by drawing a duration for each branch and taking
the shortest.

## Processes started by messages

A `consume` entry on the model's start event (a message start event) makes messages start the
process's cases, instead of an arrival schedule. The Tartu warehouse, for example, starts a case for
every order from Tartu or Tapa and keeps the order's id (model: `testing_scripts/assets/messaging/tartu_warehouse.*`):

```json
"consume": [
  {"event_id": "Start_Order", "type": "OrderPlaced",
   "condition": [[{"attribute": "city", "comparison": "=", "value": "Tartu"}],
                 [{"attribute": "city", "comparison": "=", "value": "Tapa"}]],
   "copy": {"order_id": "object_id"}}
]
```

A process may have several message start events, each with its own `consume` entry (type,
condition, copy); a message starts its case at the start event whose entry accepts it. When several
start events accept the same message, the one whose entry comes first in the JSON starts the case, as
in races. A repair, for example, can be started by a `CustomerComplaint` at one start event, which
leads to Handle complaint, or by a `WarrantyClaim` at another, which leads to Check warranty, both
then going on to Repair.

A start event without a `consume` entry is the scheduled start: the arrival schedule starts its cases
there, wherever it is in the file. A process has at most one, next to any number of message start
events; a kitchen, for example, is opened every morning by its schedule and by each order. `arrivals`,
in the simulation configuration, and the `arrival_time_distribution` and `arrival_time_calendar` of the
JSON settings are for the scheduled start only:

| Start events                   | `arrivals` and the arrival settings                                                                     |
|--------------------------------|---------------------------------------------------------------------------------------------------------|
| one, scheduled                 | required                                                                                                |
| message starts only            | `arrivals` not allowed (an error, so nobody thinks it limits anything); the arrival settings not needed |
| one scheduled + message starts | required, for the scheduled start only                                                                  |
| two or more scheduled          | a load error: model each schedule as its own process                                                    |

Each message a start event accepts starts exactly one new case, at the time the message is
claimed, with its case attributes drawn as usual. A message that a waiting case also accepts goes to
the waiting case, not to the start event. A message the start condition rejects is discarded. A
process with message starts only has nothing to do until its first message, so the orchestrator never
steps it, but it is still offered every message it subscribes to.

## One verdict per item

An order can decide the fate of its items, e.g. ship them all or send them back, without remembering
them: each item is its own case, waiting for its order's verdict on it, and the order sends one
verdict per item with `fan_out`. Each verdict is addressed to exactly one item, so none is shared or
used up by another item. Only the features above are needed (models:
`testing_scripts/assets/messaging/orders_with_verdicts` and `items_awaiting_verdict`):

```
Order (Sales):   Place order -> (throw ItemOrdered x items, index)
                 -> race: (collect ItemReady, items) -> (throw Shipped x items, index)
                        | (timer 2 days)           -> (throw Cancelled x items, index)
Item (Picking):  start ItemOrdered (copy order_id, index) -> Pick -> (throw ItemReady{order_id})
                 -> race: (catch Shipped,   object_id = order_id and index = index) -> done
                        | (catch Cancelled, object_id = order_id and index = index) -> Return to stock
```

- **The order** publishes `ItemOrdered` with `"fan_out": {"case_attribute": "items"}` and attributes
  `object_id` and `index`; after its race, `Shipped` or `Cancelled` the same way, so verdict *i* carries
  the same `object_id` and `index` as item *i*'s `ItemOrdered`.
- **The item** starts on `ItemOrdered` and copies both into the case
  (`"copy": {"order_id": "object_id", "index": "index"}`). Its two catch events accept only the verdict for
  this order and this item:

  ```json
  "condition": [[{"attribute": "object_id", "comparison": "=", "case_attribute": "order_id"},
                 {"attribute": "index", "comparison": "=", "case_attribute": "index"}]]
  ```

- **Late items:** an item still being picked when its order is canceled isn't waiting yet, so its
  `Cancelled` is pending: it stays in the pool and is claimed as soon as the item reaches its race. The
  items already waiting are released at once.
- An `ItemReady` sent after the order was canceled finds no waiting order and is discarded once the
  order has finished, with the usual "discarded by every recipient" warning; that is expected.

## Quotes

A publish entry with a `quote` asks the members of one group whether they could deliver a list of items in time,
instead of publishing a message for someone to claim. The orchestrator asks them, books the items, and replies
([orchestrator.md](orchestrator.md), "Quotes"); this section is about the models: the requester that asks, and the
members that answer and hold the items. The [Stock Reservation example](stock-reservation.md) uses all of it.

**The requester.** In the Stock Reservation example, Sales quotes the products of each order, within the
order's own patience, and may later change or cancel the quote:

```json
"publish": [
  {"event_id": "Throw_Quote", "type": "ItemQuote", "attributes": ["object_id"],
   "qualifier": "requests", "o2o": "contains",
   "quote": {"quantity": {"list": "products", "as": "product"},
             "within": {"days": {"case_attribute": "patience"}},
             "accepted": "QuoteAccepted", "declined": "QuoteDeclined",
             "cancel": "QuoteCanceled", "modify": "QuoteModified"}},
  {"event_id": "Throw_Modify", "type": "QuoteModified", "attributes": ["object_id"],
   "qualifier": "requests", "o2o": "contains"},
  {"event_id": "Throw_Cancel", "type": "QuoteCanceled", "attributes": ["object_id"]}
],
"consume": [
  {"event_id": "Catch_Accepted", "type": "QuoteAccepted",
   "condition": [[{"attribute": "request", "comparison": "=", "case_attribute": "object_id"}]],
   "copy": {"portions": "portions"}},
  {"event_id": "Catch_Declined", "type": "QuoteDeclined",
   "condition": [[{"attribute": "request", "comparison": "=", "case_attribute": "object_id"}]]}
]
```

| Key        | Required | Meaning                                                                                                                                                                                                                                     |
|------------|----------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `request`  | no       | the single object type whose ID identifies the quote. Defaults to the case's `object_id`                                                                                                                                                    |
| `quantity` | yes      | the lines, read from the case when it passes the event, as for `fan_out`: a whole number of at least 1 of identical lines, `{"case_attribute": ...}`, or `{"list": ..., "as": ...}`, one line per entry of the list, carrying it under `as` |
| `within`   | no       | the limit: `{"weeks" \| "days" \| "hours": n}`, or the unit with a case attribute for n, `{"days": {"case_attribute": "patience"}}`; without it, there is no limit (a backorder)                                                            |
| `accepted` | yes      | the type of the reply when the quote is accepted                                                                                                                                                                                            |
| `declined` | yes      | the type of the reply when it is declined                                                                                                                                                                                                   |
| `cancel`   | yes      | the type of the message that cancels it                                                                                                                                                                                                     |
| `modify`   | no       | the type of the message that changes its list                                                                                                                                                                                               |

- With `"request": "order"`, the case must hold its single `order` when it asks the quote. Replies, modifications,
  cancellations, and supplier portions use that order's ID. To catch the reply, compare its `request` with the
  case's `order` using `{"attribute": "request", "comparison": "=", "case_attribute": "order"}`.
- **Lines.** A quote is a shopping list: each line carries the entry's `attributes`, read when the case passes the
  event, and over a list its entry under `as`; with Sales's products `["iPhone", "iPad", "iPad"]`, three lines
  `{object_id: order-7, product: iPhone}`, `{..., product: iPad}` twice. All or nothing over the lines: the quote
  is ready when its slowest line is. A missing list gives the quote no lines, and a count that isn't a whole number
  of at least 0 gives it one line, each with one warning per event and attribute.
- **The limit** is fixed once, when the quote is made: its time plus `within`. A `within` attribute that isn't a
  number above 0 gives the quote no limit, with one warning per event and attribute.
- **Modify and cancel** each have a publish entry of their own, at their own throw events, without a `quote`: a
  case passing one publishes a message of that type, which the orchestrator handles for the case's quote. A modify
  carries the lines read again from the quote entry's `quantity` now, e.g. after a task added an item to
  `products`.
- **The replies** are messages from the orchestrator: the accepted type with `request` (the requesting object's
  ID), `ready_by`, and `portions`, how many members hold lines; the declined type with `request` and
  `earliest` (`None` when some line can't be served at all). A modify gets the same replies. The requester catches
  them like any message, usually in a race, with a condition on `request`; `copy` can keep `portions`, e.g. to
  collect that many shipments.
- **The automatic cancel.** A case that ends with an open quote, at an end event or by a terminate end event,
  publishes the quote's cancel in that same step, as if the model had thrown it; after delivery, it changes
  nothing. Its record names the element where the case ended
  ([orchestrator.md](orchestrator.md), "Message records").

**The members.** A member answers a quote type at the catch event that has a `consume` entry for it: the shelf,
where its items wait. The Stock Reservation warehouses make items on a schedule, and an item waits on the shelf
until a line takes it:

```json
"consume": [
  {"event_id": "Shelf", "type": "ItemQuote",
   "condition": [[{"attribute": "product", "comparison": "=", "case_attribute": "product"}]],
   "copy": {"order_id": "object_id", "portion_size": "portion_size"},
   "qualifier": "reserved for"}
]
```

- **Matching.** A line is matched by the member's own condition for the quote type, like a message of that
  type: the line's attributes, and `source`, the requester.
- **First come, first served.** The lines booked at a member open in a queue, in the order they were booked. An
  item already waiting at the catch event takes a line at once; an item that arrives takes the oldest open line
  its entry accepts, before any ordinary message. A taken line is set aside on its item, which stays on the shelf
  and is never offered to an ordinary message.
- **One portion per member.** A member's lines of one quote are its portion. Its items wait until the last line of
  the portion is taken; then each claims its line at that moment, like a message of the quote type with the
  line's values, so `copy` applies, and they move on together. From then on the quote is locked
  ([orchestrator.md](orchestrator.md), "Quotes"). The lines a modify adds at the member join the same portion.
- **`portion_size`.** An item claims its line with one more value, `portion_size`, the number of items in its
  portion, which `copy` can keep, so that a `fan_in` sends one message per portion:

  ```
  warehouse.json:  "consume": [{"event_id": "Shelf", ..., "copy": {"order_id": "object_id", "portion_size": "portion_size"}}]
                   "publish": [{"event_id": "Throw_Shipment", "type": "Shipment",
                                "fan_in": {"case_attribute": "portion_size"}, "same": ["order_id"], ...}]
  sales.json:      "consume": [{"event_id": "Catch_Shipments", "type": "Shipment", ...,
                                "collect": {"case_attribute": "portions"}}]
  ```

  With an order's iPhone and one iPad held by Tartu and the other iPad by Tallinn, Sales gets `portions` 2;
  Tartu's two items claim with `portion_size` 2 and send one Shipment, Tallinn's item with 1; Sales collects 2.
- **Releasing** a line closes it; an item holding one goes back on the shelf as ordinary stock, and takes the next
  open line it matches, or an ordinary message waiting.
- Only a catch event answers: a `consume` entry for the quote type on a start event doesn't.

**The estimate.** A member answers `estimate()` per line: when each of its matching items not promised yet would
reach the catch event, earliest first. Each open line takes the earliest of the items expected, which are then
promised and skipped. Prosimos plans every case's arrival, and draws its attributes, when the run starts, so the
member knows the items it will make and what they are.

- **Exact** where Prosimos already knows the time: an item waiting at the catch event, one whose running task
  ends there, and one whose planned start goes straight there.
- **Tasks ahead:** each in turn takes the average wait for staff so far in the run, from ready to started, in
  working time, then its average duration, both counted in working time on the earliest calendar among the staff
  who may do it, skipping nights and weekends. With a wait of 20 minutes and a 1-hour Polish on Monday to Friday,
  9:00 to 17:00, an item ready on Tuesday at 14:00 is done at 15:20, and one ready on Friday at 16:50 on Monday at
  10:10. A wait is 0 until one is measured. A batched task's measured wait includes its wait for the batch.
- **Exclusive splits:** each item gets its chance to reach the catch event and its average time there, branches
  weighted by their probabilities, and slot k is when the expected count there reaches k: with 20% scrap, five
  items count 0.8 each. A split the item's data decides is exact; if the data isn't known yet (e.g. a score a task
  ahead sets), the branch's share of the cases that took it so far in the run, and with no history yet the way to
  the catch event passes.
- **Choices decided ahead of the clock.** Prosimos picks a split's branch by its probabilities when the task
  before it starts; a split the item reaches after now, at the end of a task still running, still counts by its
  chances. A choice by data stays as above.
- **Inclusive splits:** each branch with its own chance, the combinations weighted, each taking its longest
  branch; if no branch is taken, Prosimos takes one drawn by the chances. With 70% and 30%: the first only 63.7%,
  the second only 15.3%, both 21%. Chances that don't add up to 1 give no slot.
- **Parallel splits:** the item reaches the join when its longest branch would, and goes on from there; an item
  already inside the split takes its latest branch.
- **Timers** add their delay, and events with a drawn duration their average, in clock time: 2 hours at night is
  still 2 hours.
- **Message catch events** on the way add the average time items waited there so far in the run, in clock time;
  0 until measured. The other process is a black box, so history is all there is.
- **Races:** the chance of the branch toward the catch event is its share of the wins so far, and its time the
  winners' average wait; with no history yet, it wins at once.
- **Loops:** a loop back with chance q repeats its elements 1 / (1 - q) times on average, within the model's
  loop limit.
- **History** counts what has happened by now: a wait when it ends, a split's pass when the case gets there, not
  when Prosimos works it out ahead of the clock.

A way the estimate can't follow, e.g. a loop back that isn't a plain way back from an exclusive split, gives the
item no slot.

## Limitations

- **Races:**
  - the branches after the gateway can only be message catch events and timers (no signal,
    conditional or other catch events, and no receive tasks);
  - with `collect`, the messages a case claimed before a timer won stay bound to it: they count as
    claims and aren't offered to anyone else (to send items back, see "One verdict per item"), and
    later ones for it are discarded;
  - a message for a branch the case no longer waits at is pending, not discarded, while the case is
    still running and the condition is on `object_id`, since the case can still change; it is discarded
    only when offered after the case has finished;
  - a message matching several branches of one race goes to one of them, the one listed first, not to
    all.
- **`index` is reserved for `fan_out`.** A publish entry can list `index` only with `fan_out`, where it is the
  message's number, so a case can't pass on a number it was given under that name (e.g. an item publishing
  the `index` it copied from `ItemOrdered`). Copy it into a case attribute with another name, e.g.
  `"copy": {"item_index": "index"}`, and publish that.
- **`case_attribute` names** in conditions aren't checked against the declared attributes; a term
  naming an attribute the case doesn't have is simply false.
- **Quotes:**
  - lines that overlap, e.g. an iPad and an iPad in silver at one member, may count one item for both, so a quote
    can be accepted that only one of them can get;
  - the waits for staff and the chances learned from history are averages over the run so far, so a promise can
    be broken; the report says how often ([orchestrator.md](orchestrator.md), "Run report");
  - items that a message would start later, e.g. after a supplier's delivery, aren't counted: only planned cases
    and cases already running are.
- **Capacity is per `consume` entry.** One message resumes extra cases only at the entry that resumed
  the first case, so a truck accepted at two different catch events doesn't load cases from both. To
  let one truck serve several kinds of waiting cases, use one catch event whose condition accepts all
  of them.
