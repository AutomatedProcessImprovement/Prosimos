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

| BPMN element | Meaning |
|---|---|
| intermediate message throw event, message end event | the case publishes a message here |
| intermediate message catch event | the case waits here for a message |
| message start event | a message starts a new case |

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

From `testing_scripts/assets/order_routing/sales.json`

```json
{
  "messages": {
    "publish": [
      {
        "event_id": "Throw_OrderPlaced",
        "type": "OrderPlaced",
        "attributes": [
          "order",
          "city"
        ]
      }
    ],
    "consume": [
      {
        "event_id": "Catch_Shipment",
        "type": "Shipment",
        "objects": [
          "shipment"
        ],
        "condition": [
          [
            {
              "attribute": "order",
              "comparison": "=",
              "case_attribute": "order"
            }
          ]
        ]
      }
    ]
  }
}
```

**publish**: each entry names a publishing event, the message `type`, and the `attributes` the
message carries (optional, default none). Their values are copied from the case when it passes the
event. In a process with an `objects` section, `attributes` may also name any of its object types, created,
received, or picked, and the message carries the case's value for it: a single type's plain id, else the type's
list (a catalogue type's with its repeats). Sales sends the id of the order it created at Place order, so that the
shipment can name it. See "Objects in messages" for the values of those objects.

**consume**: each entry names a catch event (or the start event, see "Processes started by
messages"), the message `type` it accepts, and an optional `condition`; without one, any message of
that type is accepted. The process subscribes to every type listed under `consume`.

**copy** maps destination case attributes to message fields, including `source`. A message start sets
values after the case draws its attributes. A catch updates the waiting case on each claim. Missing fields
leave the value unchanged, with one warning per event and attribute. Copy targets are available to gateways,
conditions, later messages and the CSV log. A column stays blank until its attribute has a value.

For example, Warehouse copies the customer value but receives the product and order as objects.

From `testing_scripts/assets/order_management/warehouse.json`

```json
{
  "event_id": "Start_Item",
  "type": "ProductOrdered",
  "objects": [
    "product",
    "order"
  ],
  "copy": {
    "customer": "customer"
  }
}
```

**append** (optional, on any `consume` entry) keeps every value instead of the last one. With `collect`,
each claim adds a value in claim order. Appending an id alone does not join the object to the case.

- Each message carries one value; the list exists only inside the receiving case.
- The list starts empty when the case is created, and grows by one value per claimed message, at a start
  event (the message that starts the case) and at a catch event alike. A message without the attribute adds
  nothing, with one warning per event and attribute.
- The list is an ordinary case attribute value: messages can publish it, and the log has a column for it,
  holding the list as JSON text (`[]` before the first claim).
- An appended attribute can't also be in the entry's `copy`, in another entry's `copy` (which would
  overwrite the list), or in the process's `case_attributes` (whose value is drawn, not a list that starts
  empty).

**aggregate** (optional, on any `consume` entry) writes a value computed over the messages claimed into
the case. Apply `sum`, `count`, `min`, or `max` to a flat message attribute. To total values attached to
objects, use a computed object attribute as in Order Management's package (see "Objects in messages").

- The value is updated at every claim, so it is right after the last one. Entries aggregating into the same
  case attribute share its values, as with `append`: in a package started by its first item and collecting
  the rest at a catch event, the first item counts too. Each must use the same function.
- A sum or count starts at zero. A minimum or maximum has no value until the first claim.
- An optional numeric `initial` supplies a starting value. A count adds the number of messages to it.
  For a minimum it acts as a ceiling and for a maximum as a floor.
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
- The value is an ordinary case attribute value: messages can publish it, and the log has a column for it.
- An aggregated attribute can't also be in the entry's `copy` or `append`, in another entry's `copy` or
  `append`, or in the process's `case_attributes`.

**Starting fresh on a loop back.** A case that reaches a catch event it already reached before, back through a
loop, starts the `append` lists and `aggregate` values of that event's entries over: `[]`, or the aggregate's
`initial` (0 for a sum or count without one, no value for a min or max), as at the first wait.
Other entries' values and copied attributes stay as they are.

**capacity** (optional, on a catch event's entry) says how many waiting cases one message resumes, as a
min and a max, the mirror of `collect`: while fewer than min cases are waiting, the message waits; with min
waiting, it resumes them and any others waiting, up to max, oldest first. It never waits to fill up to max.
Without `capacity`, a message resumes one case.

A number or a message `attribute` specifies the maximum, with a minimum of one. Use `min` and optional
`max` for explicit bounds. Each can be a number or a message attribute. Omitting `max` removes the limit.

**collect** (optional, on a catch event's entry) says how many matching messages a case claims there
before it continues, as a min and a max: the case waits until it has claimed min messages; at that moment
it also takes every other matching message offered then, up to max, and continues. It never waits to fill
up to max; to wait for more but leave after a while, race the catch event with a timer (see "Races at
event-based gateways"). Without `collect`, one message is enough.

A number or a `case_attribute` specifies an exact count. Zero passes immediately. Explicit `min` and
`max` bounds can each use a number or a case attribute. Omitting `max` removes the limit. The value
`all` takes the next matching message and all other matches offered then.

**same** (optional, with `collect`) lists message attributes that every message a case collects there must
share: the first message it claims (the oldest waiting, or the first to arrive) sets their values, and every
later one must have the same. It works with any min and max. For example, a package taking the oldest
waiting item and then all waiting items of the same customer:

From `testing_scripts/assets/order_management/packaging.json`

```json
{
  "event_id": "Catch_Items",
  "type": "ItemPicked",
  "collect": "all",
  "same": [
    "customer"
  ],
  "copy": {
    "customer": "customer"
  },
  "objects": [
    "item"
  ],
  "object_attributes": {
    "item": [
      "weight"
    ]
  }
}
```

With items i1, i4 and i7 of customer c3 and i2 of customer c8 waiting, in that order, a package takes i1, i4
and i7; i2 stays for the next package. A message without one of the listed attributes doesn't match, with one
warning per event and attribute.

**fan_out** (optional, on a `publish` entry) publishes several messages at once, one per object: a
fixed number such as `3`, or a `case_attribute` to read it from the case when it passes the
event. Without it, the entry publishes one message. `index` is a reserved name for the message's
number, 1..N, and can only be listed on an entry with `fan_out`; together with the order's id it identifies
the item (item 2 of the order). The receiver can copy this number.

For a list, specify `list` and `as`. Each message includes its entry under the `as` name. The list can
come from a copy, an append, a reference, or a type held by the case. Order Management sends one
ProductOrdered per product, including repeated picks.

From `testing_scripts/assets/order_management/sales.json`

```json
{
  "event_id": "Throw_ItemOrdered",
  "type": "ProductOrdered",
  "fan_out": {
    "list": "product",
    "as": "product"
  },
  "attributes": [
    "order",
    "customer"
  ]
}
```

The throw writes one OCEL event. Each message starts a separate Warehouse case. Its start event creates
an item and links it to the received order and product.

- `as` is added to every message; it isn't listed in `attributes`, and can't be `index`.
- `index` is the entry's position, 1..N, as with the other forms; list it in `attributes` to send it.
- A missing or empty list publishes nothing, with one warning per event.

**fan_in** (optional, on a `publish` entry) is the mirror of `fan_out`: the parts of several cases make one
message. Each case that passes the event hands in its part and moves on, and a group's message goes out once
it has `fan_in` parts: a fixed number, or a `case_attribute`, read from the case. With `same`, the
cases with the same values of its attributes form a group, one group per value. Without it, all parts of the
entry form one group at a time. Once sent, the next part opens a new group. In Stock Reservation each
warehouse sends one shipment per portion, grouping by order.

From `testing_scripts/assets/stock_reservation/tartu_warehouse.json`

```json
{
  "event_id": "Throw_Shipment",
  "type": "Shipment",
  "fan_in": {
    "case_attribute": "portion_size"
  },
  "same": [
    "order"
  ],
  "attributes": [
    "order",
    {
      "item": "item"
    }
  ]
}
```

The attributes take the shapes of `copy` and `with` ([catalogue.md](catalogue.md)):

- a plain name, which must be in `same`, is sent once, since every member has the same value; without `same`,
  no attribute is sent by its plain name;
- a mapping from an output name to a case attribute gathers the members' values in arrival order.
  In the example, `item` gathers ids of the object type `item` in that same order. For a single type, each member
  contributes its id if it holds one. For a list type, each member contributes its ids in list order to one flat list.
  An empty list contributes no ids, and repeated ids are kept;
- a mapping to a function computes `sum`, `count`, `min`, or `max` with an optional `initial`, as for `aggregate`.

Each member's throw writes its own event. The combined message has no `index`.

`deadline` (optional, with `fan_in`) sends a group that isn't complete in time with the parts it has:
`{"weeks" | "days" | "hours": n}`, as for catalogue changes ([catalogue.md](catalogue.md)). A group isn't a case,
since its members have moved on, so BPMN has nowhere to draw the timer; the deadline is a setting of the entry.
Its clock starts at the group's first part. With a one-hour deadline, an order whose items are picked
at 10:00, 10:40 and 11:20 sends `OrderPicked` with the first two at 11:00; the third opens a new group, which
is sent at 12:20 with that one item. A part handed in exactly at the deadline is in that message: the deadline
is inclusive, as a catalogue change is valid from its moment on, inclusive. Like a race timer, a deadline is due
one microsecond late, so its message goes out 1 µs after the deadline, after every part of that instant.

With a deadline, `fan_in` can also be `{"min": a, "max": b}`, each a whole number or `{"case_attribute": ...}`,
as for `collect`.
"Wait until 3 parcels are gathered, or leave with what you have after 2 days, but with at least 2":

1. a group with max parts is sent at once;
2. when the deadline passes with at least min parts, it is sent at the deadline;
3. when the deadline passes with fewer, it stays open and is sent the moment its min-th part comes in:

```
Mon 10:00  First parcel opens the group. The deadline is Wednesday at 10:00.
Wed 10:00  Only one parcel has arrived. The group stays open.
Wed 16:00  The second parcel reaches the minimum. The group sends both parcels.
```

A plain number or `case_attribute` means min = max, except that with a deadline min is 1 (any group is sent at
its deadline). The receiver can tell a short group from a full one by counting its parts, e.g.
the `count` function in the attributes.

Every message end writes its own OCEL event, linking the objects its case holds ([orchestrator.md](orchestrator.md),
"Message events"); the objects' links to each other come from the `objects` section's `o2o`.

One event may appear in several entries: under `publish`, passing it publishes one message per
entry (or `fan_out` messages); under `consume`, a case waiting there accepts any of the entries' types. To wait
for all of them, use one catch event per message.

### Conditions

A condition uses the same format as Prosimos's branch rules: a list of alternatives, each a list of
terms. A message is accepted when all the terms of at least one alternative hold. Each term reads
"the message's `attribute` `comparison` X", where X is either a fixed `value` or an attribute of the
waiting case.

For example, compare `source` to a process name, check a weight against an inclusive range, or compare
the order id in the message to the order the case holds.

`attribute` is a message attribute, or `source` for the process that published the message.
Comparisons are those of branch rules: `=`, `!=`, `<`, `<=`, `>`, `>=` and `in` (with a fixed
`[low, high]`).

When `case_attribute` names a type in the process's `objects` section, `=` compares object ids.
For a single type, the message value must equal the id the case holds. For a list type, the message
may contain one id or a list of ids. It matches if the case holds at least one of them.

For example, the Tartu warehouse accepts either Tartu or Tapa in the city field. See its start event below.

## Validation

The section is checked when the model is loaded. An invalid section stops loading with an
`InvalidSimScenarioException` that names the entry, e.g.
For example, the loader rejects a timer used as a message catch event.

- The section holds only `publish` and `consume`, each a list.
- No key is unknown: in the section, its entries, their `fan_out`, `fan_in`, `collect` and `capacity`, and
  condition terms. A misspelled key would otherwise be ignored and change the run without any message:
  the loader reports the unknown key and lists the allowed keys.
- Every `event_id` exists in the BPMN model.
- A `publish` event is an intermediate message throw event or a message end event.
- A `consume` event is an intermediate message catch event or a message start event.
- `type` is a non-empty string.
- `attributes` is a list of names, each `index` (only with `fan_out`) or a declared case, global or event
  attribute or an object type. Omit the name supplied by `fan_out` through `as`.
- `fan_out` is either a whole number of at least 0, `{"case_attribute": <declared attribute>}` or
  `{"list": <declared attribute>, "as": <name other than index>}`, and only on a `publish`
  entry: only throw and end events publish, and a start event starts exactly one case per message.
- `fan_in` is a whole number of at least 1 or `{"case_attribute": <declared attribute>}`, only on a
  `publish` entry, and not together with `fan_out`, since one turns several cases into one message and the
  other one case into several messages. Its `same`, if given, is a non-empty list of declared attributes, each
  listed once. Its `attributes` are plain names in `same`, `{<name>: <attribute>}` lists or `{<name>: {<function>:
  <attribute>}}` functions, each name sent once and each attribute declared; not `index`. A plain name not in
  `same` (any plain name, without `same`) is rejected, since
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
- A consume entry lists received types in `objects`. Each corresponding message field contains one id
  or a list of ids. Names must be distinct nonempty strings. On claim the objects join the case.
- On a publish entry, `object_attributes` declares the message values belonging to an
  object of each named type. Include a single type's id in `attributes`. For a list type, use `fan_out` over
  that type's list. A fan-in entry may instead gather a type's ids from its members in
  `attributes`. The process must know each value from creating the object (including its list-entry attribute)
  or from a consume entry for that type. Different types may both name `weight`. Each type's list must contain
  distinct, non-empty names. The mapping defaults to empty.
  The values travel in the message's objects part (see "Objects in messages").
- On a consume entry, `object_attributes` identifies values to keep for each received object.
  Each type must appear in the same entry's `objects`, and its attribute names must be distinct,
  non-empty strings. The mapping defaults to empty.
  The values come from each received object's group in the message's objects part (see "Objects in messages").
  `copy`, `append`, and `aggregate` read only the flat attributes.
- `copy` maps case attribute names to message attribute names.
- `append` does the same; its attributes are in no entry's `copy` and not in `case_attributes`.
- `aggregate` maps case attribute names to one function (`sum`, `count`, `min` or `max`) and a message
  attribute, with `initial`, if given, a number; its attributes are in no entry's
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
- A start event's condition (a `consume` entry on a start event) uses only fixed values and `source`,
  not `case_attribute`: there is no case yet to compare with.
- `quote` (see "Quotes") has no unknown key, in itself or its `within`; it needs `quantity`, `accepted`,
  `declined`, `cancel`, and `request`, each type a non-empty string, and the entry's own type and the quote's four
  types are all different. Its cancel and modify types each have a publish entry of their own in the process.
- `quantity` takes the forms of `fan_out`, a fixed number of at least 1 (a quote of zero lines makes no sense),
  and its `as` isn't `index`; `within` is a period as for a `deadline`, or one unit, weeks, days, or
  hours, with a `case_attribute` that is a declared case, global, or event attribute.
- A `quote` isn't on an entry with `fan_out` or `fan_in`, and its lines include neither `index` (a modify matches
  lines by their attributes) nor `portion_size`, which is reserved for the item's claim, in `attributes` or as
  `as`.
- A `consume` entry for a quote's accepted or declined type, in the requesting process, has a condition on
  `request` in every alternative to avoid taking replies to other objects' quotes.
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
message at its own time. For a portion of three items, the third part triggers one Shipment with all three ids.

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
  reported in a warning with the group and the number of parts received.

### Objects in messages

Each process defines objects and links in its settings JSON under `objects`. An object joins a case by
creation (`created_by` with optional `quantity` and `attributes`), receipt, or catalogue pick. A `single`
type holds at most one id. Use `link_events` and `qualifier` for event links and `o2o` for object links.

Identify a case by `process` and `case_id`, as in the CSV log. Every engine must give each object it creates
an id that starts with the creator's process name and is unique within that engine. Prosimos uses
`<process>-<type>-<8 hex>`, for example `TartuWarehouse-shipment-4f5d0ddc`. A received or picked object keeps
its original id.

The message's flat `attributes` identify objects. Its separate `objects` part maps each id to its values.
In Order Management, Warehouse sends an item id and customer in the flat attributes. The publish entry's
`object_attributes` sends the weight under that item's id.

From `testing_scripts/assets/order_management/warehouse.json`

```json
{
  "event_id": "End_Picked",
  "type": "ItemPicked",
  "attributes": [
    "item",
    "customer"
  ],
  "object_attributes": {
    "item": [
      "weight"
    ]
  }
}
```

Packaging's consume entry above lists `item` in `objects` and requests its weight in `object_attributes`.
The package computes its weight from those items and links to them when it is created.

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

- A message is about a single type's one object, and with `fan_out` over a type's list, about its own entry of
  that list: each message carries only its own object's values.
- The values are the current ones the object has in the engine's objects table when the case passes the event. A
  value the object doesn't have is left out, without a warning, and an object with none of the values named isn't
  in the part. A received object has the values its messages brought, so it can be sent on with them.
- A fan-in message's objects part is the union of its members' parts, each taken when its member handed in its
  part. A member's part is about the objects of the types named in `same` and of those whose ids the message
  gathers. If several items have weights, each weight stays with its own item id.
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

## Waiting

A case reaching a catch event listed under `consume` waits there until a matching message is
delivered, instead of getting a delay. It needs no `event_distribution` entry; one given anyway is
ignored, with a warning when the model is loaded (`duration of Catch_Shipment is ignored: it waits
for a message`). Catch events not listed under `consume` keep their delay drawn from
`event_distribution`. While a case waits, the process's other cases continue.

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
  values, `source`), or its condition compares with `=` an object type that stays with the case that created
  it (no `consume` entry receives that type and no reference picks it), the message names ids this process
  created, and no unfinished case holds them. A start event whose condition fails never accepts it either.
- **`PENDING`**: otherwise, e.g. its case hasn't reached the catch event yet, fewer cases than its
  `capacity` min are waiting, or its case doesn't exist yet in a process started by messages (if it never
  appears, the message ends the run unclaimed). The orchestrator offers it again later. A condition on any
  other case attribute never causes a discard, because the attribute can still change.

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

The intermediate process can create an object, such as a truck, and link it to the collected packages
through its `objects` section.

## Races at event-based gateways

An event-based gateway whose branches include a catch event listed under `consume` is a race, e.g.
"the shipment or a 6-hour deadline, whichever comes first":

```
                 +--> (catch Shipment) --> Close order --+
Order placed --> <event-based gateway>                    <XOR> --> end
                 +--> (timer 6 h)      --> Cancel order --+
```

List the message branch under `consume` and set the timer delay in `event_distribution`. In
`testing_scripts/assets/messaging/sales_with_deadline.json`, the Deadline timer has a fixed delay of
21,600 seconds.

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
every order from Tartu or Tapa. The order joins the new case at its start.

From `testing_scripts/assets/order_routing/tartu_warehouse.json`

```json
{
  "event_id": "Start_Order",
  "type": "OrderPlaced",
  "objects": [
    "order"
  ],
  "condition": [
    [
      {
        "attribute": "city",
        "comparison": "=",
        "value": "Tartu"
      }
    ],
    [
      {
        "attribute": "city",
        "comparison": "=",
        "value": "Tapa"
      }
    ]
  ]
}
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

| Start events | `arrivals` and the arrival settings |
|---|---|
| one, scheduled | required |
| message starts only | Omit `arrivals`. Arrival settings are unnecessary. |
| one scheduled + message starts | required, for the scheduled start only |
| two or more scheduled | a load error: model each schedule as its own process |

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
Item (Picking):  start ItemOrdered (receive order, copy index) -> Pick -> (throw ItemReady{order})
                 -> race: (catch Shipped,   order = order and index = index) -> done
                        | (catch Cancelled, order = order and index = index) -> Return to stock
```

- **The order** publishes `ItemOrdered` with `fan_out` based on `items` and attributes
  `order` (the id of the order it created) and `index`; after its race, `Shipped` or `Cancelled` the same way,
  so verdict *i* carries the same `order` and `index` as item *i*'s `ItemOrdered`.
- **The item** starts on `ItemOrdered`, receives the order (`"objects": ["order"]`), and copies the index
  into an attribute of the same name. Both catch events check the order and index, as shown in
  `testing_scripts/assets/messaging/items_awaiting_verdict.json`.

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

From `testing_scripts/assets/stock_reservation/sales.json`

```json
{
  "event_id": "Throw_Quote",
  "type": "ItemQuote",
  "attributes": [
    "order"
  ],
  "quote": {
    "request": "order",
    "quantity": {
      "list": "products",
      "as": "product"
    },
    "within": {
      "days": {
        "case_attribute": "patience"
      }
    },
    "accepted": "QuoteAccepted",
    "declined": "QuoteDeclined",
    "cancel": "QuoteCanceled",
    "modify": "QuoteModified"
  }
}
```

| Key | Required | Meaning |
|---|---|---|
| `request` | yes | the single object type whose id identifies the quote |
| `quantity` | yes | A fixed count, a case attribute, or one line per list entry under `as` |
| `within` | no | Weeks, days or hours as a number or case attribute. Omit for a backorder. |
| `accepted` | yes | the type of the reply when the quote is accepted |
| `declined` | yes | the type of the reply when it is declined |
| `cancel` | yes | the type of the message that cancels it |
| `modify` | no | the type of the message that changes its list |

- With `"request": "order"`, the case must hold its single `order` when it asks the quote. Replies, modifications,
  cancellations, and supplier portions use that order's id. To catch the reply, compare its `request` with the
  case's `order` as in the consume entries of `testing_scripts/assets/stock_reservation/sales.json`.
- **Lines.** A quote is a shopping list: each line carries the entry's `attributes`, read when the case passes the
  event, and over a list its entry under `as`; with Sales's products `["iPhone", "iPad", "iPad"]`, three lines
  share the same order id. One requests an iPhone and two request an iPad. The quote
  is ready when its slowest line is. A missing list gives the quote no lines, and a count that isn't a whole number
  of at least 0 gives it one line, each with one warning per event and attribute.
- **The limit** is fixed once, when the quote is made: its time plus `within`. A `within` attribute that isn't a
  number above 0 gives the quote no limit, with one warning per event and attribute.
- **Modify and cancel** each have a publish entry of their own, at their own throw events, without a `quote`: a
  case passing one publishes a message of that type, which the orchestrator handles for the case's quote. A modify
  carries the lines read again from the quote entry's `quantity` now, e.g. after a task added an item to
  `products`.
- **The replies** are messages from the orchestrator: the accepted type with `request` (the requesting object's
  id), `ready_by`, and `portions`, how many members hold lines; the declined type with `request` and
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

From `testing_scripts/assets/stock_reservation/tartu_warehouse.json`

```json
{
  "event_id": "Shelf",
  "type": "ItemQuote",
  "condition": [
    [
      {
        "attribute": "product",
        "comparison": "=",
        "case_attribute": "product"
      }
    ]
  ],
  "copy": {
    "portion_size": "portion_size"
  },
  "objects": [
    "order"
  ]
}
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
  portion. The warehouse copies it to size the shipment group shown under `fan_in`. Sales reads the
  accepted reply's `portions` to decide how many shipments to collect.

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
  0 until measured. Nothing of the other process's inside is visible, so history is all there is.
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
    still running, since the case can still change; with a condition on an object only its creating case
    holds, it is discarded once offered after the case has finished;
  - a message matching several branches of one race goes to one of them, the one listed first, not to
    all.
- **`index` is reserved for `fan_out`.** A publish entry can list `index` only with `fan_out`, where it is the
  message's number, so a case can't pass on a number it was given under that name (e.g. an item publishing
  the `index` it copied from `ItemOrdered`). Copy it into a case attribute with another name, e.g.
  `item_index`, and publish that.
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
