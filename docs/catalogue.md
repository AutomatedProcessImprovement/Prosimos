# Catalogue and references

Some objects never have events of their own: customers, products, suppliers. Events and other objects only
refer to them. In the OCEL output each is an object, with its own attributes, linked to the orders it placed and
to the events that involved it.

An organization owns its catalogues. Its processes share them through the following configuration keys.

- the organization's **catalogues** declare the objects: who exists, and with which attributes;
- a process's **reference** picks objects of one of its organization's catalogues when a case is created, which
  join the case's objects of the type named after the catalogue; the process's `objects` section declares that
  type and how it is linked ([orchestrator.md](orchestrator.md)); with `with`, the case also starts with attributes
  of the objects it picked;
- the organization's **catalogue_changes**, optional, change its catalogues' attributes on the clock, e.g. prices
  that rise every 60 days (see "Changes");
- the organization's **catalogue_access**, optional, says which of its processes may use a catalogue (see
  "Access").

## Catalogue or process?

Use a catalogue for objects known at the start of the run. Use a process to create new objects during the run.
For example, Sales picks an existing customer and creates an order. Its settings define the objects and all
their links in one place.

From `testing_scripts/assets/order_management/sales.json`

```json
{
  "objects": {
    "order": {
      "created_by": "Throw_ItemOrdered",
      "single": true,
      "attributes": {
        "price": {
          "copy": "price"
        }
      },
      "o2o": {
        "customer": {
          "qualifier": "places",
          "reverse": true
        }
      }
    },
    "customer": {
      "single": true,
      "link_events": [
        "Throw_ItemOrdered",
        "Confirm_Order"
      ]
    },
    "product": {
      "link_events": []
    }
  }
}
```

The customer joins the case at its start. At `Throw_ItemOrdered`, `created_by` creates the order. The default
`quantity` is one. The order's `attributes` copy the price from the case. Both types are `single`, so each
holds at most one id per case. The order's `o2o` uses `reverse` to point from customer to order with the
`qualifier` "places". The customer's `link_events` selects two events. The empty list for product excludes
products from all event links in Sales.

Objects can also join by receipt. Warehouse receives product and order ids in each ProductOrdered message.
Selected object values travel in the message's `objects` part, keyed by id. See [messaging.md](messaging.md).

Identify a case by `process` and `case_id`, as in the CSV log. Every engine must give each object it creates
an id that starts with the creator's process name and is unique within that engine. Prosimos uses
`<process>-<type>-<8 hex>`, for example `TartuWarehouse-shipment-4f5d0ddc`. A received or picked object keeps
its original id.

## The two catalogue forms

A list gives explicit ids. A pool numbers its objects from 1: its ids are `"1"`, `"2"`, and on, which outside the
organization read `Shop-customer-1` and on (see "Ids outside the organization"). Both have fixed membership. Ids
must be unique within a catalogue; two catalogues may share one, as two pools do.

The catalogue's name (`customer` above) is the objects' OCEL type.

### List

From `testing_scripts/assets/order_management/shop.json`

```json
{
  "id": "Fire Stick",
  "attributes": {
    "weight": 0.2,
    "price": 39.99
  }
}
```

- `id` (required): a non-empty string, the object's id inside its organization; outside it, the id carries the
  organization and the catalogue (see "Ids outside the organization").
- `attributes` (optional): name → value, any JSON values, written as given.

An object one of the cases held is written, with its attributes timed at the start of the run; one no case held
isn't. An attribute that changes is written again at every change (see "Changes").

### Pool

- `size` (required): a whole number, at least 1.
- `attributes` (optional): in exactly the format of a process's `case_attributes`, discrete or continuous,
  drawn by Prosimos's case attribute code.

The engine draws each object's attributes once at the start from the seed and catalogue name.
Likewise, only pool objects that join a case appear in OCEL, with values timed at the start of the run.

## References

A reference, in a process's `references`, picks objects of one of its organization's catalogues for each case:

Each entry requires `catalogue` and `pick`. Optional keys are `quantity`, `with`, and `as`.

When a case is created, each reference picks, and the picked objects join the case's objects of the type named
after the catalogue, at the case's start event and its arrival time, the time recorded for each of them. The
process's `objects` section declares that type and says how its objects are linked: to the case's other objects
(`o2o`) and to its events (`link_events`); see [orchestrator.md](orchestrator.md). A process with references but
no `objects` section is a load error. The type's case attribute is a list, in the order the references are
listed, or a plain id if the `objects` section declares the type `single`, and then the pick's `quantity`, if
given, must be 1. Each reference draws into a slot of its own, which no log column shows, so several references
may pick from one catalogue, and `with` works over each reference's own picks.

A catalogue's type keeps every id in its list, in the order they came, repeats included, whether picked or
received in a message: a repeat is one unit more of the object, so in Shop two Kindles and an iPad give
`["Shop-product-Kindle", "Shop-product-Kindle", "Shop-product-iPad"]`. The object still joins the case once. A
single catalogue type may get the same id again, but another one stops the run.

`as`, optional, also keeps a copy of a reference's own picks under a case attribute of that name, a log column, in
the same shape: a list, or a plain id for a single type. It must be a non-empty string that names no object type.
It is for roles, such as an origin and a destination picked from one catalogue, or the product added to the
others. With these references, a case gets its products and, separately, the one added to them:

From `testing_scripts/assets/stock_reservation/shop.json`

```json
[
  {
    "catalogue": "product",
    "pick": {
      "weights": {
        "iPhone": 2,
        "iPad": 2,
        "MacBook": 1
      }
    },
    "quantity": {
      "case_attribute": "item_count"
    },
    "as": "products"
  },
  {
    "catalogue": "product",
    "pick": {
      "weights": {
        "MacBook": 1
      }
    },
    "quantity": 1,
    "as": "addition"
  }
]
```

**A reference names a catalogue of its own organization**, any of them, never another organization's: the
processes of one organization share its catalogues, and what one organization knows reaches another only in
messages, copied under any name the receiver chooses. Each organization's setup reads only its own settings, so
another organization's catalogue is an unknown catalogue to it. Each catalogue object is written once in the OCEL
file, whichever processes link it. Ids are unique within a catalogue. In Order Management, Sales picks the
customers and the products, all in Shop's catalogues; the Warehouse receives each item's product in a message and
looks up its weight and price in Shop's products through its `objects` section, with no reference.

**Ids outside the organization.** Inside an organization's settings, an object has its short id: pick weights,
a catalogue change's `objects`, and values a process's settings draw and look up with `with` name it so. Outside
the organization, an object's id is `<organization>-<catalogue>-<id>`, e.g. `Shop-customer-c1`: in the engines' log
rows, in the messages they send, in their final reports, and in the OCEL file, where its type stays the catalogue's
name. A pool's objects are `Shop-customer-1` and on. An engine adds the prefix to the objects it picks, so
the ids leave it carrying their organization. A received id is kept as it is: a lookup with `with` finds one of the
organization's own objects by either id, while another organization's object keeps that organization's id, so a
partner's `c1` is never taken for the receiver's own `c1`; its lookup brings nothing, with one warning per type and
attribute. Two organizations with a customer `c1` give two objects in the combined OCEL file,
`Restaurant-customer-c1` and `Wolt-customer-c1`.

## Pick

A uniform pick gives each object the same probability. A list also accepts relative weights by id.
Unlisted objects have weight zero. In the Stock Reservation references above, iPhone and iPad each have
twice the chance of MacBook in the first pick. The second always picks MacBook.

Picks are drawn when the case is created, from a generator of their own, seeded from the seed, the process
and the reference's place in its process's `references`. The same seed therefore gives the same picks, and adding
a pick doesn't change any of the process's other draws. Nobody outside an engine sees its inside: the organization's
setup hands a pick to an engine when it builds it, and the engine adds the picked objects to the case's objects.

### Quantity

The first Sales reference above reads `item_count` and picks that many products independently, with
replacement. The second picks one more. Both contribute to the case's product list. The separate `products`
and `addition` attributes retain the two lists for the initial quote and its modification.

- `quantity` is a whole number of at least 0 (0 gives an empty list) or a `case_attribute` naming an attribute
  the process draws in its `case_attributes`, read when the case is created. A value it draws that isn't a
  whole number of at least 0 picks one object, with one warning.
- Without `quantity`, a reference picks one object. The type's `single` setting determines the shape of the
  case value. With `as`, the log also shows this reference's picks, using JSON text for a list.

### With

A reference's `with` maps case attribute names to values from that reference's picks. Without `quantity`,
a plain attribute name copies one value. A function computes a sum, count, minimum, or maximum over the
picked objects, including repeated picks.

From `testing_scripts/assets/order_management/shop.json`

```json
{
  "catalogue": "product",
  "pick": "uniform",
  "quantity": {
    "case_attribute": "item_count"
  },
  "with": {
    "price": {
      "sum": "price",
      "initial": 5.0
    }
  }
}
```

Sales starts the sum at 5.00 and adds each product's price at case creation. With no products the fee
alone remains. Without `initial`, an empty sum or count is zero and an empty minimum or maximum has no
value. For minimum and maximum, `initial` participates as another value.

The values are case values like those drawn in `case_attributes` from then on: columns of the log, and usable in
conditions, `copy`, published messages and `aggregate`.

- `with` reads a list or a pool, whose objects and attributes exist from the start of the run, and every object
  of the catalogue must have each attribute it names; a sum, a min or a max needs it as a number (on a pool: a
  continuous attribute, or a discrete one whose keys are numbers).
- On a pick with `quantity`, a plain name is a load error: say what to compute over the objects. On a single pick
  a function is allowed, over the one object: a sum is its value, a count is 1.
- `initial` is a number, negative too, and only next to a function: a plain copy has none.
- `with` draws nothing: adding it changes neither the picks nor any other draw.

An object's attribute in the `objects` section can look up a catalogue object too: with `catalogue` and its own
`with`, it brings the attributes of the object its copied or drawn value names ([orchestrator.md](orchestrator.md)).
The Warehouse of Order Management brings each item's product's `weight` and `price` this way.

The engine gets its organization's catalogue values once, when it is built: its own company's data, given at
setup. The orchestrator gets none of them; only values a process sends in a message pass through it,
unread.

## Access

Every process of an organization may use each of its catalogues, unless `catalogue_access`, next to the
catalogues, restricts one to the processes it names; a catalogue not listed stays open to every process of the
organization. Restrictions apply to references and catalogue lookups in object attributes. They do not
prevent processes from exchanging object ids and values in messages. The setup gives each engine the objects and
changes of only the catalogues its process may use, and the names of the others, to recognize their ids. So an
engine's final report gives values only for the catalogue objects of catalogues its process may use, and lists any
other object of its organization's catalogues its cases held by its id and type, without values.

## Changes

Catalogue values can change during the run: prices rise, a product goes on sale. An organization's
`catalogue_changes`, next to its catalogues, change its catalogues' attributes on the clock:

From `testing_scripts/assets/order_management/shop.json`

```json
[
  {
    "catalogue": "product",
    "attribute": "price",
    "every": {
      "days": 60
    },
    "multiply": 1.03,
    "round": 2
  }
]
```

Specify `catalogue`, `attribute`, and either `every` (a positive interval in weeks, days, or hours from
the start) or `at` (one timestamp, UTC by default). Choose one of `multiply`, `add`, or `set`. The first
two require numbers. Use `round` for decimal places and `objects` to limit the change to selected ids.
By default the change applies to every object in the catalogue.

**A timetable, not an event.** A change on the clock can be worked out in advance, so nothing happens at run
time: no engine and not the orchestrator acts on it. Whoever reads a value reads the one valid at that moment:

- A change at moment t is valid from t on, inclusive: a read at exactly t sees the new value.
- Changes at the same moment apply in the order they are listed: `add 10` then `multiply 2` makes 100 into 220,
  the other way round into 210.
- `round` rounds after every change, so the next one starts from the rounded value: 699 → 719.97 → 741.57.

**An amount from a range.** With `between`, each object draws an amount uniformly between the bounds at
each change. Rounding follows the draw.

On day 60 the Kindle's price may rise by 3.1% and the iPad's by 6.5%, on day 120 by 5.8% and 4.0%. The draws are
part of the timetable: they are fixed by the run's seed, the change, the object and the moment, so the same seed
gives the same prices, in whatever order they are read, and adding a range draws from no other generator, so the
rest of the run doesn't change. Without a seed, they differ from run to run.

**Who reads the value when:**

| Reader | Reads the value valid |
|---|---|
| a pick's `with` | when the case is created |
| the OCEL output | at the start of the run and at every change |

A value already given to a case stays: an order keeps the price it was placed at. In Order Management, whose
product prices rise by 3% every 60 days, an order of just a Kindle (79.99 at the start, plus the fee of 5.00)
costs 84.99 in May 2023, 87.39 in June and 97.73 in February 2024, and keeps that price to the end.

**In the OCEL output**, a changed attribute is written with its value at the start of the run, and again at every
change through the last event of the engines whose cases held the object. Changes at the same moment give one
value. The values come from an engine whose process may use the object's catalogue (see "Access"); an object that
only processes without access held is written with its id and type, without values.

- An organization changes only its own catalogues: what another knows of them reaches it only in messages.

## Worked example: Order Management

The Order Management example ([order-management.md](order-management.md)) is one organization, Shop, with 15
customers and 20 products in its catalogues: Sales picks a customer uniformly for each order and its products, one
per item, and the Warehouse looks up each item's product, which the order names in its message. The products'
prices rise by 3% every 60 days. Its configuration, `testing_scripts/assets/order_management/simulation.json`,
names Shop's file:

```json
{
  "organizations": [
    {"name": "Shop", "file": "shop.json"}
  ],
  "seed": 1,
  "start_time": "2023-04-03T06:00:00+00:00"
}
```

Shop's file, `shop.json`, next to it, holds its catalogues, their changes, and its processes:

```json
{
  "catalogues": {
    "customer": [
      {"id": "c1"}, {"id": "c2"}, {"id": "c3"}, {"id": "c4"}, {"id": "c5"},
      {"id": "c6"}, {"id": "c7"}, {"id": "c8"}, {"id": "c9"}, {"id": "c10"},
      {"id": "c11"}, {"id": "c12"}, {"id": "c13"}, {"id": "c14"}, {"id": "c15"}
    ],
    "product": [
      {"id": "iPhone X", "attributes": {"weight": 0.172, "price": 699}},
      {"id": "iPhone 8", "attributes": {"weight": 0.21, "price": 529}},
      {"id": "Fire Stick", "attributes": {"weight": 0.2, "price": 39.99}},
      {"id": "iPad Air", "attributes": {"weight": 0.44, "price": 476}},
      {"id": "Fire Stick 4K", "attributes": {"weight": 0.28, "price": 89.99}},
      {"id": "iPad Pro", "attributes": {"weight": 0.483, "price": 1099}},
      {"id": "Echo Plus", "attributes": {"weight": 1.28, "price": 149.99}},
      {"id": "Kindle Paperwhite", "attributes": {"weight": 0.495, "price": 129}},
      {"id": "Echo Show 8", "attributes": {"weight": 0.98, "price": 129.99}},
      {"id": "MacBook Pro", "attributes": {"weight": 1.37, "price": 2500}},
      {"id": "iPad mini", "attributes": {"weight": 0.28, "price": 449}},
      {"id": "Echo Studio", "attributes": {"weight": 1.48, "price": 199.99}},
      {"id": "Echo Dot", "attributes": {"weight": 0.38, "price": 29.99}},
      {"id": "iPhone 11 Pro", "attributes": {"weight": 0.188, "price": 1149}},
      {"id": "MacBook Air", "attributes": {"weight": 1.25, "price": 2200}},
      {"id": "Echo Show 5", "attributes": {"weight": 0.88, "price": 89.99}},
      {"id": "Echo", "attributes": {"weight": 0.78, "price": 99.99}},
      {"id": "iPad", "attributes": {"weight": 0.483, "price": 495}},
      {"id": "Kindle", "attributes": {"weight": 0.483, "price": 79.99}},
      {"id": "iPhone 11", "attributes": {"weight": 0.166, "price": 799}}
    ]
  },
  "catalogue_changes": [
    {"catalogue": "product", "attribute": "price", "every": {"days": 60}, "multiply": 1.03, "round": 2}
  ],
  "processes": [
    {
      "name": "Sales",
      "bpmn_path": "sales.bpmn",
      "json_path": "sales.json",
      "arrivals": 2000,
      "references": [
        {"catalogue": "customer", "pick": "uniform"},
        {"catalogue": "product", "pick": "uniform", "quantity": {"case_attribute": "item_count"},
         "with": {"price": {"sum": "price", "initial": 5.00}}}
      ]
    },
    {
      "name": "Warehouse",
      "bpmn_path": "warehouse.bpmn",
      "json_path": "warehouse.json"
    },
    {
      "name": "Packaging",
      "bpmn_path": "packaging.bpmn",
      "json_path": "packaging.json",
      "arrivals": 1450
    }
  ]
}
```

Run it with

```
poetry run prosimos start-orchestration --config testing_scripts/assets/order_management/simulation.json \
  --ocel_out_path om.json
```

Sales's first reference picks the order's customer, and its second the order's products, as many as
`item_count` says, giving the order `price`: 5.00 plus their prices. Both join the order's objects, which
`sales.json`'s `objects` section declares: the order, created by place order (`Throw_ItemOrdered`), whose
customer `places` it; the customer, linked to place order and confirm order only; and the products, linked to no
event. `ProductOrdered` is published once per product (`fan_out` over the list `product`) and starts an item in
the Warehouse, whose `objects` section looks up the product's `weight` and `price` in Shop's products and links
the item to its product (`is a`) and its order (`part of`). Every price is read when the order and its items are
created, so every order costs 5.00 plus its items' prices at every point of the run.

In the resulting `om.json`, follow the customer's relationships to its orders. Each item links to its
order and product. The package links to its items. To find the corresponding case in the CSV, use the
process and case number recorded for the object's join in the engine, never the digits of its id.

## Errors and warnings

Each organization's setup checks its own catalogues, and its errors name its file and identify the process and
reference by their positions in it. Check that ids are unique within each catalogue, pool sizes are positive
integers and access lists name the organization's own processes. Weights must name known ids and be nonnegative
with a positive total.
A variable quantity must read a declared case attribute. Names supplied by `with` must not conflict with a case
attribute, a message copy target or another reference's values.

**Warnings.** A quantity read from an attribute that isn't a whole number of at least 0, once per pick, in the
run report's warnings; the pick then chooses one object:

```
item_count is 2.5, no whole number of at least 0; the product pick (reference 2 of Sales) picks one
```

**When the engine is built.** A process with references but no `objects` section stops the run when its engine is
built: `Invalid 'objects' section: process 'Sales' has references but no objects section; a reference's picks join
the case's objects of its catalogue's type`. A process JSON whose `objects` section holds types its references pick
fails on its own, when Prosimos reads it, e.g. `Invalid 'objects' section: process 'Sales', objects['order'].o2o
names target type 'customer', which the case never holds`. Run it through its configuration, where the references
pick them.

## Limitations

- **Organizations never share a catalogue:** what one knows reaches another in messages.
- **The organization isn't an attribute in the OCEL output** yet: a catalogue object says whose it is only in its
  id, and the processes' objects don't say.
- **Changes come only from the clock.** Changes caused by what processes do (picking an item lowers its stock)
  are outside the timetable.
