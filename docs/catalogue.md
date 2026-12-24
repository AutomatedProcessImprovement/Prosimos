# Catalogue and references

Some objects never have events of their own: customers, products, suppliers. Events and other objects only
refer to them. In the OCEL output each is an object, with its own attributes, linked to the orders it placed and
to the events that involved it.

Two keys of the configuration file (see [orchestrator.md](orchestrator.md)) do this. A company holds its own
master data, shared by its processes, so the catalogues belong to an organization and the references to its
processes:

- the organization's **catalogues** declare the objects: who exists, and with which attributes;
- a process's **reference** picks objects of one of its organization's catalogues when a case is created, which
  join the case's objects of the type named after the catalogue; the process's `objects` section declares that
  type and how it is linked ([orchestrator.md](orchestrator.md)); with `with`, the case also starts with attributes
  of the objects it picked;
- the organization's **catalogue_changes**, optional, change its catalogues' attributes on the clock, e.g. prices
  that rise every 60 days (see "Changes");
- the organization's **catalogue_access**, optional, says which of its processes may use a catalogue (see
  "Access").

A first example, with two customers and Sales choosing one for every order. The configuration:

```json
{"name": "Shop",
 "catalogues": {
   "customer": [
     {"id": "c1", "attributes": {"segment": "retail"}},
     {"id": "c2", "attributes": {"segment": "business"}}
   ]
 },
 "processes": [
   {"name": "Sales", "bpmn_path": "sales.bpmn", "json_path": "sales.json", "arrivals": 100,
    "references": [{"catalogue": "customer", "pick": "uniform"}]}
 ]}
```

And the `objects` section of `sales.json`:

```json
"objects": {
  "order": {"created_by": "Throw_ItemOrdered", "single": true,
            "o2o": {"customer": {"qualifier": "places", "reverse": true}}},
  "customer": {"single": true}
}
```

Every Sales case gets `c1` or `c2` as its customer when it is created. The OCEL file then has the objects
`c1` and `c2` of type `customer`, each linked by `places` to its orders, and every event of an order linked
to its customer.

## Catalogue or process?

A catalogue is for objects that are only referred to. **Objects that do things belong in a process, not in
a catalogue.** A package is created, collects items and is shipped: those are events, so packages are the
cases of a Packaging process. A customer who only places orders is referred to by the orders and belongs
in the catalogue. If customers had events of their own as customers, e.g. registering or changing their
address, they would be the cases of a process too.

## The two catalogue forms

| Form    | Written as                                    | Ids                                     | Use it when                                                    | Written to OCEL                            |
|---------|-----------------------------------------------|-----------------------------------------|----------------------------------------------------------------|--------------------------------------------|
| List    | `[{"id": ..., "attributes": {...}}, ...]`     | as given                                | the objects are few and known, each with its own values        | every object, referred to or not           |
| Pool    | `{"size": N, "attributes": [...]}`            | `<name>-1` to `<name>-N`                | the set is fixed but too large to type out                     | only the objects some case refers to       |

The catalogue's name (`customer` above) is the objects' OCEL type.

### List

```json
"customer": [
  {"id": "c1", "attributes": {"segment": "retail"}},
  {"id": "c2", "attributes": {"segment": "retail"}},
  {"id": "c3", "attributes": {"segment": "business"}}
]
```

- `id` (required): a non-empty string, the object's OCEL id.
- `attributes` (optional): name → value, any JSON values, written as given.

Every object is written, with its attributes timed at the start of the run, whether or not a case refers to
it; an attribute that changes is written again at every change (see "Changes").

### Pool

```json
"customer": {"size": 1500,
  "attributes": [
    {"name": "segment", "type": "discrete",
     "values": [{"key": "retail", "value": 0.8}, {"key": "business", "value": 0.2}]},
    {"name": "credit_limit", "type": "continuous",
     "values": {"distribution_name": "norm",
                "distribution_params": [{"value": 5000}, {"value": 1000}, {"value": 1000}, {"value": 9000}]}}]}
```

- `size` (required): a whole number, at least 1.
- `attributes` (optional): in exactly the format of a process's `case_attributes`, discrete or continuous,
  drawn by Prosimos's case attribute code.

The ids are `customer-1` to `customer-1500`. Each object's attributes are drawn once, at the start of the
run, from a generator seeded from the seed and the catalogue's name, so the same seed gives the same pool.
Only the objects that some case's referenced attribute names are written, with their attributes timed at
the start of the run: with 2,000 orders picking uniformly from 1,500 customers, about 1,100 of them.

## References

A reference, in a process's `references`, picks objects of one of its organization's catalogues for each case:

| Key         | Required | Example                       | Meaning                                                                                                     |
|-------------|----------|-------------------------------|-------------------------------------------------------------------------------------------------------------|
| `catalogue` | yes      | `"customer"`                  | the organization's catalogue it picks from                                                                  |
| `pick`      | yes      | `"uniform"`                   | how it chooses the objects (see "Pick")                                                                     |
| `quantity`  | no       | `{"case_attribute": "items"}` | how many objects it chooses, into a list (see "Quantity")                                                   |
| `with`      | no       | `{"weight": "weight"}`        | values the case starts with, copied from the picked object or computed over the picked objects (see "With") |
| `as`        | no       | `"addition"`                  | a case attribute that also keeps the reference's own picks, a column of the log                             |

When a case is created, each reference picks, and the picked objects join the case's objects of the type named
after the catalogue, at the case's start event and its arrival time, the time recorded for each of them. The
process's `objects` section declares that type and says how its objects are linked: to the case's other objects
(`o2o`) and to its events (`link_events`); see [orchestrator.md](orchestrator.md). A process with references but
no `objects` section is a load error. The type's case attribute is a list, in the order the references are
listed, or a plain ID if the `objects` section declares the type `single`, and then the pick's `quantity`, if
given, must be 1. Each reference draws into a slot of its own, which no log column shows, so several references
may pick from one catalogue, and `with` works over each reference's own picks.

A catalogue's type keeps every ID in its list, in the order they came, repeats included, whether picked or
received in a message: a repeat is one unit more of the object, so two Kindles and an iPad give
`["Kindle", "Kindle", "iPad"]`. The object still joins the case once. A single catalogue type may get the same ID
again, but another one stops the run.

`as`, optional, also keeps a copy of a reference's own picks under a case attribute of that name, a log column, in
the same shape: a list, or a plain ID for a single type. It must be a non-empty string that names no object type.
It is for roles, such as an origin and a destination picked from one catalogue, or the product added to the
others. With these references, a case gets its products and, separately, the one added to them:

```json
"references": [
  {"catalogue": "product", "pick": "uniform", "quantity": 2},
  {"catalogue": "product", "pick": "uniform", "as": "addition"}
]
```

**A reference names a catalogue of its own organization**, any of them, never another organization's: the
processes of one organization share its catalogues, and what one organization knows reaches another only in
messages, copied under any name the receiver chooses. Each catalogue object is written once in the OCEL file,
whichever processes link it. Catalogue names are unique across the configuration, since they are object types of
the OCEL output (a partner's products get a name of their own, e.g. `partner_product`), and ids are unique across
all catalogues. In Order Management, Sales picks the customers and the products, all in Shop's catalogues; the
Warehouse receives each item's product in a message and looks up its weight and price in Shop's products through
its `objects` section, with no reference.

## Pick

| Pick                        | Catalogue    | Each case gets                                                            |
|-----------------------------|--------------|---------------------------------------------------------------------------|
| `"uniform"`                 | list or pool | any object, all equally likely                                            |
| `{"weights": {id: w, ...}}` | list         | an object with chances in proportion to the weights                       |

The tables below are the picks of the first 6 orders of a Sales process (object type `order`) with seed 1, as a run gives them;
the list examples use the catalogue `c1`, `c2`, `c3`.

**`"uniform"`**: every object equally likely.

| Order    | order-0 | order-1 | order-2 | order-3 | order-4 | order-5 |
|----------|---------|---------|---------|---------|---------|---------|
| customer | c2      | c2      | c2      | c3      | c1      | c1      |

**`{"weights": {"c1": 3, "c2": 1, "c3": 1}}`**: c1 three times as likely as c2 or c3, i.e. 60/20/20%.
Ids left out of `weights` are never picked. Weights are numbers of at least 0, not all 0. A list only: a
pool's ids aren't known by name.

| Order    | order-0 | order-1 | order-2 | order-3 | order-4 | order-5 |
|----------|---------|---------|---------|---------|---------|---------|
| customer | c1      | c1      | c2      | c3      | c1      | c1      |

Picks are drawn when the case is created, from a generator of their own, seeded from the seed, the process
and the reference's place in its process's `references`. The same seed therefore gives the same picks, and adding
a pick doesn't change any of the process's other draws. Engines stay black boxes: the orchestrator hands a pick to
an engine when it builds it, and the engine adds the picked objects to the case's objects.

### Quantity

```json
{"catalogue": "product", "pick": {"weights": {"iPhone X": 433, "iPhone 8": 408, ...}},
 "quantity": {"case_attribute": "items"}}
```

With `quantity`, a `"uniform"` or weights pick chooses that many objects when the case is created, and they all
join the case's objects of the catalogue's type, in order (see "References"). Each choice is
independent, by the same rule, so an object can come more than once, as `iPhone 8` does for `order-2` below. Picks
of the first 4 orders of Order Management's Sales with seed 1, with its 20 products and weights per product:

| Order   | items | products                                                                         |
|---------|-------|----------------------------------------------------------------------------------|
| order-0 | 5     | Kindle, iPad, iPhone 11 Pro, Echo, MacBook Pro                                   |
| order-1 | 3     | Fire Stick, Echo, iPhone 11                                                      |
| order-2 | 7     | iPhone 11, iPhone X, Echo Show 5, iPad, iPad Air, iPhone 8, iPhone 8             |
| order-3 | 1     | Echo                                                                             |

- `quantity` is a whole number of at least 0 (0 gives an empty list), or `{"case_attribute": ...}`: an attribute
  the process draws in its `case_attributes`, read when the case is created. A value it draws that isn't a
  whole number of at least 0 picks one object, with one warning.
- Without `quantity`, the pick chooses one object, a single value, as before.
- `quantity` needs a `pick`. With `with`, a list pick computes values over the objects it chose (see "With").
- With `as`, the list is also a column of the log, as JSON text. Choosing more objects draws more from the
  pick's own generator only, so the rest of the run stays the same.

### With

`with` gives the case values from the objects its reference picks. It maps the case's attribute, on the left, to
where the value comes from, on the right, in the shape of `copy` and `aggregate` ([messaging.md](messaging.md)):

- **a plain name copies** that attribute of the picked object, under the case's name for it:

  ```json
  {"catalogue": "product", "pick": "uniform", "with": {"weight": "weight", "price": "price"}}
  ```

  ```
  item item-0 picks "Fire Stick 4K"  ->  weight = 0.28, price = 89.99
  ```

  With `"with": {"list_price": "price"}`, the case gets `list_price = 89.99` instead.

- **`{"sum" | "count" | "min" | "max": attribute}` computes** over the picked objects, as `aggregate` does over
  the messages a case claims. On a pick with `quantity` (see "Quantity"), an object picked twice counts twice:

  ```json
  {"catalogue": "product", "pick": {"weights": {...}}, "quantity": {"case_attribute": "items"},
   "with": {"price": {"sum": "price"}}}
  ```

  | Order   | products                                                             | price                                               |
  |---------|----------------------------------------------------------------------|-----------------------------------------------------|
  | order-1 | Fire Stick, Echo, iPhone 11                                          | 39.99 + 99.99 + 799 = 938.98                        |
  | order-2 | iPhone 11, iPhone X, Echo Show 5, iPad, iPad Air, iPhone 8, iPhone 8 | 799 + 699 + 89.99 + 495 + 476 + 529 + 529 = 3616.99 |

  A sum of whole numbers is a whole number, any other is rounded once, at the end, so it doesn't depend on the
  order of the picks. Over no objects (a quantity of 0), a sum and a count are 0, and a min or a max has no value.

  `initial`, next to the function, is a number already among the values, as for `aggregate`
  ([messaging.md](messaging.md)): a count adds the objects to it, a sum, min or max takes it as one more value.
  An order priced at its products' prices plus a fee of 5.00:

  ```json
  "with": {"price": {"sum": "price", "initial": 5.00}}
  ```

  ```
  order-1 picks Fire Stick, Echo, iPhone 11  ->  price = 5.00 + 39.99 + 99.99 + 799 = 943.98
  ```

  Over no objects, each function gives `initial`. A pick's `with` computes everything when the case is created,
  from the objects' values at that moment (see "Changes"), so its value is written to the OCEL output as it is.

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
setup. The orchestrator sees nothing of them during the run.

## Access

Every process of an organization may use each of its catalogues, unless `catalogue_access`, next to the
catalogues, restricts one to the processes it names; a catalogue not listed stays open to every process of the
organization. It is a key of the organization, not of the catalogue, since a catalogue in list form has no room
for a key of its own:

```json
{"name": "Shop",
 "catalogues": {"customer": [...], "product": [...]},
 "catalogue_access": {"customer": ["Sales", "Billing"]},
 "processes": [...]}
```

Using a catalogue means having a reference that names it, whatever the reference does: pick from it, bring values
with `with`, or only write links. With the access above, a reference of the Warehouse to `customer` is a load
error (`Warehouse can't use catalogue 'customer': Shop allows only Sales, Billing`), while every process may still
use `product`. Access is about references only: a customer id that reaches the Warehouse in a message is an
ordinary value there, which it may copy and send on, but without a reference it links nothing.

## Changes

Catalogue values can change during the run: prices rise, a product goes on sale. An organization's
`catalogue_changes`, next to its catalogues, change its catalogues' attributes on the clock:

```json
"catalogue_changes": [
  {"catalogue": "product", "attribute": "price", "every": {"days": 60}, "multiply": 1.03, "round": 2},
  {"catalogue": "product", "attribute": "price", "at": "2024-12-01T00:00:00+00:00",
   "multiply": 0.8, "objects": ["Kindle", "Echo Plus"]}
]
```

The first raises every product's price by 3% every 60 days, rounded to cents; the second takes 20% off two
products from 1 December 2024 on.

| Key         | Required                        | Example                       | Meaning                                                                                                                 |
|-------------|---------------------------------|-------------------------------|-------------------------------------------------------------------------------------------------------------------------|
| `catalogue` | yes                             | `"product"`                   | a catalogue of the same organization                                                                                    |
| `attribute` | yes                             | `"price"`                     | the attribute it changes, which every object it changes has (on a pool: one of its `attributes`)           |
| `every`     | one of `every`, `at`            | `{"days": 60}`                | repeated, counted from the start of the run: `{"weeks" \| "days" \| "hours": n}`, n a number above 0                    |
| `at`        |                                 | `"2024-12-01T00:00:00+00:00"` | once, at that time; a time without a time zone is taken as UTC                                                          |
| `multiply`  | one of `multiply`, `add`, `set` | `1.03`                        | multiplies the value by a number, or by an amount drawn from `{"between": [low, high]}`; the attribute must be a number |
| `add`       |                                 | `100`                         | adds a number to the value, or an amount drawn from a range; the attribute must be a number                             |
| `set`       |                                 | `"business"`                  | replaces the value, with any value, or an amount drawn from a range                                                     |
| `round`     | no                              | `2`                           | the decimal places the value is rounded to after the change; without it, values aren't rounded                          |
| `objects`   | no                              | `["Kindle"]`                  | the ids of the objects it changes; without it, every object of the catalogue                                            |

**A timetable, not an event.** A change on the clock can be worked out in advance, so nothing happens at run
time: no engine and not the orchestrator acts on it. Whoever reads a value reads the one valid at that moment:

- A change at moment t is valid from t on, inclusive: a read at exactly t sees the new value.
- Changes at the same moment apply in the order they are listed: `add 10` then `multiply 2` makes 100 into 220,
  the other way round into 210.
- `round` rounds after every change, so the next one starts from the rounded value: 699 → 719.97 → 741.57.

**An amount from a range.** The amount of `multiply`, `add` or `set` may be `{"between": [low, high]}` instead of
a number: each object draws its own amount, uniformly in that range, at each change, and `round` rounds after the
draw:

```json
{"catalogue": "product", "attribute": "price", "every": {"days": 60},
 "multiply": {"between": [1.03, 1.07]}, "round": 2}
```

On day 60 the Kindle's price may rise by 3.1% and the iPad's by 6.5%, on day 120 by 5.8% and 4.0%. The draws are
part of the timetable: they are fixed by the run's seed, the change, the object and the moment, so the same seed
gives the same prices, in whatever order they are read, and adding a range draws from no other generator, so the
rest of the run doesn't change. Without a seed, they differ from run to run.

**Who reads the value when:**

| Reader                           | Reads the value valid                                                                       |
|----------------------------------|---------------------------------------------------------------------------------------------|
| a pick's `with`                  | when the case is created                                                                    |
| the OCEL output                  | at the start of the run and at every change                                                 |

A value already given to a case stays: an order keeps the price it was placed at. In Order Management, whose
product prices rise by 3% every 60 days, an order of just a Kindle (79.99 at the start, plus the fee of 5.00)
costs 84.99 in May 2023, 87.39 in June and 97.73 in February 2024, and keeps that price to the end.

**In the OCEL output**, a changed attribute is written with its value at the start of the run, and again at every
change after that, up to the end of the run, its last event; changes at the same moment give one value. Order
Management's Kindle, with seed 1:

```json
{"id": "Kindle", "type": "product",
 "attributes": [{"name": "weight", "value": 0.483, "time": "2023-04-03T06:00:00.000000Z"},
                {"name": "price", "value": 79.99, "time": "2023-04-03T06:00:00.000000Z"},
                {"name": "price", "value": 82.39, "time": "2023-06-02T06:00:00.000000Z"},
                {"name": "price", "value": 84.86, "time": "2023-08-01T06:00:00.000000Z"}, ...,
                {"name": "price", "value": 98.38, "time": "2024-05-27T06:00:00.000000Z"}]}
```

- An organization changes only its own catalogues: what another knows of them reaches it only in messages.

## Worked example: Order Management

The Order Management example ([order-management.md](order-management.md)) is one organization, Shop, with 15
customers and 20 products in its catalogues: Sales picks a customer uniformly for each order and its products, one
per item, and the Warehouse looks up each item's product, which the order names in its message. The products'
prices rise by 3% every 60 days. This is its full configuration,
`testing_scripts/assets/order_management/simulation.json`:

```json
{
  "organizations": [
    {
      "name": "Shop",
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
  ],
  "seed": 1,
  "start_time": "2023-04-03T06:00:00+00:00"
}
```

Run it with

```
poetry run prosimos start-orchestration --config testing_scripts/assets/order_management/simulation.json --ocel_out_path om.json
```

Sales's first reference picks the order's customer, and its second the order's products, as many as
`item_count` says, giving the order `price`: 5.00 plus their prices. Both join the order's objects, which
`sales.json`'s `objects` section declares: the order, created by place order (`Throw_ItemOrdered`), whose
customer `places` it; the customer, linked to place order and confirm order only; and the products, linked to no
event. `ProductOrdered` is published once per product (`fan_out` over the list `product`) and starts an item in
the Warehouse, whose `objects` section looks up the product's `weight` and `price` in Shop's products and links
the item to its product (`is a`) and its order (`part of`). Every price is read when the order and its items are
created, so every order costs 5.00 plus its items' prices at every point of the run.

**What appears in the OCEL file** (excerpts of that run, 2,000 orders):

- **The 15 customers**, type `customer`, without attributes, and `objectTypes` lists
  `{"name": "customer", "attributes": []}`. Each is linked by `places` to its orders, 118 to 149 per
  customer, 2,000 in all:

  ```json
  {"id": "c4", "type": "customer",
   "attributes": [],
   "relationships": [{"objectId": "order-75b4a581eced879e", "qualifier": "places"},
                     {"objectId": "order-028c473e622b8ed9", "qualifier": "places"}, ...]}
  ```

- **The orders** have `price`, 5.00 plus their products' prices when they are placed:

  ```json
  {"id": "order-75b4a581eced879e", "type": "order",
   "attributes": [{"name": "price", "value": 3937.99, "time": "2023-04-03T06:00:00.000000Z"}],
   "relationships": []}
  ```

  Its products are Fire Stick 4K, iPad, iPad mini, MacBook Air and iPhone X: 5.00 + 89.99 + 495 + 449 + 2200 + 699.

- **place order and confirm order** are linked to their order's customer, with the qualifier `customer`
  (4,000 links: 2,000 of each); **pay order** isn't, since the customer's `link_events` don't name it:

  ```json
  {"id": "e1", "type": "place order", "time": "2023-04-03T06:00:00.000000Z",
   "relationships": [{"objectId": "c4", "qualifier": "customer"},
                     {"objectId": "order-75b4a581eced879e", "qualifier": "order"}]}
  {"id": "e18", "type": "confirm order", "time": "2023-04-03T09:08:41.126852Z",
   "relationships": [{"objectId": "c4", "qualifier": "customer"},
                     {"objectId": "order-75b4a581eced879e", "qualifier": "order"}]}
  {"id": "e213", "type": "pay order", "time": "2023-04-05T09:04:17.505695Z",
   "relationships": [{"objectId": "order-75b4a581eced879e", "qualifier": "order"}]}
  ```

- **The 20 products**, type `product`, with `weight` and `price`, each written once, its `price` at the start of
  the run and at each of the seven rises before the run ends (see "Changes"). Each item **is a** product, and
  every event of the item is linked to its product, with the qualifier `product`; the order's events link no
  product:

  ```json
  {"id": "e12", "type": "pick item", "time": "2023-04-03T09:03:05.235343Z",
   "relationships": [{"objectId": "iPad", "qualifier": "product"},
                     {"objectId": "item-ed89fd6852ccaba9", "qualifier": "item"}]}
  ```

## Errors and warnings

**Load errors.** A configuration is checked when it is built (`SimulationConfig(...)` or
`SimulationConfig.from_json`). These errors stop reading the file at once, prefixed by its path:

| Message                                                                                                                            | Cause                                                 |
|------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------|
| `organizations[0].catalogues.customer[0]: 'id' must be a non-empty string`                                                         | a list object without an `id`, or an empty one        |
| `organizations[0].processes[0].references[0] is missing ['pick']`                                                                  | a reference without `catalogue` or `pick`             |
| `organizations[0].catalogue_changes[0] is missing ['attribute']`                                                                   | a change without `catalogue` or `attribute`           |
| `organizations[0]: 'catalogue_access' must be an object, catalogue name -> process names, got ['customer']`                        | `catalogue_access` that isn't an object               |
| `organizations[0].catalogue_changes[0] needs exactly one of every (repeated) and at (once), got neither`                           | a change with neither or both                         |
| `organizations[0].catalogue_changes[0] needs exactly one of multiply, add and set, got multiply, add`                              | a change with none of them, or more than one          |
| `organizations[0].catalogue_changes[0]: multiply must be a number, got '1.03'`                                                     | `multiply` or `add` given something else              |
| `organizations[0].catalogue_changes[0]: multiply between must be two numbers, [low, high], got [1.03]`                             | a range that isn't two numbers                        |
| `organizations[0].catalogue_changes[0]: multiply between has its low, 1.07, above its high, 1.03`                                  | a range whose low is above its high                   |
| `organizations[0].catalogue_changes[0].multiply: unknown key 'betwen'; allowed: between`                                           | another key in a range                                |
| `organizations[0].catalogue_changes[0].every must be {"weeks" \| "days" \| "hours": n}, n a number above 0, got {'days': 0}`       | another period                                        |
| `organizations[0].catalogue_changes[0]: at must be a date and time, e.g. "2024-12-01T00:00:00+00:00", got 'the first of December'` | a time that can't be read                             |
| `organizations[0].catalogue_changes[0]: round must be a whole number of at least 0 (decimal places), got 1.5`                      | another `round`                                       |
| `organizations[0].catalogue_changes[0]: round needs a number to round, and set gives 'cheap'`                                      | `round` with a `set` that isn't a number              |
| `organizations[0].catalogue_changes[0]: objects must be a non-empty list of object ids, got []`                                    | another `objects`                                     |

All the others are collected and raised together, as one `ValueError` starting `Invalid catalogue: `, the
problems separated by `; `. A pool of size 0 picked from with weights, for example, breaks two rules:

```
Invalid catalogue: catalogue 'customer': size must be a whole number of at least 1, got 0; organizations[0].processes[0].references[0] has weights on pool 'customer'; a pool can only be picked from uniformly
```

The messages, by the key they are about:

| Key                          | Message                                                                                                                                                                                                                                                        |
|------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `id`                         | `catalogue ids are repeated: ['x']` (ids are unique across all catalogues)                                                                                                                                                                                     |
| `size`                       | `catalogue 'customer': size must be a whole number of at least 1, got 0`                                                                                                                                                                                       |
| `attributes` (pool)          | `catalogue 'customer': attributes[0]: InvalidCaseAttributeException: Case attribute segment: probabilities' sum should be equal to 1` (Prosimos's own message)                                                                                                 |
| `catalogue`                  | `organizations[0].processes[0].references[0] names unknown catalogue 'clients'`                                                                                                                                                                                |
| `catalogue`                  | `organizations[1].processes[0].references[0] names catalogue 'product' of organization Shop; a reference names a catalogue of its own organization`                                                                                                            |
| `catalogue_access`           | `organizations[0].processes[1].references[0]: Warehouse can't use catalogue 'customer': Shop allows only Sales, Billing`                                                                                                                                       |
| `catalogue_access`           | `organizations[0].catalogue_access names unknown catalogue 'clients'`                                                                                                                                                                                          |
| `catalogue_access`           | `organizations[0].catalogue_access.customer must be a list of process names, got 'Sales'`                                                                                                                                                                      |
| `catalogue_access`           | `organizations[0].catalogue_access.customer is empty; leave catalogue 'customer' out to open it to every process`                                                                                                                                              |
| `catalogue_access`           | `organizations[0].catalogue_access.customer names ['Billing'], which are no processes of organization Shop`                                                                                                                                                    |
| catalogue name               | `catalogue 'customer' is declared by more than one organization: Shop, Partner`                                                                                                                                                                                |
| `pick`                       | `organizations[0].processes[0].references[0] pick must be "uniform" or {"weights": {id: weight, ...}}`                                                                                                                            |
| `quantity`                   | `organizations[0].processes[0].references[1] quantity must be a whole number of at least 0 or {"case_attribute": <case attribute>}, got -1`                                                                                                                    |
| `quantity`                   | `organizations[0].processes[0].references[1] quantity reads 'lines', which process Sales doesn't draw in its case_attributes; the quantity is read when the case is created`                                                                                   |
| `weights`                    | `organizations[0].processes[0].references[0] weights name ['c99'], which are no ids of catalogue 'customer'`                                                                                                                                                   |
| `weights`                    | `organizations[0].processes[0].references[0] weights must be numbers of at least 0, not all 0, got {'c1': 0, 'c2': 0}`                                                                                                                                         |
| `weights`                    | `organizations[0].processes[0].references[0] has weights on pool 'customer'; a pool can only be picked from uniformly`                                                                                                                                         |
| `with`                       | `organizations[0].processes[1].references[0] with must map attribute names to an attribute of the picked object or to one function of one, {"sum" \| "count" \| "min" \| "max": <attribute>}, got ['weight', 'price']`                                         |
| `with`                       | `organizations[0].processes[0].references[1] copies ['price'] on a pick with quantity; a list pick needs a function over the picked objects, e.g. {"sum": "price"}`                                                                                            |
| `with`                       | `organizations[0].processes[0].references[1] with sums, or takes the min or max of, ['price'], which not every object of catalogue 'product' has as a number`                                                                                                  |
| `with`                       | `organizations[0].processes[0].references[1] with 'price' initial must be a number, got '5'`                                                                                                                                                                   |
| `with`                       | `organizations[0].processes[0].references[1] with 'price' has initial but no function; initial is the first value a sum, count, min or max works over, and a plain copy has none`                                                                              |
| `with`                       | `organizations[0].processes[1].references[0] with names ['volume'], which not every object of catalogue 'product' has`                                                                                                                                         |
| `with`                       | `organizations[0].processes[1].references[0] brings price, which process Warehouse also draws in its case_attributes`                                                                                                                                          |
| `with`                       | `organizations[0].processes[1].references[0] brings customer, which process Warehouse also copies from a message (consume entries at ['Start_Item'])`                                                                                                          |
| `with`                       | `organizations[0].processes[1].references[0] brings weight, which another with also brings to process Warehouse`                                                                                                                                               |
| `catalogue_changes`          | `organizations[0].catalogue_changes[0] changes unknown catalogue 'products'`                                                                                                                                                                                   |
| `catalogue_changes`          | `organizations[0].catalogue_changes[0] changes catalogue 'product' of organization Partner; an organization changes its own catalogues`                                                                                                                        |
| `catalogue_changes`          | `organizations[0].catalogue_changes[0] changes 'colour', which objects ['iPhone X', ...] of catalogue 'product' don't have`                                                                                                                                    |
| `catalogue_changes`          | `organizations[0].catalogue_changes[0] changes 'colour', which catalogue 'customer' doesn't draw in its attributes` (a pool)                                                                                                                                    |
| `catalogue_changes`          | `organizations[0].catalogue_changes[0] multiply needs a number, and 'name' of objects ['b'] of catalogue 'product' isn't one`                                                                                                                                  |
| `catalogue_changes`          | `organizations[0].catalogue_changes[0] multiply needs a number, and catalogue 'customer' doesn't always draw 'segment' as one` (a pool)                                                                                                                         |
| `catalogue_changes`          | `organizations[0].catalogue_changes[0] names objects ['Walkman'], which are no ids of catalogue 'product'`                                                                                                                                                     |
| `with`                       | `organizations[0].processes[1].references[0] brings object_id, which is reserved for the object's own id`                                                                                                                                                      |

**Warnings.** A quantity read from an attribute that isn't a whole number of at least 0, once per pick, in the
run report's warnings; the pick then chooses one object:

```
item_count is 2.5, no whole number of at least 0; the pick of references[1] picks one
```

**When the engine is built.** A process with references but no `objects` section stops the run when its engine is
built: `Invalid 'objects' section: process 'Sales' has references but no objects section; a reference's picks join
the case's objects of its catalogue's type`. A process JSON whose `objects` section holds types its references pick
fails on its own, when Prosimos reads it, e.g. `Invalid 'objects' section: process 'Sales', objects['order'].o2o
names target type 'customer', which the case never holds`. Run it through its configuration, where the references
pick them.

## Limitations

- **Organizations never share a catalogue:** what one knows reaches another in messages.
- **The organization isn't written in the OCEL output** yet: catalogue objects and the processes' objects don't
  say whose they are.
- **Changes come only from the clock.** Changes caused by what processes do (picking an item lowers its stock)
  and random changes are future work.
