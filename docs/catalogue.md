# Catalogue and references

Some objects never have events of their own: customers, products, suppliers. Events and other objects only
refer to them, through a case attribute such as `customer = "c7"`. In a plain event log that value is just
text. In the OCEL output it should be an object, with its own attributes, linked to the orders it placed
and to the events that involved it.

Two keys of the configuration file (see [orchestrator.md](orchestrator.md)) do this. A company holds its own
master data, shared by its processes, so the catalogues belong to an organization and the references to its
processes:

- the organization's **catalogues** declare the objects: who exists, and with which attributes;
- a process's **reference** says that one of its attributes' value *is* the id of an object of one of its
  organization's catalogues (or a list of such ids), which OCEL links to write for it, and, with `pick`, chooses
  that value when a case is created; with `with`, the case also starts with attributes of the object it picked;
- the organization's **catalogue_changes**, optional, change its catalogues' attributes on the clock, e.g. prices
  that rise every 60 days (see "Changes");
- the organization's **catalogue_access**, optional, says which of its processes may use a catalogue (see
  "Access").

A first example, with two customers and Sales choosing one for every order:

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
    "references": [
      {"object_attribute": "customer", "catalogue": "customer",
       "o2o": "places", "reverse": true, "pick": "uniform"}
    ]}
 ]}
```

Every Sales case gets `customer` set to `c1` or `c2` when it is created. The OCEL file then has the objects
`c1` and `c2` of type `customer`, each linked by `places` to its orders, and every event of an order linked
to its customer.

## Catalogue or process?

A catalogue is for objects that are only referred to. **Objects that do things belong in a process, not in
a catalogue.** A package is created, collects items and is shipped: those are events, so packages are the
cases of a Packaging process. A customer who only places orders is referred to by the orders and belongs
in the catalogue. If customers had events of their own as customers, e.g. registering or changing their
address, they would be the cases of a process too.

## The three catalogue forms

| Form    | Written as                                    | Ids                                     | Use it when                                                    | Written to OCEL                            |
|---------|-----------------------------------------------|-----------------------------------------|----------------------------------------------------------------|--------------------------------------------|
| List    | `[{"id": ..., "attributes": {...}}, ...]`     | as given                                | the objects are few and known, each with its own values        | every object, referred to or not           |
| Pool    | `{"size": N, "attributes": [...]}`            | `<name>-1` to `<name>-N`                | the set is fixed but too large to type out                     | only the objects some case refers to       |
| Growing | `{"attributes": [...]}`                       | `<name>-1`, `<name>-2`, ... as created  | the population isn't fixed: new customers keep arriving        | the objects cases created                  |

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
- `attributes` (optional): in exactly the format of a process's `object_attributes`, discrete or continuous,
  drawn by Prosimos's case attribute code.

The ids are `customer-1` to `customer-1500`. Each object's attributes are drawn once, at the start of the
run, from a generator seeded from the seed and the catalogue's name, so the same seed gives the same pool.
Only the objects that some case's referenced attribute names are written, with their attributes timed at
the start of the run: with 2,000 orders picking uniformly from 1,500 customers, about 1,100 of them.

### Growing

```json
"customer": {"attributes": [
  {"name": "segment", "type": "discrete",
   "values": [{"key": "retail", "value": 0.8}, {"key": "business", "value": 0.2}]}]}
```

- `attributes` (optional): as for a pool. There is no list and no `size`.

The catalogue starts empty. One reference of the organization creates its objects as cases are created, with
`"pick": "new"` or `{"new_share": ...}` (see below); its other processes learn the ids from messages. Ids are
numbered in creation order: planned cases are created in case order when the engine is built, message-started
ones when their message arrives. Each new object's attributes are drawn in creation order, from a generator
seeded from the seed and the catalogue's name, so the same seed gives the same objects. They are timed when the
first case took the object's id, with the values valid then (see "Changes").

## References

A reference, in a process's `references`, ties one of the process's attributes to one of its organization's
catalogues:

| Key                | Required | Example                            | Meaning                                                                                                                                                |
|--------------------|----------|------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------|
| `object_attribute` | yes      | `"customer"`                       | the attribute whose value is a catalogue id, or a list of them (see "A list of ids")                                                                   |
| `catalogue`        | yes      | `"customer"`                       | the organization's catalogue the id belongs to                                                                                                         |
| `o2o`              | no       | `"places"`                         | qualifier of a link between the case's object and the catalogue object; without it, no such link                                                       |
| `reverse`          | no       | `true`                             | turns the `o2o` link around: from the catalogue object to the case's object (default `false`)                                                          |
| `link_events`      | no       | `["place order", "Confirm_Order"]` | which of the case's events link the catalogue object: names or ids of tasks and of message events that write events; without it every event, `[]` none |
| `pick`             | no       | `"uniform"`                        | the reference chooses the value itself (see "Pick")                                                                                                    |
| `quantity`         | no       | `{"object_attribute": "items"}`    | with `pick`, how many objects it chooses, into a list (see "Quantity")                                                                                 |
| `with`             | no       | `{"weight": "weight"}`             | values the case starts with, copied from the picked object or computed over the picked objects (see "With")                                            |
| `tag_along`        | no       | `true`                             | events of other cases that link the case's object link the catalogue object too (default `false`)                                                      |

### Two modes: with and without pick

**With `pick`, the reference assigns the value.** When a case is created, the reference chooses a catalogue
object and sets the attribute to its id, instead of `object_attributes`. Order Management picks its customer
this way:

```json
{"object_attribute": "customer", "catalogue": "customer", "pick": "uniform"}
```

The picked value is a normal case attribute from then on: it is a column of the log, and messages and
`copy` carry it like any other. The attribute must therefore not be in the process's `object_attributes`, and
none of the process's own consume entries may copy, append or aggregate into it, since that value would replace
the picked one. A process JSON whose messages publish a picked attribute only runs inside its configuration:
run on its own, the attribute isn't declared (Order Management's `sales.json` is an example).

**Without `pick`, the reference interprets a value that is already there**: drawn by the process's
`object_attributes`, or copied or appended from a message (not computed by `aggregate`, a number rather than an
id). If Sales drew `customer` in its `object_attributes` from c1 to c15, the same reference without `pick` would
make the drawn text an object:

```json
{"object_attribute": "customer", "catalogue": "customer", "o2o": "places", "reverse": true}
```

With `with`, the object's attributes come along too (see "With for a received value").

**A reference names a catalogue of its own organization**, any of them, never another organization's: the
processes of one organization share its catalogues, and what one organization knows reaches another only in
messages, copied under any name the receiver chooses. Each catalogue object is written once in the OCEL file,
whichever processes link it. Catalogue names are unique across the configuration, since they are object types of
the OCEL output (a partner's products get a name of their own, e.g. `partner_product`), and ids are unique across
all catalogues. In Order Management, Sales picks the customers and the products, and the Warehouse looks up each
item's product, all in Shop's catalogues; the items get their order's customer from `ItemOrdered` as an attribute,
and the Warehouse has no reference on it, so the items aren't linked to the customers.

A value that isn't an id of the catalogue gets no link, and a warning (see "Errors and warnings").

### The links

- **`o2o`**: the object of every case of the process is linked to the catalogue object of each value its
  attribute took, with `o2o` as qualifier. With `"o2o": "placed by"`, order `order-13` is linked to
  customer `c1`; with `"o2o": "places", "reverse": true`, customer `c1` is linked to order `order-13`.
- **`link_events`**: each event of the case named there is linked to the catalogue object of the value the
  attribute had when the event completed, with the attribute's name as qualifier. With
  `"link_events": ["place order", "confirm order"]`, place order and confirm order link `customer`, pay
  order doesn't. `"Confirm_Order"`, the task's id, works as well as its name. A message event, by name or
  id, links on the event it writes, e.g. `"place order"`; it writes one only when its entry has a `qualifier`
  ([orchestrator.md](orchestrator.md), "One event linked to many objects"), so naming one without is a load error.
  Without the key, every event of the case is linked, its message events too; with `[]`, none.
- **`tag_along`**: every event of another case, of any process, that links the case's object, through its
  messages or what their entries carry, also links the catalogue object of the value the attribute had when the event
  completed, with the attribute's name as qualifier. With `"tag_along": true` on the Warehouse's product
  reference, place order, which links its items, links their products too. The case's own events follow
  `link_events` alone. Only references tag along; links between two processes' objects are passed on by a
  message entry's `carry`.
- A process without an `object_type` writes no objects and no events, so its references link nothing;
  their values still count as referred to, so the pool objects they name are written.

### A list of ids

An attribute may hold a list of ids instead of one, such as a list that `append` builds from the messages a
case collects ([messaging.md](messaging.md)), or a pick with `quantity` (see "Quantity"). Each entry of the list is then a catalogue object, linked exactly
as a single value is: by `o2o` to the case's object, from the events named in `link_events`, and with
`tag_along`. An event links the entries of the list the attribute held when it completed, and an id the list
repeats is linked once. An order that appends the ids of the items it collects into `item_ids`:

```json
{"object_attribute": "item_ids", "catalogue": "item", "o2o": "contains"}
```

```
item_ids = ["i17", "i23", "i12"]  ->  order-0 contains i17, i23 and i12;
                                      Pack, after the third item, links all three; Pick, before the first, none
```

An entry that isn't in the catalogue gets no link and a warning; the list's other entries are linked.

### References with an objects section

In a process whose JSON has an `objects` section (see docs/orchestrator.md), a reference takes only `catalogue`,
`pick`, `quantity`, `with`, and `as`. It has no `object_attribute`: its picks join the case's objects of the type
named after the catalogue, at the case's start event and its arrival time, the time recorded for each of them.
That case attribute is a list, in the order the references are listed, or a plain ID if the `objects` section
declares the type `single`, and then the pick's `quantity`, if given, must be 1. `object_attribute`, `o2o`,
`reverse`, `link_events`, and `tag_along` are load errors there. Each reference draws into a slot of its own, which
no log column shows, so several references may pick from one catalogue, and `with` works as in a process without an
`objects` section, over each reference's own picks.

A catalogue's type keeps every ID in its list, in the order they came, repeats included, whether picked or
received in a message: a repeat is one unit more of the object, so two Kindles and an iPad give
`["Kindle", "Kindle", "iPad"]`. The object still joins the case once. A single catalogue type may get the same ID
again, but another one stops the run.

`as`, optional, also keeps a copy of a reference's own picks under a case attribute of that name, a log column, in
the same shape: a list, or a plain ID for a single type. It must be a non-empty string that names no object type,
and it needs a `pick`. It is for roles, such as an origin and a destination picked from one catalogue, or the
product added to the others. With these references, a case gets its products and, separately, the one added to
them:

```json
"references": [
  {"catalogue": "product", "pick": "uniform", "quantity": 2},
  {"catalogue": "product", "pick": "uniform", "as": "addition"}
]
```

## Pick

| Pick                        | Catalogue    | Each case gets                                                            |
|-----------------------------|--------------|---------------------------------------------------------------------------|
| `"uniform"`                 | list or pool | any object, all equally likely                                            |
| `{"weights": {id: w, ...}}` | list         | an object with chances in proportion to the weights                       |
| `"new"`                     | growing      | an object of its own, created for it                                      |
| `{"new_share": s}`          | growing      | a new object for share `s` of the cases; for the rest, one created so far |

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

**`"new"`**: every case creates its own object, 1 case ↔ 1 object.

| Order    | order-0    | order-1    | order-2    | order-3    | order-4    | order-5    |
|----------|------------|------------|------------|------------|------------|------------|
| customer | customer-1 | customer-2 | customer-3 | customer-4 | customer-5 | customer-6 |

**`{"new_share": 0.3}`**: 30% of the cases create a new object, the rest reuse one created so far,
uniformly. The first case always creates one. `new_share` is above 0 and at most 1; 1 is the same as
`"new"`.

| Order    | order-0          | order-1    | order-2          | order-3    | order-4    | order-5    |
|----------|------------------|------------|------------------|------------|------------|------------|
| customer | customer-1 (new) | customer-1 | customer-2 (new) | customer-2 | customer-2 | customer-1 |

Since reuse is uniform among the objects created so far, the earliest objects are candidates longest and
end up with the most cases.

Picks are drawn when the case is created, from a generator of their own, seeded from the seed, the process
and the attribute. The same seed therefore gives the same picks, and adding a pick doesn't change any of
the process's other draws. Engines stay black boxes: the orchestrator hands a pick to an engine when it
builds it, as one more case attribute, and joins the links from the case objects and log rows after the
run.

### Quantity

```json
{"object_attribute": "products", "catalogue": "product",
 "pick": {"weights": {"iPhone X": 433, "iPhone 8": 408, ...}}, "quantity": {"object_attribute": "items"}}
```

With `quantity`, a `"uniform"` or weights pick chooses that many objects when the case is created, and the
attribute holds them as a list, which the reference links entry by entry (see "A list of ids"). Each choice is
independent, by the same rule, so an object can come more than once, as `iPhone 8` does for `order-2` below. Picks
of the first 4 orders of Order Management's Sales with seed 1, with its 20 products and weights per product:

| Order   | items | products                                                                         |
|---------|-------|----------------------------------------------------------------------------------|
| order-0 | 5     | Kindle, iPad, iPhone 11 Pro, Echo, MacBook Pro                                   |
| order-1 | 3     | Fire Stick, Echo, iPhone 11                                                      |
| order-2 | 7     | iPhone 11, iPhone X, Echo Show 5, iPad, iPad Air, iPhone 8, iPhone 8             |
| order-3 | 1     | Echo                                                                             |

- `quantity` is a whole number of at least 0 (0 gives an empty list), or `{"object_attribute": ...}`: an attribute
  the process draws in its `object_attributes`, read when the case is created. A value it draws that isn't a
  whole number of at least 0 picks one object, with one warning.
- Without `quantity`, the pick chooses one object, a single value, as before.
- `quantity` needs a `pick`, and not `"new"` or `new_share`, which create objects rather than choose among them.
  With `with`, a list pick computes values over the objects it chose (see "With").
- The list is a column of the log, as JSON text, and messages and `copy` carry it like any other value.
  Choosing more objects draws more from the pick's own generator only, so the rest of the run stays the same.

### With

`with` gives the case values from the objects its reference picks, or the received ones: those its attribute
names when it gets its value without a pick (see "With for a received value" below). It maps the case's
attribute, on the left, to where the value comes from, on the right, in the shape of `copy` and `aggregate`
([messaging.md](messaging.md)):

- **a plain name copies** that attribute of the picked object, under the case's name for it:

  ```json
  {"object_attribute": "product", "catalogue": "product",
   "pick": "uniform", "with": {"weight": "weight", "price": "price"}}
  ```

  ```
  item item-0 picks "Fire Stick 4K"  ->  product = "Fire Stick 4K", weight = 0.28, price = 89.99
  ```

  With `"with": {"list_price": "price"}`, the case gets `list_price = 89.99` instead.

- **`{"sum" | "count" | "min" | "max": attribute}` computes** over the picked objects, as `aggregate` does over
  the messages a case claims. On a pick with `quantity` (see "Quantity"), an object picked twice counts twice:

  ```json
  {"object_attribute": "products", "catalogue": "product",
   "pick": {"weights": {...}}, "quantity": {"object_attribute": "items"}, "with": {"price": {"sum": "price"}}}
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

The values are case values like those drawn in `object_attributes` from then on: columns of the log, attributes
of the case's OCEL object if the process lists them in `ocel_attributes`, and usable in conditions, `copy`,
published messages and `aggregate`.

- `with` reads a list or a pool, whose objects and attributes exist from the start of the run, not a growing
  catalogue (a known limitation), and every object of the catalogue must have each attribute it names; a sum, a
  min or a max needs it as a number (on a pool: a continuous attribute, or a discrete one whose keys are numbers).
- On a pick with `quantity`, a plain name is a load error: say what to compute over the objects. On a single pick
  a function is allowed, over the one object: a sum is its value, a count is 1.
- `initial` is a number, negative too, and only next to a function: a plain copy has none.
- `with` draws nothing: adding it changes neither the picks nor any other draw.

#### With for a received value

A reference without `pick` may have `with` too. Its attribute gets its value some other way, and whenever it does,
the attributes of the catalogue object it names come along. The Warehouse, which reads the same product list as
Sales in its organization, can look up the weight and price of the product an `ItemOrdered` message names:

```json
"references": [{"object_attribute": "product", "catalogue": "product",
                "with": {"weight": "weight", "price": "price"}}]
```

| How the attribute gets its value             | When the `with` values follow                                     |
|----------------------------------------------|-------------------------------------------------------------------|
| copied from the message that starts the case | at once, when the case is created                                 |
| copied at a catch event later                | at the claim, written with that time in the OCEL output           |
| appended at a catch event (a list)           | at every claim, recomputed over the whole list, like `aggregate`  |
| drawn in `object_attributes`                 | when the case is created                                          |

- **A later value replaces the earlier one**: a substitute product copied at a later catch brings its own weight
  and price, at the new time, as `copy` does.
- **A list needs a function**, as a pick with `quantity` does: an attribute that consume entries append to takes
  `{"total_price": {"sum": "price"}}`, recomputed at every claim; a plain copy from it is a load error. Like an
  aggregate's starting value, the value over a list still empty when the case is created (a sum's or count's 0,
  or `initial`) stays out of the OCEL output until a message changes it.
- **An id not in the catalogue** leaves the `with` values unset, with one warning per reference (see "Errors and
  warnings"); the run goes on.
- **The values are those valid at that moment**: at the creation, or at the claim (see "Changes").
- **The attribute must hold catalogue ids**: copied, appended, drawn or picked. One that `aggregate` computes is a
  number over the messages, not an id, and a reference on it is a load error.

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
| `attribute` | yes                             | `"price"`                     | the attribute it changes, which every object it changes has (on a pool or a growing catalogue: one of its `attributes`) |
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
| a `with` for a received value    | when the case is created, or at the claim, for a value copied or appended at a catch        |
| a growing catalogue's new object | when it is created: its drawn value, with every change so far applied                       |
| the OCEL output                  | at the start of the run (a growing catalogue's object: at its creation) and at every change |

A value already given to a case stays: an order keeps the price it was placed at. In Order Management, whose
product prices rise by 3% every 60 days, an order of just a Kindle (79.99 at the start, plus the fee of 5.00)
costs 84.99 in May 2023, 87.39 in June and 97.73 in February 2024, and keeps that price to the end.

**In the OCEL output**, a changed attribute is written with its value at the start of the run, or at a
growing catalogue's object's creation, and again at every change after that, up to the end of the run, its last
event; changes at the same moment give one value. Order Management's Kindle, with seed 1:

```json
{"id": "Kindle", "type": "product",
 "attributes": [{"name": "weight", "value": 0.483, "time": "2023-04-03T06:00:00.000000Z"},
                {"name": "price", "value": 79.99, "time": "2023-04-03T06:00:00.000000Z"},
                {"name": "price", "value": 82.39, "time": "2023-06-02T06:00:00.000000Z"},
                {"name": "price", "value": 84.86, "time": "2023-08-01T06:00:00.000000Z"}, ...,
                {"name": "price", "value": 98.38, "time": "2024-05-27T06:00:00.000000Z"}]}
```

- A growing catalogue's objects change too, from their creation on. Its objects don't exist when the run
  starts, so a change on it can't name any in `objects`: without `objects`, it changes every object it creates.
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
          "object_type": "order",
          "qualifier": "order",
          "ocel_attributes": ["price"],
          "references": [
            {"object_attribute": "customer", "catalogue": "customer",
             "o2o": "places", "reverse": true, "link_events": ["place order", "confirm order"],
             "pick": "uniform"},
            {"object_attribute": "products", "catalogue": "product", "link_events": [],
             "pick": "uniform", "quantity": {"object_attribute": "items"},
             "with": {"price": {"sum": "price", "initial": 5.00}}}
          ]
        },
        {
          "name": "Warehouse",
          "bpmn_path": "warehouse.bpmn",
          "json_path": "warehouse.json",
          "object_type": "item",
          "qualifier": "item",
          "ocel_attributes": ["weight", "price"],
          "references": [
            {"object_attribute": "product", "catalogue": "product", "o2o": "is a", "tag_along": true,
             "with": {"weight": "weight", "price": "price"}}
          ]
        },
        {
          "name": "Packaging",
          "bpmn_path": "packaging.bpmn",
          "json_path": "packaging.json",
          "arrivals": 1450,
          "object_type": "package",
          "qualifier": "package",
          "ocel_attributes": ["weight"],
          "qualifier_by_activity": {
            "Create_Package": "creates",
            "Send_Package": "shipped package",
            "Resend_Package": "shipped package",
            "Failed_Delivery": "shipped package",
            "Package_Delivered": "shipped package"
          }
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

`sales.json` has no `customer` in its `object_attributes`: the reference picks it. Its `ItemOrdered` message
then carries it to the items, and `ItemPicked` to the packages. Sales's second reference picks the order's
`products`, as many as `items` says, and gives the order `price`: 5.00 plus their prices. `ItemOrdered` is published
once per product (`fan_out` over the list `products`), naming it as `product`. `warehouse.json` copies `product` from
the message, and the Warehouse's reference, without a pick, brings the product's `weight` and `price` into the item
(see "With for a received value"). `ItemPicked` carries the item's `weight` to the package. Both read the prices
valid when the order and its items are created, so every order costs 5.00 plus its items' prices at every point
of the run.

**What appears in the OCEL file** (excerpts of that run, 2,000 orders):

- **The 15 customers**, type `customer`, without attributes, and `objectTypes` lists
  `{"name": "customer", "attributes": []}`. Each is linked by `places` to its orders, 109 to 154 per
  customer, 2,000 in all:

  ```json
  {"id": "c3", "type": "customer",
   "attributes": [],
   "relationships": [{"objectId": "order-25", "qualifier": "places"},
                     {"objectId": "order-29", "qualifier": "places"}, ...]}
  ```

- **The orders** keep `customer` and `products` as attributes of their case, columns of the log, but not of
  their OCEL object: Sales's `ocel_attributes` list only `price`, so the order is linked to its customer instead,
  and reaches its products through its items. Its price is 5.00 plus its products' prices when it is placed:

  ```json
  {"id": "order-0", "type": "order",
   "attributes": [{"name": "price", "value": 4723.99, "time": "2023-04-03T06:00:00.000000Z"}],
   "relationships": [{"objectId": "item-0", "qualifier": "comprises"}, ...]}
  ```

  order-0's products are Kindle, iPad, iPhone 11 Pro, iPad and MacBook Pro: 5.00 + 79.99 + 495 + 1149 + 495 + 2500.

- **place order and confirm order** are linked to their order's customer, with the qualifier `customer`
  (4,000 links: 2,000 of each); **pay order** isn't, since it isn't in `link_events`:

  ```json
  {"id": "e1", "type": "place order", "time": "2023-04-03T06:00:00.000000Z",
   "relationships": [{"objectId": "order-0", "qualifier": "order"},
                     {"objectId": "item-0", "qualifier": "item"}, ...,
                     {"objectId": "c9", "qualifier": "customer"}]}
  {"id": "e7", "type": "confirm order", "time": "2023-04-03T09:08:41.126852Z",
   "relationships": [{"objectId": "order-0", "qualifier": "order"}, ...,
                     {"objectId": "c9", "qualifier": "customer"}]}
  {"id": "e106", "type": "pay order", "time": "2023-04-05T09:04:17.505695Z",
   "relationships": [{"objectId": "order-0", "qualifier": "order"}, ...]}
  ```

- **The 20 products**, type `product`, with `weight` and `price`, each written once, its `price` at the start of
  the run and at each of the seven rises before the run ends (see "Changes"). Each item **is a** product
  (`"o2o": "is a"`, from the item to the product), has `weight` and `price` as attributes (the Warehouse's
  `ocel_attributes`; `product` is linked rather than written), and every one of its events is linked to the
  product with the qualifier `product` (no `link_events`). With `tag_along`, so is every other event that
  links the item: place order, confirm order, payment reminder, pay order, create package, send
  package, failed delivery and package delivered. Sales's products reference links no events
  (`"link_events": []`), so the order's events link their products this way only, once each. Customers don't tag
  along: pay order links the order's items and their products, but no customer.

  ```json
  {"id": "item-0", "type": "item",
   "attributes": [{"name": "weight", "value": 0.483, "time": "2023-04-03T06:00:00.000000Z"},
                  {"name": "price", "value": 79.99, "time": "2023-04-03T06:00:00.000000Z"}],
   "relationships": [{"objectId": "Kindle", "qualifier": "is a"}]}
  {"id": "e6", "type": "pick item", "time": "2023-04-03T09:08:32.152135Z",
   "relationships": [{"objectId": "item-0", "qualifier": "item"},
                     {"objectId": "Kindle", "qualifier": "product"}]}
  ```

Items and packages carry `customer` too, but only as a case attribute: the Warehouse and Packaging have no
reference on it, though they could, since the customers are Shop's. To have every order come from a new customer
instead, replace the list with `"customer": {"attributes": [...]}` and the pick with `"new"`.

## Errors and warnings

**Load errors.** A configuration is checked when it is built (`SimulationConfig(...)` or
`SimulationConfig.from_json`). These errors stop reading the file at once, prefixed by its path:

| Message                                                                                                                            | Cause                                                 |
|------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------|
| `organizations[0].catalogues.customer[0]: 'id' must be a non-empty string`                                                         | a list object without an `id`, or an empty one        |
| `organizations[0].processes[0].references[0] is missing ['object_attribute']`                                                      | a reference without `object_attribute` or `catalogue` |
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
problems separated by `; `. A growing catalogue with only a `"uniform"` pick, for example, breaks two rules:

```
Invalid catalogue: growing catalogue 'customer' needs exactly one reference that creates its objects ("new" or new_share), got 0; organizations[0].processes[0].references[0] picks from growing catalogue 'customer', which only takes "new" or {"new_share": ...}
```

The messages, by the key they are about:

| Key                          | Message                                                                                                                                                                                                                                                        |
|------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `id`                         | `catalogue ids are repeated: ['x']` (ids are unique across all catalogues)                                                                                                                                                                                     |
| `id`                         | `catalogue ids look like object ids (<object type>-<number>): ['order-1']`                                                                                                                                                                                     |
| catalogue name               | `catalogue 'order' is the object type of process Sales`                                                                                                                                                                                                        |
| `size`                       | `catalogue 'customer': size must be a whole number of at least 1, got 0`                                                                                                                                                                                       |
| `attributes` (pool, growing) | `catalogue 'customer': attributes[0]: InvalidCaseAttributeException: Case attribute segment: probabilities' sum should be equal to 1` (Prosimos's own message)                                                                                                 |
| growing catalogue            | `catalogue ids look like the ids growing catalogue 'customer' creates (customer-<number>): ['customer-2']`                                                                                                                                                     |
| growing catalogue            | `growing catalogue 'customer' needs exactly one reference that creates its objects ("new" or new_share), got 0                                                                                                                                                 |
| growing catalogue            | `growing catalogue 'customer' has more than one reference that creates its objects ("new" or new_share): organizations[0].processes[0].references[0], organizations[0].processes[2].references[0]; one creates them, the others learn their ids from messages` |
| `catalogue`                  | `organizations[0].processes[0].references[0] names unknown catalogue 'clients'`                                                                                                                                                                                |
| `catalogue`                  | `organizations[1].processes[0].references[0] names catalogue 'product' of organization Shop; a reference names a catalogue of its own organization`                                                                                                            |
| `catalogue_access`           | `organizations[0].processes[1].references[0]: Warehouse can't use catalogue 'customer': Shop allows only Sales, Billing`                                                                                                                                       |
| `catalogue_access`           | `organizations[0].catalogue_access names unknown catalogue 'clients'`                                                                                                                                                                                          |
| `catalogue_access`           | `organizations[0].catalogue_access.customer must be a list of process names, got 'Sales'`                                                                                                                                                                      |
| `catalogue_access`           | `organizations[0].catalogue_access.customer is empty; leave catalogue 'customer' out to open it to every process`                                                                                                                                              |
| `catalogue_access`           | `organizations[0].catalogue_access.customer names ['Billing'], which are no processes of organization Shop`                                                                                                                                                    |
| catalogue name               | `catalogue 'customer' is declared by more than one organization: Shop, Partner`                                                                                                                                                                                |
| `link_events`                | `organizations[0].processes[0].references[0] link_events names ['confrim order'], which are no tasks or message events of process Sales`                                                                                                                       |
| `link_events`                | `organizations[0].processes[0].references[0] link_events names place order, which writes no event: its entry has no qualifier`                                                                                                                                 |
| `pick`                       | `organizations[0].processes[0].references[0] pick must be "uniform", {"weights": {id: weight, ...}}, "new" or {"new_share": share}`                                                                                                                            |
| `pick`                       | `organizations[0].processes[0].references[0] picks customer, which process Sales also draws in its object_attributes`                                                                                                                                          |
| `pick`                       | `organizations[0].processes[1].references[0] picks customer, which process Warehouse also copies from a message (consume entries at ['Start_Item'])`                                                                                                           |
| `pick`                       | `organizations[0].processes[2].references[0] picks item_ids, which process Packaging also appends to from a message (consume entries at ['Catch_Items'])`                                                                                                      |
| `pick`                       | `more than one reference picks customer of process Sales`                                                                                                                                                                                                      |
| `quantity`                   | `organizations[0].processes[0].references[1] has quantity but no pick; quantity says how many objects the pick chooses`                                                                                                                                        |
| `quantity`                   | `organizations[0].processes[0].references[1] quantity must be a whole number of at least 0 or {"object_attribute": <object attribute>}, got -1`                                                                                                                |
| `quantity`                   | `organizations[0].processes[0].references[1] quantity reads 'lines', which process Sales doesn't draw in its object_attributes; the quantity is read when the case is created`                                                                                 |
| `quantity`                   | `organizations[0].processes[0].references[1] has quantity with "new" or new_share; quantity works with "uniform" or weights, which choose among the objects there are`                                                                                         |
| `weights`                    | `organizations[0].processes[0].references[0] weights name ['c99'], which are no ids of catalogue 'customer'`                                                                                                                                                   |
| `weights`                    | `organizations[0].processes[0].references[0] weights must be numbers of at least 0, not all 0, got {'c1': 0, 'c2': 0}`                                                                                                                                         |
| `weights`                    | `organizations[0].processes[0].references[0] has weights on pool 'customer'; a pool can only be picked from uniformly`                                                                                                                                         |
| `"new"`, `new_share`         | `organizations[0].processes[0].references[0] picks "new" or new_share from catalogue 'customer', which is no growing catalogue`                                                                                                                                |
| `"new"`, `new_share`         | `organizations[0].processes[0].references[0] picks from growing catalogue 'customer', which only takes "new" or {"new_share": ...}`                                                                                                                            |
| `new_share`                  | `organizations[0].processes[0].references[0] new_share must be a number above 0 and at most 1, got 1.5`                                                                                                                                                        |
| `with`                       | `organizations[0].processes[1].references[0] with must map attribute names to an attribute of the picked object or to one function of one, {"sum" \| "count" \| "min" \| "max": <attribute>}, got ['weight', 'price']`                                         |
| `with`                       | `organizations[0].processes[0].references[1] copies ['price'] on a pick with quantity; a list pick needs a function over the picked objects, e.g. {"sum": "price"}`                                                                                            |
| `with`                       | `organizations[0].processes[2].references[0] copies ['price'] from item_ids, a list process Packaging appends to from messages; a list needs a function over its objects, e.g. {"sum": "price"}, recomputed at every claim`                                    |
| `object_attribute`           | `organizations[0].processes[2].references[0] weight is computed by aggregate; a reference needs an attribute holding catalogue ids (copy, append, drawn or picked)`                                                                                            |
| `with`                       | `organizations[0].processes[0].references[1] with sums, or takes the min or max of, ['price'], which not every object of catalogue 'product' has as a number`                                                                                                  |
| `with`                       | `organizations[0].processes[0].references[1] with 'price' initial must be a number, got '5'`                                                                                                                                                                   |
| `with`                       | `organizations[0].processes[0].references[1] with 'price' has initial but no function; initial is the first value a sum, count, min or max works over, and a plain copy has none`                                                                              |
| `with`                       | `organizations[0].processes[1].references[0] has with on growing catalogue 'product'; with doesn't read a growing catalogue yet, a known limitation`                                                                                                           |
| `with`                       | `organizations[0].processes[1].references[0] with names ['volume'], which not every object of catalogue 'product' has`                                                                                                                                         |
| `with`                       | `organizations[0].processes[1].references[0] brings price, which process Warehouse also draws in its object_attributes`                                                                                                                                        |
| `with`                       | `organizations[0].processes[1].references[0] brings customer, which process Warehouse also copies from a message (consume entries at ['Start_Item'])`                                                                                                          |
| `with`                       | `organizations[0].processes[1].references[0] brings product, which process Warehouse also picks`                                                                                                                                                               |
| `with`                       | `organizations[0].processes[1].references[0] brings weight, which another with also brings to process Warehouse`                                                                                                                                               |
| `catalogue_changes`          | `organizations[0].catalogue_changes[0] changes unknown catalogue 'products'`                                                                                                                                                                                   |
| `catalogue_changes`          | `organizations[0].catalogue_changes[0] changes catalogue 'product' of organization Partner; an organization changes its own catalogues`                                                                                                                        |
| `catalogue_changes`          | `organizations[0].catalogue_changes[0] changes 'colour', which objects ['iPhone X', ...] of catalogue 'product' don't have`                                                                                                                                    |
| `catalogue_changes`          | `organizations[0].catalogue_changes[0] changes 'colour', which catalogue 'customer' doesn't draw in its attributes` (a pool or a growing catalogue)                                                                                                            |
| `catalogue_changes`          | `organizations[0].catalogue_changes[0] multiply needs a number, and 'name' of objects ['b'] of catalogue 'product' isn't one`                                                                                                                                  |
| `catalogue_changes`          | `organizations[0].catalogue_changes[0] multiply needs a number, and catalogue 'customer' doesn't always draw 'segment' as one` (a pool or a growing catalogue)                                                                                                 |
| `catalogue_changes`          | `organizations[0].catalogue_changes[0] names objects ['Walkman'], which are no ids of catalogue 'product'`                                                                                                                                                     |
| `catalogue_changes`          | `organizations[0].catalogue_changes[0] names objects ['customer-1'] of growing catalogue 'customer', which has none when the run starts; without objects, the change applies to every object it creates`                                                       |
| `with`                       | `organizations[0].processes[1].references[0] brings object_id, which is reserved for the object's own id`                                                                                                                                                      |

`link_events` is not checked for extra engines, which have no BPMN model.

**Warnings.** Three kinds, during the run, in the run report's warnings. A value not in the catalogue, once per
attribute and value:

```
object attribute customer has the value 'c99', which is not in catalogue customer; no OCEL link is written for it
```

A value is compared with the ids as text, so the number `7` matches the id `"7"`. The value keeps no link,
but everything else about the case is written as usual. And a quantity read from an attribute that isn't a whole
number of at least 0, once per pick; the pick then chooses one object:

```
items is 2.5, no whole number of at least 0; the pick of products picks one
```

And a value received by a reference without `pick` that names no object of its catalogue, once per reference;
its `with` values stay unset and the run goes on:

```
object attribute product has the value 'Walkman', which is not in catalogue product; 'with' leaves weight, price unset
```

**Outside the configuration.** A process JSON whose messages publish a picked attribute fails on its own,
when Prosimos reads its messages: `... 'customer' not declared as an object, global or event attribute`. Run
it through its configuration, where the pick declares the attribute.

## Limitations

- **One creator per growing catalogue.** In an organization, only one reference creates a growing catalogue's
  objects, so a process can't create them through two attributes (e.g. the buyer and the recipient of an order),
  and its organization's other processes learn the ids from messages. Organizations never share a catalogue:
  what one knows reaches another in messages.
- **The organization isn't written in the OCEL output** yet: catalogue objects and the processes' objects don't
  say whose they are.
- **`with` doesn't read a growing catalogue** yet, picked or received: its objects are created during the run.
- **Changes come only from the clock.** Changes caused by what processes do (picking an item lowers its stock)
  and random changes are future work.
