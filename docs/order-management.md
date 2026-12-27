# Order Management example

An example with orders, items and packages, to show the multi-process features working together on a
realistic model: three processes, seven people on one calendar, and two catalogues, for its customers and
products, whose prices rise during the run. The models are in `testing_scripts/assets/order_management/`; the tests are in
`testing_scripts/multiprocess/examples/test_order_management.py`.

It uses most messaging features ([messaging.md](messaging.md)): one message per object with `fan_out`, processes
started by messages, `copy`, messages that name objects and carry their values, and `collect` with `same`; the
`objects` section of each process ([orchestrator.md](orchestrator.md), "Objects") for the objects it creates,
receives and picks, and the links between them; and the catalogue ([catalogue.md](catalogue.md)) for its customers
and products, with a change of their prices on the clock.

## The processes

![Process models of the Order Management example](order-management-processes.svg)

```
Sales                arrivals: around the clock, about one every 4.8 h, 2,000 orders
                     picks a customer (from c1..c15) and products (uniformly from the 20, one per item, item_count
                     of them, drawn 1..16); price: 5.00 + their prices when it is placed
                     throw place order: creates the order (its price copied), then ProductOrdered x products
                        (order, customer, product)
                     -> confirm order (sales clerk)
                     -> XOR: 80% timer: customer pays (about 3 days) -> pay order (sales clerk) -> end
                           | 20% timer 20 days -> payment reminder (sales clerk) -> back to the XOR
Warehouse            start ProductOrdered: receives the product and the order, copies customer, creates the item
                        (its product copied, with the product's weight and price)
                     -> XOR: 20% item out of stock -> reorder item -> timer: item restocked | 80% straight on
                     -> pick item (warehouse worker)
                     -> message end ItemPicked{item, customer}, with the item's weight
Packaging            arrivals: weekdays 9:00-17:00, about one packing round every 2 h, 1,450 rounds
                     -> catch items received: ItemPicked, the oldest waiting one and every other of its customer
                        (collect "all", same customer); copy customer, receives the items with their weights
                     -> create package (packer): creates the package, its weight the sum of its items'
                     -> send package (courier, the trip)
                     -> XOR: 80% package delivered -> end | 20% failed delivery -> send package again
                        -> XOR: 70% package delivered -> end | 30% failed delivery again
```

The customer is picked for the order and travels with the messages: order → `ProductOrdered` → item →
`ItemPicked` → package. So are the products: the order chooses them, one per item, and gets its price from
them; each `ProductOrdered` names one, and the item looks up its weight and price in the same catalogue. A packing
round starts in the packer's hours, takes the oldest waiting item and then all of that customer's waiting items,
and creates the package. If no item is waiting, the round waits for the next one, and takes it with the others of
its customer offered at that moment. How long an item waits for its package therefore depends on how often rounds
come, not on a drawn package size.

Rounds keep coming after the last item, and would wait forever, so their number is limited: 1,450 rounds last
until a week after the last item is picked (with seed 1 the orders end on 2024-05-08, the last item is picked on
2024-05-14 and the last round starts on 2024-05-20), so every item is packed. The rounds left over wait for an
item until the run ends: the run report lists them as stalled (30 with seed 1).

## Who talks to whom

Every arrow goes through the orchestrator; processes never address each other. Each process is its own
consumer group, so every message goes to the one process that subscribes to its type.

```mermaid
flowchart LR
    Sales([Sales<br/>one case per order])
    Warehouse([Warehouse<br/>one case per item])
    Packaging([Packaging<br/>one case per packing round])

    Sales -->|"ProductOrdered<br/>(one per item: fan_out)"| Warehouse
    Warehouse -->|"ItemPicked<br/>(a packing round takes all of one customer's)"| Packaging
```

## Messages

| Process       | Publishes                                                                                                           | Consumes                                                                                                                                                  |
|---------------|---------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Sales**     | `ProductOrdered{order, customer, product}`, `fan_out` over the list `product`, each carrying its entry as `product` | nothing                                                                                                                                                   |
| **Warehouse** | `ItemPicked{item, customer}`, at its message end event, with the item's `weight` in its objects part                | `ProductOrdered` at its start event; receives `product` and `order` (`objects`) and copies `customer`                                                     |
| **Packaging** | nothing                                                                                                             | `ItemPicked` at "items received": `"collect": "all"` with `"same": ["customer"]`, copying `customer` and receiving the `item`s, each keeping its `weight` |

## Objects and activities

| In the OCEL output             | Process          | BPMN element                              | Feature                                                                                                                                                        |
|--------------------------------|------------------|-------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------|
| object type **order**          | Sales            | created at `Throw_ItemOrdered`            | one per Sales case; `price` copied from the case: 5.00 + its products' prices when it is placed; its customer **places** it                                    |
| object type **item**           | Warehouse        | created at `Start_Item`                   | one per Warehouse case, started by a `ProductOrdered`; its `product` copied, with that product's `weight` and `price`; **is a** product, **part of** its order |
| object type **package**        | Packaging        | created at `Create_Package`               | one per packing round that took items; `weight` the sum of its items'; **contains** its items                                                                  |
| object type **customer**       | Sales            | catalogue `customer`                      | 15 in the catalogue; picked for the order; copied to items and packages as a plain value; what a package's items share                                         |
| object type **product**        | Sales, Warehouse | catalogue `product`                       | 20 in the catalogue; picked by the order, one per item, uniformly; received by the item; its price rises 3% every 60 days                                      |
| activity **place order**       | Sales            | throw event `Throw_ItemOrdered`           | when the order arrives: creates the order and publishes `ProductOrdered`, one per item; an event of the OCEL file, not a task of the CSV log                   |
| activity **confirm order**     | Sales            | task `Confirm_Order`                      | the sales clerk                                                                                                                                                |
| activity **payment reminder**  | Sales            | task `Payment_Reminder`                   | the 20% branch of an XOR, after a 20-day timer, then back to the XOR                                                                                           |
| activity **pay order**         | Sales            | task `Pay_Order`                          | the 80% branch of that XOR, after the timer `Customer_Pays`: the clerk records the payment                                                                     |
| activity **item ordered**      | Warehouse        | start event `Start_Item`                  | takes a `ProductOrdered` and creates the item; an event of the OCEL file, not a task of the CSV log                                                            |
| activity **item out of stock** | Warehouse        | task `Item_Out_Of_Stock`                  | the 20% branch of an XOR                                                                                                                                       |
| activity **reorder item**      | Warehouse        | task `Reorder_Item`                       | after item out of stock, then the timer `Item_Restocked`: the supplier's delay                                                                                 |
| activity **pick item**         | Warehouse        | task `Pick_Item`                          | a warehouse worker                                                                                                                                             |
| activity **item picked**       | Warehouse        | message end event `End_Picked`            | publishes `ItemPicked`; an event of the OCEL file, not a task of the CSV log                                                                                   |
| activity **items received**    | Packaging        | catch event `Catch_Items`                 | the packing round takes its items' `ItemPicked`; an event of the OCEL file, not a task of the CSV log                                                          |
| activity **create package**    | Packaging        | task `Create_Package`                     | the packer, after the packing round has taken its items: creates the package                                                                                   |
| activity **send package**      | Packaging        | tasks `Send_Package` and `Resend_Package` | a courier's trip: the first one, and one after each failed delivery                                                                                            |
| activity **failed delivery**   | Packaging        | task `Failed_Delivery`                    | recorded by `System`: the 20% branch after the first trip, then the 30% branch after each later one                                                            |
| activity **package delivered** | Packaging        | task `Package_Delivered`                  | recorded by `System`: the other branches, 80% after the first trip, 70% after a later one                                                                      |

## Staff, calendars and durations

Seven people do the work, on one calendar, Monday to Friday 9:00-17:00 (UTC). Durations are work time, in that
calendar, and uniform in their ranges; waiting comes from the queues, the calendar and the timers.

| Team             | People | Tasks                                      | Busy (seed 1) |
|------------------|--------|--------------------------------------------|---------------|
| Sales clerk      | 1      | confirm order, payment reminder, pay order | 21%           |
| Warehouse worker | 2      | item out of stock, reorder item, pick item | 24%           |
| Packer           | 1      | create package                             | 15%           |
| Courier          | 3      | send package                               | 64%           |

| Task                               | Work time | Who              |
|------------------------------------|-----------|------------------|
| confirm order                      | 5-15 min  | sales clerk      |
| payment reminder                   | 2-5 min   | sales clerk      |
| pay order (recording the payment)  | 2-5 min   | sales clerk      |
| item out of stock                  | 1-3 min   | warehouse worker |
| reorder item                       | 5-10 min  | warehouse worker |
| pick item                          | 3-10 min  | warehouse worker |
| create package                     | 10-20 min | packer           |
| send package (the trip)            | 1-4 h     | courier          |
| failed delivery, package delivered | none      | `System`         |

The instant tasks are recorded by a `System` resource on a calendar of its own, around the clock, so they happen
when they are due: a delivery is recorded when the trip ends. `System` isn't staff: it does nothing that takes
time. Placing an order is not a task: it is the throw event place order, at the order's arrival.

The timers run on the clock:

- **Customer pays:** exponential, mean 3 days, at most 20: how long the customer takes to pay, before the
  clerk records it. In the 80% branch the customer pays before a reminder would be due, so its maximum is the
  reminder's 20 days.
- **Reminder due:** 20 days, after the confirmation or the previous reminder.
- **Item restocked:** uniform, 3 to 7 days: the supplier's delay after a reorder.

Orders arrive around the clock, with exponential gaps of 4.8 h on average, about 35 a week, so 2,000 orders
take about 57 weeks. Packing rounds start in the packer's hours, with exponential gaps of 2 h on average; a round
that would start outside them starts when they open, so about 24 come a week.

With seed 1 the run has about 35 orders, 135 items, 27 restocks, 25 packages and 31 trips a week. The busy
shares above are the work time in the calendar over the people's hours, from the first to the last order. The
full 2,000-order run takes about 12 seconds (Apple M4 Pro).

## Running it

```
poetry run prosimos start-orchestration --config testing_scripts/assets/order_management/simulation.json \
    --log_out_path order_management_log.csv --ocel_out_path order_management_log.json
```

Each process declares the objects it deals with in an `objects` section of its JSON file
([orchestrator.md](orchestrator.md), "Objects"): the types it creates (`created_by`), receives (a consume entry's
`objects`) or picks (a reference), named in the singular, one kind of thing each. Sales creates the `order`,
the Warehouse the `item` and Packaging the `package`, and the catalogue gives `customer` and `product`. Created
objects get ids such as `Sales-order-a27eb256`. A case holds an object from the event at which it was created,
received or picked, and every event of the case from then on links it, with the type's name as the qualifier,
unless the type says otherwise. Message events are written too, so each throw, catch, start or end event that sends or
takes messages appears in the OCEL file:

| Event                                               | Linked to                                                    |
|-----------------------------------------------------|--------------------------------------------------------------|
| place order, one per order                          | the order it creates (`order`) and its customer (`customer`) |
| confirm order                                       | its order and its customer                                   |
| payment reminder, pay order                         | its order                                                    |
| every event of an item, item ordered to item picked | its item (`item`) and its product (`product`); not its order |
| items received, one per moment it took items        | the items whose ItemPicked it took then (`item`)             |
| create package                                      | its items; its completion also its package (`creates`)       |
| send package, failed delivery, package delivered    | its package (`shipped package`) and its items                |

The types' settings give these links: the customer's `"link_events": ["Throw_ItemOrdered", "Confirm_Order"]`
limits its links to place order and confirm order, the products' `"link_events": []` keeps them off Sales's
events, the order's `"link_events": []` in the Warehouse keeps it off the item's events, and the package's
`"qualifier": {"default": "shipped package", "by_activity": {"Create_Package": "creates"}}` names its links. A
packing round holds no products, so Packaging's events link none, and items received comes before the package
exists, so it links only the items.

Objects are linked to each other when one joins a case (`o2o`): each customer **places** its orders
(`"o2o": {"customer": {"qualifier": "places", "reverse": true}}` on the order), each item is **part of** its order
and **is a** product (`"o2o": {"product": {"qualifier": "is a"}, "order": {"qualifier": "part of"}}` on the item),
and each package **contains** its items (`"o2o": {"item": {"qualifier": "contains"}}` on the package).

The three processes form one organization, Shop, whose two catalogues they share. Shop's catalogues, their
changes, and its processes are in its own file, `shop.json`, which `simulation.json` names next to the seed and the
start time. Customers have no events of
their own, so they come from a catalogue: 15 customers, c1 to c15, without attributes. Outside Shop, in the log,
the messages, and the OCEL file, their ids carry the organization and the catalogue, `Shop-customer-c1` to
`Shop-customer-c15`, and the products' ids likewise, e.g. `Shop-product-Kindle` ([catalogue.md](catalogue.md),
"Ids outside the organization"). A reference of Sales picks
the customer when an order is created (`{"catalogue": "customer", "pick": "uniform"}`; `sales.json` doesn't draw
it). Since `ProductOrdered` carries the picked `customer`, `sales.json` only runs inside this configuration, not on
its own. Products come from Shop's other catalogue: 20, each with its `weight` and `price`. A second reference of
Sales picks the order's products, one per item (`"quantity": {"case_attribute": "item_count"}`), uniformly, and
prices the order with `"with": {"price": {"sum": "price", "initial": 5.00}}`: 5.00 plus its products' prices,
which the order copies when place order creates it. `ProductOrdered` is published once per product (`fan_out`
over the list `product`, each message carrying its entry as `product`), with the `order` place order created. The
Warehouse receives the product and the order, and creates the item with
`"product": {"copy": "product", "catalogue": "product", "with": {"weight": "weight", "price": "price"}}`, which
gives the item its product's id, weight and price when it is created. `ItemPicked` carries the item with its
`weight` (`"object_attributes": {"item": ["weight"]}`), Packaging receives each item with that weight, and the
package's weight is `{"sum": "weight", "of": "item"}`. Every order therefore costs 5.00 plus its items' prices.

Prices rise. Shop's `catalogue_changes` raise every product's price by 3% every 60 days from the start of the run,
rounded to cents ([catalogue.md](catalogue.md), "Changes"):

```json
"catalogue_changes": [
  {"catalogue": "product", "attribute": "price", "every": {"days": 60}, "multiply": 1.03, "round": 2}
]
```

With seed 1, six rises come while orders are placed (2023-06-02 to 2024-03-28) and a seventh, on 2024-05-27,
before the run's last event. An order reads its products' prices when it is placed and its items read theirs when
they are created, at the same moment, so every order costs 5.00 plus its items' prices at every point of the run,
and keeps the price it was placed at. Orders of the same products placed months apart cost differently: an order
of just a Kindle costs 84.99 in May 2023 and 97.73 in early March 2024. The OCEL file writes each product's price at
the start of the run and again at every rise, its price history; an order's and an item's price are written once,
when they are created.

The objects write their own attributes: an order's `price`, an item's `product`, `weight` and `price`, and a
package's `weight`. The case attributes (`item_count` and `price` in Sales, `customer` in the Warehouse and
Packaging) stay in the CSV log only. A packing round takes all its items at the same moment, so its package gets
one weight, the sum of its items'. A packing round that never took an item has no package, and its round has no
events; the run report still lists it as stalled.
