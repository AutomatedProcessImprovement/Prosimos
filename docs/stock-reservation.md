# Stock Reservation example

An example of quotes: Sales asks for the products of each order, and the orchestrator promises them, from items the
two warehouses have on the shelf or are making, within the order's own patience, or declines. The warehouses hold
the items they promised and ship each order's portion as one message. The models are in
`testing_scripts/assets/stock_reservation/`, with the configuration, `simulation.json`, and Shop's file,
`shop.json`, which holds its product catalogue and its three processes; the test of the base run is
`testing_scripts/multiprocess/examples/test_stock_reservation.py`, and the scenarios and variants, each a few settings
changed, are in `test_stock_reservation_scenarios.py` and `test_stock_reservation_variants.py` next to it.

The other examples are the [Order Routing example](order-routing.md), with orders, invoices and shipments, and the
[Order Management example](order-management.md), with orders, items and packages.

## The processes

![Process models of the Stock Reservation example](stock-reservation-processes.svg)

```
Sales                arrivals: about one every 2 h, around the clock, 20 orders
                     case attributes: item_count (1, 2 or 3), patience (1 to 5 days)
                     picks products (from the catalogue, one per item: iPhone 2 : iPad 2 : MacBook 1, kept as the
                     list products) and an addition (one MacBook, kept as the list addition)
                     Place order (clerk, 10 min): creates the order
                     -> throw Quote asked: ItemQuote{order}, a line per product, within patience days
                     -> race: Quote accepted (copy portions)
                            | Quote declined -> Tell the customer (clerk, 5 min) -> end
                     -> XOR: 90% straight on | 10% Add a MacBook (clerk, 5 min; products = products + addition)
                            -> throw Change asked: QuoteModified{order}
                            -> race: Change accepted (copy portions) | Change declined
                     -> race: Shipments received (collect as many Shipments as portions, receiving their items)
                              -> Close order (clerk, 5 min) -> end
                            | timer 7 days: Gave up -> throw Order canceled: QuoteCanceled{order} -> end
TartuWarehouse       arrivals: one every 2 h, 30 items; product picked when the case starts
                     (iPhone 3 : iPad 2 : MacBook 1)
                     Make item (maker, 1 h): creates the item, which is a product
                     -> XOR: 10% Scrap item (picker, 10 min) -> end
                           | 90% catch On the shelf: a line of an ItemQuote for its product (receives the order,
                             copy portion_size) -> Pick item (picker, 15 min)
                             -> throw Shipment sent: Shipment{order, item}, fan_in by portion_size -> end
TallinnWarehouse     the same model, one item every 3 h, 20 items (iPhone 1 : iPad 2 : MacBook 2)
```

Sales has two clerks; each warehouse has one maker and two pickers. Everyone works around the clock, and every
duration is fixed. The two warehouses share one model, `warehouse.bpmn`; their JSON files differ only in how often
an item arrives. With seed 1, Tallinn finishes its last item at 19:00 on day 3 and Tartu at
20:00, about 33 hours after the last order.

## Who talks to whom

Every arrow goes through the orchestrator; processes never address each other. The two warehouses form the
consumer group Warehouses, which answers Sales's quotes.

```mermaid
flowchart LR
    Sales([Sales<br/>one case per order])
    Orchestrator{{orchestrator}}

    subgraph WH["group Warehouses"]
        direction TB
        Tartu([TartuWarehouse<br/>one case per item])
        Tallinn([TallinnWarehouse<br/>one case per item])
    end

    Sales -->|"ItemQuote, QuoteModified,<br/>QuoteCanceled"| Orchestrator
    Orchestrator -->|"QuoteAccepted{ready_by, portions}<br/>or QuoteDeclined{earliest}"| Sales
    Orchestrator -->|"the lines it reserved"| WH
    WH -->|"Shipment{order, item}<br/>(one per portion)"| Sales
```

## How a quote is answered

When Sales asks a quote, the orchestrator asks both warehouses when each could have each line ready: an item of
the line's product, on the shelf now, being made, or still to be made, not promised yet. Prosimos plans every
case's arrival, and draws its attributes, when the run starts, so a warehouse knows each item it will make and its
product from then on. An item that may still be scrapped counts by its chance, 90%, until it is inspected, though
Prosimos draws the outcome when Make item starts. Each line takes the soonest such item across both warehouses, so
an order's lines may be split over both. If every line can be ready within the order's patience, the quote is
accepted: each line is reserved at its warehouse, and the reply carries `ready_by`, when the last line will be ready,
and `portions`, how many warehouses have a part of the order. Otherwise it is declined, with `earliest`, when every
line could be ready, or `None` for that value when some line has no item left to promise.

A warehouse holds the items it promised: an item that reaches the shelf takes the oldest open line of its product,
and waits until every line of its order's portion there is taken. Then the portion's items move on together, each
with `portion_size`, the number of items in the portion, and `fan_in` sends them as one Shipment. Sales collects as
many Shipments as it has portions.

A change (Add a MacBook) is a QuoteModified: accepted, the lines already reserved keep their place and the new ones
are added, with a new `ready_by`; declined, the order keeps what it had. Once a portion has moved on, the quote is
locked, and a change is declined. An order that gives up after 7 days cancels its quote, which frees its lines
unless a portion has already moved on: then the cancel is too late, and what is left still ships. An order that
ends without canceling, after delivery or after a decline, cancels its quote automatically; by then nothing is left
to free.

## The base run

With seed 1, 14 of the 20 orders are accepted and 6 declined; of the two changes, one is accepted and one declined.
The run tells these stories, and the first seed that tells the last one, seed 2, tells it; the test checks them with
their times. Orders are named after the Sales case that created them, items after the warehouse case that made them:

| Story                             | Seed | Order    | What happens                                                                                                                                                                                                                                                             |
|-----------------------------------|------|----------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| a quote split over two warehouses | 1    | Sales-1  | asks two iPads and a MacBook at 09:26; accepted at once, ready by 22:00, in 2 portions: Tartu ships an iPad at 14:15, Tallinn the other iPad and the MacBook in one Shipment at 16:15; Sales closes the order at 16:20                                                   |
| declined with an earliest         | 1    | Sales-8  | patient for 1 day, asks two iPhones and an iPad at 01:36 on day 2; they could be ready at 08:00 the next day, past its limit: declined, and the customer is told                                                                                                         |
| declined without an earliest      | 1    | Sales-15 | and Sales-16 to Sales-19: every item of one of their products that the warehouses will make is promised already                                                                                                                                                          |
| a change accepted                 | 1    | Sales-6  | asks an iPhone at 15:17, ready by 04:00 on day 3; adds a MacBook, accepted for the same time; the MacBook, on the shelf from 04:00 on day 2, takes the added line and waits for the iPhone, done at 02:00 on day 3; both ship at 02:15                                   |
| a change declined                 | 1    | Sales-9  | its iPad is on the shelf when it asks, so it moves on at once; the MacBook it adds 5 minutes later is declined, since the quote is locked, and the iPad ships                                                                                                            |
| an order that gives up, too late  | 2    | Sales-17 | accepted for two iPhones and an iPad, ready by 19:00 on day 3, split: Tartu's iPhones move on at 06:00; Tallinn's iPad for 16:00 is scrapped, so the one done at 19:00 takes Sales-16's older line, and Tallinn makes no other; after 7 days the order cancels, too late |

With seed 1 every promise is kept, and 14 items, one made before the last order, are still on the shelves when the run
ends. With seed 2, Sales-16's Tallinn portion ships 3 hours late, and Sales-17's is undelivered, overdue by 6 days
and 5 hours when the run ends with the order's give-up.

## Running it

```
poetry run prosimos start-orchestration --config testing_scripts/assets/stock_reservation/simulation.json \
    --log_out_path stock_reservation_log.csv --ocel_out_path stock_reservation_log.json \
    --report_out_path stock_reservation_report.json
```

The run report counts the quotes' outcomes (`quotes`) and the broken promises (`broken_promises`), next to the
messages and the stalled cases ([orchestrator.md](orchestrator.md), "Output").

Each process declares its objects in the `objects` section of its JSON file ([orchestrator.md](orchestrator.md),
"Objects"). Sales creates the `order` at Place order and picks the `product`s, and the warehouses create each
`item` at Make item and pick its `product`. The quote's `"request": "order"` names the order the quote is for, and
its messages carry the order's id. A warehouse case receives the order whose line its item took (On the shelf,
`"objects": ["order"]`), and Sales receives the items of each Shipment (Shipments received, `"objects": ["item"]`).
Created objects get ids such as `Sales-order-a27eb256`, the same in the messages, the run report and the OCEL
file.

A case holds an object from the event at which it was created, received or picked, and every event of the case
from then on links it, subject to `link_events`. Each message throw, catch, start or end event that sends or
takes messages is written once per case, element and moment ([orchestrator.md](orchestrator.md), "Output"):

| Event                                                                                                                 | Linked to                                                                     |
|-----------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------|
| Place order, Quote asked, the replies, Tell the customer, Order declined, Add a MacBook, Change asked, Order canceled | its order (`order`); the order's products link no event (`"link_events": []`) |
| Shipments received, one per moment it took Shipments                                                                  | its order and every item it received so far (`received shipment`)             |
| Close order, Order delivered                                                                                          | its order and the items it received                                           |
| Make item, Scrap item                                                                                                 | its item (`item`) and its product (`product`)                                 |
| On the shelf, Pick item                                                                                               | its item, its product, and the order whose line it took (`reserved for`)      |
| Shipment sent                                                                                                         | its item, its product, and its order (`shipped in`)                           |

A task's start event links only what its case holds when it starts: Place order's start links no order yet, and Make
item's start only its product.

The warehouses' order type names its qualifiers:
`{"default": "reserved for", "by_activity": {"Throw_Shipment": "shipped in"}}`, and Sales's item type
`"received shipment"`. An order that ends without canceling cancels its quote automatically at its end event, so
Order delivered and Order declined, plain end events, send a QuoteCanceled and are written too. Each Shipments
received is an event of its own, so an order that gives up after some of its Shipments still shows the ones it got,
without a task for them.

Objects are linked to each other when they join a case: each item **is a** product (`"o2o": {"product":
{"qualifier": "is a"}}` on the item, when Make item creates it), and each order **contains** the items that took
its lines, from its quote or from a change (`"o2o": {"item": {"qualifier": "contains"}}` on the warehouses' order,
when On the shelf receives it), so an order that gives up after some of its Shipments contains only the items that
took its lines.
