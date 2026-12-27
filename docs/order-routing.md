# Order Routing example: orders, invoices and shipments

One scenario, used throughout this documentation and in the tests, that shows how processes
exchange messages through the orchestrator ([orchestrator.md](orchestrator.md)): orders placed in
Sales are billed and routed to two competing warehouses, one of them a partner's; the one that takes an
order packs and ships it, and Sales closes it. All four processes are real
Prosimos models in `testing_scripts/assets/order_routing/`, run from one configuration file,
`simulation.json`, with each organization's processes in its own file, `shop.json` and `tallinn_partner.json`
(checked by `testing_scripts/multiprocess/examples/test_order_routing.py`).

A larger example, with orders, items and packages, is the [Order Management example](order-management.md).

## The scenario

![Process models of the Order Routing example](order-routing-processes.svg)

### Processes and messages

| Process              | Creates    | Publishes                                             | Consumes                                                                                 |
|----------------------|------------|-------------------------------------------------------|------------------------------------------------------------------------------------------|
| **Sales**            | `order`    | `OrderPlaced{order, city}`                            | `Shipment` where `order` is its order, receiving the `shipment`                          |
| **Billing**          | `invoice`  | nothing                                               | every `OrderPlaced`, at its start event, receiving the `order`                           |
| **TartuWarehouse**   | `shipment` | `Shipment{order, shipment}`, once the order is packed | `OrderPlaced` where `city` is Tartu or Tapa, at its start event, receiving the `order`   |
| **TallinnWarehouse** | `shipment` | `Shipment{order, shipment}`, once the order is packed | `OrderPlaced` where `city` is Tallinn or Tapa, at its start event, receiving the `order` |

```
Sales:             start -> Place order (creates the order) -> throw OrderPlaced{order, city}
                   -> catch Shipment (its order), receives the shipment -> Close order -> end
Billing:           message start OrderPlaced (any), receives the order, creates the invoice -> Create invoice -> end
TartuWarehouse:    message start OrderPlaced (city Tartu or Tapa), receives the order, creates the shipment
                   -> Pack order (1 h) -> message end Shipment{order, shipment}
TallinnWarehouse:  the same for Tallinn or Tapa, Pack order 1.5 h

consumer_groups:   Sales: [Sales]   Billing: [Billing]   Warehouses: [TartuWarehouse, TallinnWarehouse]
```

Orders arrive about every 30 minutes (`arrivals: 20`), each with a `city` drawn by Prosimos: Tartu
40%, Tallinn 30%, Tapa 20%, Pärnu 10%. Only Sales has an arrival schedule; the other three are
started by `OrderPlaced` messages, so they have no `arrivals` and no arrival settings. Each process
declares its objects in the `objects` section of its JSON file ([orchestrator.md](orchestrator.md),
"Objects"): Sales creates the order at Place order, and Billing and the warehouses receive it from
`OrderPlaced` (`"objects": ["order"]`), so each of their cases holds the order it belongs to. A
warehouse's `Shipment` carries the order back to Sales with the shipment, and Sales's catch event takes
only the shipment of its own order
(`[[{"attribute": "order", "comparison": "=", "case_attribute": "order"}]]`) and receives the shipment.

### Who talks to whom

Every arrow goes through the orchestrator; processes never address each other.

```mermaid
flowchart LR
    Sales([Sales])
    Billing([Billing])

    subgraph WH["group Warehouses: one copy, one taker"]
        direction TB
        Tartu([TartuWarehouse<br/>city: Tartu, Tapa])
        Tallinn([TallinnWarehouse<br/>city: Tallinn, Tapa])
    end

    Sales -->|"OrderPlaced<br/>(own copy)"| Billing
    Sales -->|"OrderPlaced<br/>(one copy)"| WH
    WH -->|Shipment| Sales
```

Billing is a group of its own, so it gets its own copy of every order. The two warehouses share one
group: only warehouses whose filters pass are offered the order, until one takes it. A Tapa order suits
both, so which one packs it is a random choice of the orchestrator, fixed by the seed. A Pärnu order
suits neither: it fails both warehouses' filters, so neither is offered it ([orchestrator.md](orchestrator.md),
"Message routing"), and its Sales case waits for a shipment that never comes.

The processes belong to two organizations ([orchestrator.md](orchestrator.md), "Configuration"): Shop
runs Sales, Billing and TartuWarehouse, and Tallinn partner runs TallinnWarehouse. The Warehouses group spans
both, so a partner's warehouse competes with Shop's for the same orders; routing doesn't depend on organizations.

The sample leaves the Warehouses group random. To send every Tapa order to Shop's own warehouse first, and to
Tallinn partner's only if TartuWarehouse doesn't claim it, the configuration can add a policy
([orchestrator.md](orchestrator.md), "Message routing"):

```json
"load_balancing": {"Warehouses": {"preferred": ["TartuWarehouse", "TallinnWarehouse"]}}
```

`{"weighted": {"TartuWarehouse": 8, "TallinnWarehouse": 2}}` would instead ask TartuWarehouse first for about
80% of the Tapa orders.

## Running it

From the command line (the [Quick start](orchestrator.md#quick-start) shows the configuration):

```
poetry run prosimos start-orchestration --config testing_scripts/assets/order_routing/simulation.json --log_out_path merged_log.csv --ocel_out_path order_routing.json
```

or from Python:

```python
from prosimos.multiprocess.runner.config import SimulationConfig
from prosimos.multiprocess.runner.run import run_multiprocess_simulation

config = SimulationConfig.from_json("testing_scripts/assets/order_routing/simulation.json")
report = run_multiprocess_simulation(config, log_out_path="merged_log.csv", ocel_out_path="order_routing.json")
```

## What a run shows

For seed 1 and 20 orders (8 Tartu, 2 Tallinn, 7 Tapa, 3 Pärnu):

| Process          | Cases                                                                                                         |
|------------------|---------------------------------------------------------------------------------------------------------------|
| Sales            | 20 orders; 17 closed, each after its shipment; the 3 Pärnu orders wait forever and are the only stalled cases |
| Billing          | 20 invoices, one per order, Pärnu included                                                                    |
| TartuWarehouse   | 12 cases: the 8 Tartu orders and 4 of the Tapa orders                                                         |
| TallinnWarehouse | 5 cases: the 2 Tallinn orders and the other 3 Tapa orders                                                     |

Every order from Tartu, Tallinn or Tapa has exactly one warehouse case, in a warehouse that serves its
city, and is closed after its shipment. There are no warnings and no unclaimed messages, and the same
seed gives the same run.

### The OCEL output

Each process creates one type of object, named in the singular: `order` (Sales), `invoice` (Billing) and
`shipment` (both warehouses, which make the same kind of thing). Created objects get ids such as
`Sales-order-a27eb256`, the same in the messages, the run report and the OCEL file
([orchestrator.md](orchestrator.md), "Output"). For seed 1 the file has 57 objects (20 orders, 20 invoices,
17 shipments) and 239 events: 148 task events, a start and a complete for each of the 74 tasks, and 91 message
events, one per message throw, catch, start or end event, case and moment: 57 Order placed (20 at Sales, 20 at
Billing, 17 at the warehouses), 17 Shipped and 17 Shipment received.

A case holds an object from the event at which it was created or received, and every event of the case from
then on links it: an invoice's events link its invoice and the order it bills, from the message start Order
placed on; a shipment's events link its shipment and the order it packs; and an order's events link the order
from Place order's completion on, and the shipment from Shipment received on. The qualifier is the type's name
unless the type names one: the order is the `billed order` in Billing (`"qualifier": "billed order"` on its order type)
and the `packed order` in the warehouses, and the shipment is the `received shipment` in Sales.

Objects are linked to each other when they join a case: an invoice `bills` its order
(`"o2o": {"order": {"qualifier": "bills"}}` on the invoice) and a shipment `ships` it
(`"o2o": {"order": {"qualifier": "ships"}}` on the shipment).
