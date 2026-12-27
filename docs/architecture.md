# Architecture

A multi-process run has three roles: the orchestrator, an app of its own that steps the engines on one clock and
routes their messages; the runner, which starts the run and writes its output; and each organization's side, which
reads its own file and runs its own engines. This page shows who calls whom, what each role sees, and which parts
are only conveniences of the prototype. How to configure and run it is in [orchestrator.md](orchestrator.md).

## The three roles

Order Routing ([order-routing.md](order-routing.md)) has two organizations: Shop, with Sales, Billing, and
TartuWarehouse, and Tallinn partner, with TallinnWarehouse. The arrows are calls, numbered in the order they happen;
the setup builds its engines.

```mermaid
flowchart TB
    Runner["runner<br/>runner/"]
    Orchestrator{{"orchestrator<br/>orchestrator/"}}

    subgraph Shop["Shop's side (organization/)"]
        ShopSetup["setup<br/>reads shop.json and its models"]
        ShopEngines(["engines: Sales, Billing,<br/>TartuWarehouse"])
    end

    subgraph Partner["Tallinn partner's side (organization/)"]
        PartnerSetup["setup<br/>reads tallinn_partner.json and its models"]
        PartnerEngines(["engine: TallinnWarehouse"])
    end

    Runner -->|"1#46; set_up"| ShopSetup
    Runner -->|"2#46; orchestrate"| Orchestrator
    Runner -->|"1#46; set_up"| PartnerSetup
    ShopSetup -->|builds| ShopEngines
    PartnerSetup -->|builds| PartnerEngines
    Orchestrator -->|"3#46; protocol.py"| ShopEngines
    Orchestrator -->|"3#46; protocol.py"| PartnerEngines
```

1. The runner reads simulation.json and calls each organization's setup with the organization's name and file,
   the start time, the seed, and the folder for the process logs if given. The setup reads its file and
   its models and returns its engines, keyed by process name.
2. The runner calls the orchestrator with all the engines, the consumer groups, the seed, and the load balancing
   policies. When the run is over, the orchestrator returns its run report, with the engines' final reports, and the
   runner joins the reports and writes the requested merged CSV and combined OCEL file (through `ocel/`).
3. During the run, the orchestrator uses the nine methods of `protocol.py` as needed. The engines return their
   answers: the messages each step publishes, their verdicts on the messages offered to them, their estimates for
   quotes, and, at the end, their final reports.

Engines only answer: no call starts at an engine. They never call the orchestrator, the runner, or each other, and
processes never address each other; a message goes from one engine to the orchestrator as the result of `step()`
and ordinary messages reach other engines through `deliver()`. Quotes use the quote calls instead. The runner holds
the engines only to hand them to the orchestrator; it calls none of their methods.

## What leaves an engine

What leaves an engine is only what it sends in its messages during the run (`step()`) and what it hands over in
its final report (`finish()`). Besides those, an engine answers the orchestrator's other calls with what the
protocol asks of it and nothing more: the message types it subscribes to, each with a filter, the time of its next
event, whether it claims a message offered to it, when it could have each line of a quote ready, and whether a
portion it reserved has moved on. None of these answers carries case data, log rows, or catalogue values. A filter
holds only the terms of its process's conditions that compare a message attribute, or the message's source, with a
fixed value from the process's model; terms about the case stay in the process. The orchestrator offers a message
only to members whose filter it passes. For a quote, it asks for estimates only if at least one line passes a
member's filter. Each engine still checks its full condition.

A Prosimos engine keeps its own log rows during the run and hands them over in its final report, with its records
of which cases sent and took each message, the objects its cases created and held, and its stalled cases and
warnings ([orchestrator.md](orchestrator.md), "Engine interface"). Given a folder, each engine writes its own log
there as one CSV per process, `<process>.csv`, from its own rows, and, once it finishes, its process's own OCEL
file, `<process>.ocel.json`, through `ocel/` from its own records only; the runner only passes the folder's path to
the setups and never opens these files. An engine's OCEL file has only what its process knows of each object: in
Order Management, the item the Warehouse created has its product, weight, and price, as created, in the Warehouse's
file, and only its weight, timed when Packaging took the item, in Packaging's.

Two consequences follow:

- Catalogue values reach the runner in two ways only: inside the engines' final reports (the catalogue objects their
  cases held, and values copied into log rows), and inside the messages a process chose to send (their attributes
  and objects). The orchestrator checks the attributes named in filters and passes the objects through unread.
- The orchestrator also passes on each engine's final report, reading only when reserved portions moved on.

## What each role sees

### The orchestrator: `prosimos/multiprocess/orchestrator/`

The orchestrator app: `protocol.py` (the engine interface and the records engines hand over), `run_loop.py` (the
clock and the routing), `filters.py` (its check of the filters engines subscribe with), `consumer_groups.py`,
`load_balancing.py`, and `quotes.py`.

It sees:

- from the runner: the engines, keyed by process name, the consumer groups, the load balancing policies, and the
  seed;
- from each engine: the answers listed above, the messages each step returns, and its final report.

Of a message it reads its type and its source, for routing, and the attributes named in the filters of the members
it could offer the message to, to check those filters; nothing else of its content. It stamps the message's id,
source, and time.
Of a quote it also reads the quote envelope: its kind (quote, modify, or cancel), its quote type, the id of its
request, its limit, its reply types, and its lines. It stamps each line's id, compares lines to group identical ones
and match them across modifications, and reads the line attributes named in the filters of the members it could ask, to
check those filters. A message's other attributes and its objects pass through unread. The replies it
publishes to quotes echo the request id and give `ready_by` and `portions` on acceptance or `earliest` on decline.

It never receives a model, an organization's file or settings, or a catalogue, and it imports nothing outside its
own package.

### The runner: `prosimos/multiprocess/runner/`

The runner: `config.py` (reads simulation.json), `run.py` (starts the setups and the run), `report.py` (joins the
final reports into the run's report), and `output.py` (the merged CSV and the links of the OCEL file).

It sees:

- each organization's name and the path of its file; it checks that the file exists and never opens it;
- the configuration's top level: the start time, the seed, the consumer groups, and the load balancing policies;
- the path of the folder for the process logs, which it passes on to the setups;
- the engines the setups return, which it hands to the orchestrator;
- the orchestrator's run report, messages included;
- the engines' final reports.

It writes the requested merged CSV and combined OCEL file (through `ocel/`). The command writes the runner's
report as JSON when requested. With file-based settings the runner never receives a model, an organization's
settings, or a catalogue, and it never imports the organizations' catalogues
(`organization/catalogue/`).

### Each organization's side: `prosimos/multiprocess/organization/`

Its setup (`setup.py`) reads the organization's own file (`settings_file.py`), checks it, and builds its engines
(`prosimos_engine.py`), with its catalogues and picks (`catalogue/`). Given a folder, its engines write their
processes' CSVs and OCEL files there. The message parts of a Prosimos process are in
`prosimos/multiprocess/messaging/`, which the simulator itself uses.

It sees its own file, its models, and its catalogues. Each engine gets the objects and changes of only the
catalogues its process may use (`catalogue_access`), and the names of the others, to recognize their ids. During the
run, each engine sees the messages offered to it and the quotes it is asked about, each with its id and source. It
never sees another organization's settings or catalogues, only what arrives in messages, nor another engine or the
orchestrator's pool. It reaches the orchestrator only through `protocol.py`.

## Conveniences of the prototype

- **One program starts every organization's setup.** The runner calls each organization's setup itself
  (`run.py`). Each organization would set up its own engines.
- **Engines are Python objects.** The orchestrator calls them directly in the same program, instead of calling
  services behind an API. Because of this, Prosimos engines take turns with Python's and NumPy's global random
  generators ([engine-internals.md](engine-internals.md), "One stream per engine").
- **Settings built in code.** A configuration built in Python may hold an organization's settings
  (`Organization`) instead of its file, and names of ready-made engines (`extra_processes`). The runner hands
  the settings to the setup unread, and the engines passed as `extra_engines` to the orchestrator. Tests use this.

## What would move to a separate repository

`orchestrator/` and `runner/`, without starting the setups. Each organization would bring its own engine, a
Prosimos simulation or any other, implementing the nine methods of `protocol.py` behind an API.

The orchestrator already imports nothing outside its package. The runner still imports from the rest of the
codebase, which would either go or move along:

- `organization/setup.py` (`set_up`), `organization/settings.py` (`Organization`), and
  `organization/settings_file.py` (`OrganizationFile`, `utc_if_naive`): starting the setups and settings built in
  code;
- `messaging/parser/common.py` (`unknown_keys`) and Prosimos's `simulation_properties_parser.py`
  (`parse_datetime`): helpers for reading the configuration;
- `ocel/`, which writes the combined OCEL file and, for the organizations' sides, the processes' own; it knows of
  the orchestrator only `protocol.py`, so it can move with them.

## Import rules

Each package under `prosimos/multiprocess/` imports only what its role needs. Every package may import
`orchestrator/protocol.py`.

| Package | May import | Never imports |
|---|---|---|
| `orchestrator/` | nothing outside itself | |
| `ocel/` | nothing outside itself but `protocol.py` | |
| `organization/` | the rest of Prosimos | the rest of `orchestrator/`, `runner/` |
| `messaging/` | the rest of Prosimos | the rest of `orchestrator/`, `runner/`, `organization/` |
| `runner/` | the rest of Prosimos | `organization/catalogue/` |
| the simulator (Prosimos outside `multiprocess/`) | itself and `messaging/` | the rest of `orchestrator/`, `ocel/`, `organization/`, `runner/` |

`testing_scripts/multiprocess/protocol/test_package_imports.py` enforces them. It reads every import statement in
each package's files, relative imports included, and fails on any import the table forbids; further tests check
that it catches each kind of forbidden import. Three more tests load modules in a fresh interpreter and list what
got loaded: the orchestrator runs scripted engines with nothing else of Prosimos loaded, an OCEL file is written
with nothing else of Prosimos loaded but `protocol.py`, and an organization sets up its engines with nothing of the
runner or the orchestrator loaded but `protocol.py`.
