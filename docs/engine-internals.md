# Engine internals

How Prosimos runs a case, and what that means for messaging. For developers changing the engine
(`prosimos/simulation_engine.py`, `prosimos/control_flow_manager.py`) or the messaging code (the
methods `SimBPMEnv` inherits from `EngineMessaging`, which combines one class per job from the files of
`prosimos/multiprocess/messaging/engine/`). The user-facing behavior is described in [messaging.md](messaging.md) and
[orchestrator.md](orchestrator.md).

## How a case moves

A case is a `ProcessState`: a token count per sequence flow, plus a bitmask of the flows that hold a
token (`state_mask`). `BPMNGraph.update_process_state` moves tokens forward from an element that has
just completed:

- **passed straight through**, in the same instant: gateways, intermediate throw events and end
  events (the `to_execute` loop);
- **queued**: tasks and intermediate catch events become an `EnabledEvent` in the engine's
  time-ordered queue (`_find_next`).

An element with a token on its incoming flow but not yet enabled (e.g. a parallel join missing a
branch) simply holds the token. When a join fires, `_check_and_update_enabling_time` gives the next
element the latest of the branches' times.

`update_process_state` returns two values, the enabled tasks and the times elements were reached, but
when the element it is called for isn't enabled it returns a bare empty list, and the callers, which
unpack two values, crash (`ValueError: not enough values to unpack`). It was behind the race-timer
crash (a timer firing for a case that had left the race), now prevented before the call. Calling it
only for enabled elements avoids it.

In a process with an arrival schedule, all cases are created before the first event
(`generate_all_arrival_events`): case ids are `0 .. total_cases - 1`, case attributes are drawn up
front, and each case is moved from its start event at once, so its first task is queued for its
arrival time.

In a process started by messages there are no planned cases. `SimBPMEnv.create_case(now)` creates
each case when a start message is claimed: it takes the next consecutive case id (the log's
`trace_list` is indexed by case id), draws the case attributes and adds them to both
`CasePrioritisation.all_case_attributes` and `bpmn_graph.all_attributes`, and then does what a planned
arrival does (`_update_initial_event_info`): `last_datetime`, a new `ProcessState`, a `Trace`, and the
start event's enabled tasks queued at `now`. Until the first claim the engine has nothing queued, so
`next_event_time()` is `None`.

## Effects are computed ahead of their time

The engine executes a task in one go when it takes it from the queue at its enabled time: it books
the resource, computes the end time, and calls `update_process_state` with that end time. Everything
passed straight through after the task (gateways, throw and end events) is therefore passed during
the step at the task's *enabled* time, while its own time is the task's *end* time:

```
step at 09:16:11 → logs Task A (ends 09:19:21) and Throw at 09:19:21
```

Elements right after a start event are passed even earlier, while arrivals are generated. The log
times are right, but anything that must happen at the real time, such as publishing, can't be done
at that moment.

**Holding.** The graph watches publishing events and elements that create objects (`BPMNGraph.watched_elements`,
`passed_watched_elements`), and `SimBPMEnv` holds each pass with its due time in a heap (`_held`, ordered by
time, case id, pass order). `next_event_time()` is the earlier of the queue head and the earliest
held item; `step()` releases all items due at that time instead of running an event, and at equal
times held items go first. An engine that still holds items isn't finished, even with an empty
queue. The message is built when it is released, so attribute values are those at the real time.

For a type with `created_by`, releasing the watched pass creates objects at its due time, before publishing from the
same pass. Range and weighted counts use a process-local generator. Drawn object attributes use Prosimos's case
attribute draws, which read the global Python and NumPy generators: each engine keeps Python and NumPy states of its
own for them, seeded from the run seed and the process name, puts them into the global generators for each draw and
the caller's back after it, so they change neither the engine's own draws nor the counts. Picks draw from a
generator of their own too, seeded from the run seed and the process name; the catalogues they pick from, with the
values `with` reads as the timetable changes them, are handed to the engine when it is built, as for references.
Each Prosimos engine draws the eight hex digits in `<process>-<type>-<8 hex>` from a separate random
generator seeded with the run seed and process name. If the id is already in the engine's object registry,
the engine draws again. These draws leave the engine's other random sequences unchanged.

**Fan-in parts** are held the same way: releasing a part puts it on its group's pile (`_piles`, keyed by the
entry and its `same` values) instead of publishing, and the release that completes the pile publishes the
message. Prosimos works cases out ahead of the clock, in random order among ties, so the part computed last
isn't always the last in time; counting a part only at its release makes the group's first part the first in
time, takes each member's values at its own moment, and never counts a member a terminate ended before then.
A deadline is a held item too, due its period after the group's first part, which sends the pile as it is, or,
with a min it hasn't reached, marks it overdue, so the part that brings it to its min sends it; a
pile complete before then takes its deadline out of the heap, so it doesn't keep the engine going. Like a race
timer, a deadline is due one microsecond after its time, so every part handed in at that instant comes first, also
one whose member another engine's message resumes then: the orchestrator steps the earliest time first.

**Terminate end events.** A terminate end event ends its case at its own time T, which is often still
ahead when it is computed: with an AND split into Send Invoice (1 h, then the terminate) and Ship Package
(30 min, then Track Package), the terminate at 10:00 is computed at 09:00. So it takes only its own token
and records T (`BPMNGraph.terminated`), and until T the case goes on: Track Package starts at 09:30. From
T on, nothing of the case happens: an element that comes off the queue at or after T is dropped, a
completion at or after T passes no token on, and a held publication due at or after T is skipped.
Object creation at T still takes place, including at the terminate end event.
`SimBPMEnv` holds T itself too; releasing it removes the case's remaining tokens and races, e.g. those of
a branch waiting for a message, whose record `parked_events()` then drops. A task that started before T,
like Track Package, is logged as it ran, since Prosimos computes a task in one go.

**Batching.** The same applies to a batched task: a case joins its waiting list
(`BPMNGraph.batch_waiting_processes`) during the step of the task before it, with the time it will
reach the batched task. The list therefore holds cases that reach the task only later, and it is not
in time order. Batching used to treat it as if it were, which went wrong once task durations varied:

- the firing rule and the batch size counted cases that hadn't arrived yet, and `.seconds` turned
  their negative waiting times into large positive ones, so the two disagreed (the "batch size ... 0"
  warning);
- after a batch fired, the first cases in the list were removed, not the ones the batch had taken, so
  one case could run twice (a crash) while another was lost.

This is fixed: the firing rule and the batch size see only the cases that have reached the task, in
the order they reached it (`_reached_batch`), and exactly the cases a batch takes leave the list.
`testing_scripts/test_batching_random_durations.py` covers it.

Three older batching problems, which also happen with fixed durations, were fixed with it:

- a single waiting case between the `ready_wt` boundaries no longer prints a false "batch size ... 0"
  warning: the firing rule now agrees with the batch size that it waits for a second case;
- the last cases of a run are no longer lost when the gap after the last of them is below the low
  boundary: the end of the run now gives them a firing time;
- a lone last case under `large_wt` waits up to the upper boundary instead of firing at the lower one,
  which also makes `test_range_large_wt_rule_correct_log_distances` stable.

Still open, both also on `main`:

- with a `size >= 2` firing rule the batch never fires, so the batched task never runs and those cases
  are stuck;
- with `daily_hour`, a case left alone at the end of a run can be lost.

Some batching tests rewrite `batch-example-with-batch.json` in place (firing rules, arrival
distribution), so the new tests reset the sections they rely on to the committed values.

## Waiting at catch events

A case is moved onto a catch event during the step of the task before it, but the catch event is
queued at the time the case really reaches it. Parking therefore happens where that queued event is
executed (`execute_enabled_event`), not where it is created (`_find_next`): parking there would let
the case wait, and claim a message, before it has arrived.

- **Parking**: the catch event is not completed; its token stays on the incoming flow, and the
  parked `EnabledEvent` is kept in `SimBPMEnv._parked_events`, keyed by (case, event).
- **Resuming** (`deliver`): a new `EnabledEvent` for the catch event is queued at the message's time,
  with `parked_event` pointing to the parked one; when it is executed, the event completes at once
  and the case continues.
- **Stale records**: a case can lose its waiting token without a message, e.g. through a terminate
  end event on another branch. `parked_events()` drops such records, so the case is neither resumed
  nor reported as stalled.
- **Joins after a waiting branch**: an AND join fires at the later of the branches. An inclusive (OR)
  join waits for a parked branch, because its look-ahead (`or_join_pred`) checks the case's tokens
  (`state_mask`), not the event queue, and a parked token stays on its flow.

Before the messaging work, every catch event, whatever its kind, completed after a delay drawn from
`event_distribution` (`execute_event`); catch events not listed under `consume` still do.

**Unfinished cases.** When neither a waiting case nor a start event takes a message, `deliver` answers
`PENDING` if a case that hasn't finished could still take it, and `DISCARDED` otherwise (`_could_match`).
The cases that haven't finished, those still holding a token, are kept in `SimBPMEnv._unfinished` as their
tokens move (`_tokens_moved`: when a case is created, after every event it executes, and when it wins a
race), rather than found by going through every case at each offer. Waiting messages are offered again
after every step of their process: in the Order Management example about 288,000 offers, and going through
every case at each of them was the largest cost of the run.

**Races.** An event-based gateway with a branch listed under `consume` is a race gateway
(`BPMNGraph.race_gateways`, set by `SimBPMEnv`). There `update_process_state` puts a token on every
branch instead of choosing one, so every branch's catch event is queued at the time the case reaches
the gateway. The branches of one case share a `Race` (`SimBPMEnv._races`, keyed by case and gateway):

- When a timer branch comes off the queue, its delay is drawn, and it is queued again for when it fires,
  as a new `EnabledEvent` with `race` set and `armed_event` pointing to the armed one (so the log row
  spans the wait). Each message branch parks as usual, with `race` set on its parked event.
- The first branch to happen wins (`_win_race`): a timer that comes off the queue with its race not yet
  won, or a message branch when its case is resumed (`_resume`). The other branches' tokens are
  taken off the flows into them, the other parked branches' waiting records are dropped, and a
  canceled timer is skipped when it comes off the queue (its race is already won). Before `next_event_time()`
  reports the next event, it takes canceled timers off the head of the queue (`_drop_lost_timers`), so the run
  doesn't go on to a time when nothing would happen.
- When a delivered message is accepted by a case waiting in a race, `deliver` looks at all the parked
  branches of that race that accept it (`_first_listed_branch`): the one whose `consume` entry comes
  first in the JSON takes it (`_consume_order`, the entries' positions), with one warning per gateway
  if there are several. Without this, the parked events' order (by time, then case and event id) would
  decide, since a case's branches are all parked at the same time.
- With `collect`, a claim at a race branch wins the race only once the case has collected its min
  (`_claim` resumes it then); until then the race stays open and a timer can still win, which drops the
  branch's count (`_collected`) with its waiting record.
- A case that got its min but not its max is resumed then (its catch event is queued at that time), but
  stays parked, in `_closing`, and keeps claiming the messages offered at that instant, up to max. The
  engine can't see when the orchestrator's offers for a step are done, but the orchestrator asks every
  engine for `next_event_time()` right after them, and an engine steps only after that: both, and a
  `deliver` at a later time, close the open collections (`_close_collections`). The resumed catch event
  is therefore never executed while its case still collects.
- With `same`, the first claim keeps the values of the listed attributes with the case's count
  (`_collected`), and `_accepts`, which decides everywhere whether a waiting case takes a message
  (including `_first_listed_branch`), compares later messages with them.
- A message branch with nothing to collect wins at once. Which one, if several, is decided when the
  case's first branch comes off the queue and starts the race (`_branch_with_nothing_to_collect`, stored
  as `Race.wins_at_once`): the one whose `consume` entry comes first, with one warning per gateway. The
  branches come off the queue in a random order (`update_process_state` shuffles what it enables), so
  deciding when the winner comes off would leave it to the seed, and a branch with something to collect
  could park and claim a message first. The other branches are skipped without being armed; the winner
  completes when it comes off (`complete_at_once`) and wins the race then.
- A branch that comes off the queue after its race was won at the same instant (no token on the flow
  into it anymore) is skipped, so it isn't armed under a new `Race`.
- A timer that comes off the queue after its case has left the race without it (no token on the flow
  into it anymore, e.g. after a terminate end event on another branch) is skipped too, and its race is
  dropped; the parked message branches are cleaned up as any stale waiting record.
- A case still waiting in a race when the run ends has one parked event per message branch;
  `stalled_waits` reports it once, at the gateway, with the message types of all of them.

The timer is queued for its firing time, rather than completed when it comes off the queue as other
catch events are, so that a message coming before that time can still cancel it.

**Ties.** A message at exactly the timer's time wins. Across engines, an engine can't know whether a
message for that instant is still coming (another engine may step after it at the same time, ties
being broken by process name), so a race timer is queued one microsecond after its time
(`_race_step`): every message of that instant is offered first. The real firing time travels with it
(`duration_sec` holds the delay, counted from `armed_event`), so the timer's log row ends at the real
time. After a race timer wins, the case continues one microsecond after the timer's time: only the
timer's own log row shows its real time, and what follows it starts a microsecond later. Continuing at
the real time instead would make the engine go back in time, which it must never do.

## Implicit merges

BPMN lets a modeler draw several arrows into an element without a gateway. The standard calls this
uncontrolled flow: the element fires once per arriving token, without waiting for the others (an AND
merge must be drawn as an explicit parallel gateway). Prosimos follows this for tasks and
intermediate throw events (the parser adds a hidden `xor_join_<id>`), for end events and for
intermediate catch events:

- an end event takes each token that reaches it, one pass per token, and a case is finished when it has
  no token left. A model may have several end events (`BPMNGraph.end_events`), e.g. "Order delivered"
  and "Order canceled";
- a catch event run as a drawn delay fires once per arriving token: each token waits its own duration
  and passes on, without waiting for the other arrows. With an AND split into Task A and Task B and both
  arrows into one timer catch event before Task C, Task C runs twice, after each branch; after an XOR
  split, the timer fires for the branch taken.

Each of these elements, and an exclusive merge, passes a token at that token's own time. Only a parallel
or inclusive join takes the latest of its tokens' times (`_check_and_update_enabling_time`): Prosimos works
a case's tasks out in any order among those due at the same moment, so the latest token isn't always the
last one worked out, and a join's enabled time must never go back.

A message end event publishes once per arriving token. A message catch event that waits must have a
single incoming arrow (checked at load), since waiting is counted once per case and event.

## Model restrictions

- **Task types**: a user, service, send, receive, script, manual or business rule task runs exactly like a
  plain task, with the same durations, resources and log row (`TASK_TAGS`). A 'send' or 'receive' task doesn't
  publish or wait for messages; message events do.
- **Start events**: a process may have several message start events (`BPMNGraph.start_events`), and
  each message-started case starts at the one whose entry accepted its message; at most one start event
  has no `consume` entry, the scheduled start, where the arrival schedule starts its cases
  (`BPMNGraph.starting_event`, set to it by `SimDiffSetup`). Two scheduled starts are a load error.
- **Not simulated**, each a load error naming the element:
  - boundary events: Prosimos runs a task in one go, so nothing can interrupt it or start a path beside it;
  - end events other than none, message and terminate (error, escalation, signal, compensation), as throw
    events other than none and message: they stand for what Prosimos doesn't simulate;
  - several pools (`process` elements with flow elements) in one file: Prosimos simulates one process per
    file, so each pool goes in a file of its own;
  - an element without an incoming arrow, other than a start event: it would never run, so it must be
    connected; a link catch event, which has none by design, says that link events aren't supported;
  - sub-processes (also ad hoc), transactions, call activities and complex gateways: the error says what
    to draw instead (`UNSUPPORTED`);
  - loop and multi-instance markers on a task, which Prosimos would ignore: a loop is drawn with a gateway;
    in a multi-process run, a publish entry's `fan_out` can start one case per instance.
- **Event-based gateways** without a branch waiting for a message are decided when the case reaches
  them: `get_event_gateway_choice` draws a duration for each following event and takes the shortest,
  breaking ties with `random.choice`. Those with such a branch are races (see "Waiting at catch
  events").

## Random numbers

Prosimos uses the two global generators for these draws:

| Source                                                                       | Used for                                                                                                                                    |
|------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------|
| Python `random` (`random.shuffle`, `choices`, `choice`, `randint`, `random`) | order of parallel branches, discrete attributes, batch sizes, resource choice, multitasking, ties at event-based gateways                   |
| NumPy global (`np.random.rand`, `numpy.random.choice/uniform`)               | histograms, gateway probabilities, fuzzy calendars                                                                                          |
| SciPy `.rvs()` inside pix-framework `DurationDistribution.generate_sample`   | every duration, arrival gap, continuous attribute; pix-framework calls `.rvs()` without `random_state`, so it uses NumPy's global generator |

A single-process run (`--seed`) seeds these global generators directly.

**One stream per engine.** In a multi-process run every `ProsimosEngine` keeps its own Python and
NumPy generator states. When one of its methods is called, building it included, it puts its own
states into the global generators (together with its warning list, see
[orchestrator.md](orchestrator.md)). Nothing in Prosimos or pix-framework changes: they keep drawing
from "the global generators", which during the call are the engine's. So one engine's draws don't
depend on which other Prosimos engines run beside it, and a seeded run leaves the caller's generators
untouched.

Each swap copies both states, about 70 µs in and out (most of it NumPy's `get_state` and
`set_state`), which is more than many engine calls take themselves. So an engine's states stay in
the global generators after its call, and are swapped only when another Prosimos engine is called
(`generators` in `prosimos/multiprocess/organization/random_generators.py`). The caller's states come back when
an engine is built, when it finishes (`finish()`), and when one of its calls fails. Code that calls
an engine itself, outside a run, ends with `finish()`. Anything else that draws from the global
generators between two calls of an engine, such as another kind of engine in the same program,
draws from that engine's states and changes its draws.

This swapping exists only because the prototype runs every engine in one Python program, while
Prosimos draws from Python's and NumPy's global generators. The architecture assumes each engine
handles its own randomness internally: the orchestrator knows nothing of it, and an engine running
in a program of its own would need none of this.

An engine's states are seeded from the simulation seed and its process name, with a stable hash
(SHA-256 of `"<seed>/<name>"`, not Python's `hash()`, which differs between runs), so two engines of
the same model under different names draw different values. Without a simulation seed, an engine is
seeded from draws of the caller's global generators. Without a seed, object creation uses
`SystemRandom` for its seed, and the orchestrator seeds its own generator independently.
