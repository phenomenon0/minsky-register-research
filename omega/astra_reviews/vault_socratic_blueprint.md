# Minsky-Omega — Socratic Vault Blueprint

**Editorial decision — 25 notes, five zoom levels, four reading paths.**

The vault should teach one question first.

> If a worker loses, what must survive?

An early Minsky-Omega demonstration passed 92 checks while allowing an aborted worker’s memory updates to accompany another worker’s publication. A later Linux implementation explicitly rejects that combination. Start there. Once the reader understands why the original behavior was wrong, the need for isolated drafts, saved state, checked evidence and recoverable publication becomes clear.

The campaign has demonstrated several useful components. A complete, production-certified solver with superior performance under matched budgets remains an open question.

**Delivery note.** The workspace rejected both approval requests to write the requested Markdown file. I verified the blueprint and its graph in memory and am returning the complete document for `-o` capture. I could not verify persistence at [vault_socratic_blueprint.md](file:///home/omen/worktrees/minsky-omega-lab/omega/astra_reviews/vault_socratic_blueprint.md).

---

## 1. The editorial contract

Every note must teach something useful to a reader who arrives through a search result, a backlink or the graph view.

The Atlas, mathematical sources and failed experiments follow exactly the same teaching contract as the mechanisms.

### The three-minute lesson

Target 240–330 words of explanatory prose, one figure and one worked example per note.

| Reading time | Reader activity | Editorial requirement |
|---|---|---|
| 0–20 seconds | Predict what happens | Present one concrete problem and identify what could go wrong. |
| 20–60 seconds | Trace the mechanism | Show one monochrome pictorial SVG. Explain what changes and what stays fixed. |
| 60–120 seconds | Recompute the result | Supply real inputs, arithmetic, units and the appropriate baseline. |
| 120–150 seconds | Challenge the claim | Give the counterexample, failed control or remaining verification boundary. |
| 150–180 seconds | Inspect the evidence | Link the exact implementation, receipt, review and neighboring lessons. |

A reader must be able to understand the example without following a prerequisite link. Prerequisites provide depth and an advantageous reading order.

### Evidence discipline

Each note receives exactly one `epistemic_tier` describing its central takeaway.

| Tier | Permitted claim | Required qualification |
|---|---|---|
| `LIVE RTX 3090` | An observed hardware result, including a failed experiment | Model, input construction, measured operation and actual coverage |
| `MULTI-PROCESS LINUX` | An observed operating-system or interprocess result | Filesystem, process model, synthetic inputs and crash scope |
| `ARMED-GPU` | An implemented or prepared experiment awaiting decisive evidence | What has executed and what remains outstanding |
| `THEORY-SOURCE` | A design principle, mathematical relationship or intellectual source | Assumptions and the local experiment testing the idea |
| `DEMOTED-KILLED` | A rejected default, withdrawn claim or restricted optional mechanism | Quantitative reason, surviving utility and replacement |

A live negative result belongs in `LIVE RTX 3090` when the observation itself is the lesson. A retired policy belongs in `DEMOTED-KILLED`.

A parent never confers its evidence tier on its children.

---

## 2. Complete zoom hierarchy

### Folder layout

```text
omega/vault/
├── 00-Home/
│   └── Atlas.md
├── 01-Pillars/
│   ├── Share the start of eight drafts.md
│   ├── Keep a safe way back.md
│   ├── Publish changes from one worker.md
│   └── Get different drafts from one prompt.md
├── 02-Mechanisms/
│   ├── Fit drafts into unused cache slots.md
│   ├── Turn the query and leave the keys still.md
│   ├── Spend more bits on recent tokens.md
│   ├── Check that a probe leaves the draft intact.md
│   ├── Replay only the accepted steps.md
│   ├── Resume at the first unread token.md
│   ├── Send a checked result to another worker.md
│   ├── Keep file edits private until they agree.md
│   ├── Recover a decision after a crash.md
│   └── Compare solvers on equal budgets.md
├── 03-Sources/
│   ├── Why moving text differs from deleting it.md
│   ├── What a checkpoint must remember.md
│   ├── How to combine conflicting reports.md
│   ├── How a reminder can guide a choice.md
│   └── Can the best answers fit the budget.md
├── 04-Graveyard-and-Reviews/
│   ├── When compression changes predictions.md
│   ├── Why the team stopped reversing updates.md
│   ├── When a fresh start throws away good work.md
│   ├── When every flat proposal hit the limit.md
│   └── When starting from scratch won.md
└── _figures/
    └── <matching note filename>.svg
```

The asset directory contains illustrations only. Reading paths live inside Atlas. Folder indexes, chronological wave summaries and separate glossary notes would add unnecessary navigation.

### Graph semantics

The hierarchy has three distinct relationships.

- **Parent and children** establish the canonical zoom hierarchy.
- **Prerequisites** establish the directed learning order.
- **Built From and Next** provide lateral exploration and return navigation.

For example:

```text
When compression changes predictions
    ⊂ Why moving text differs from deleting it
        ⊂ Turn the query and leave the keys still
            ⊂ Share the start of eight drafts
                ⊂ Atlas
```

The compression lesson also requires the precision experiment. That additional prerequisite leaves its canonical parent unchanged.

### Node register

Letters below are compact lookup keys for this blueprint. They never appear in published titles. Expand each letter to its complete filename stem when creating Obsidian links.

Source keys resolve through the evidence register in Section 7. A dash denotes an empty list or null parent.

### 00-Home

| Key | Filename | zoom_level | parent | prerequisites | children | sources | epistemic_tier |
|---|---|---:|---|---|---|---|---|
| A | Atlas.md | 0 | — | — | B, C, D, E | law, demo, build, tree, tx, flat | THEORY-SOURCE |

**A.** A branch can try a change while the last accepted state stays available for recovery.

### 01-Pillars

| Key | Filename | zoom_level | parent | prerequisites | children | sources | epistemic_tier |
|---|---|---:|---|---|---|---|---|
| B | Share the start of eight drafts.md | 1 | A | A | F, G, H, I | batch | LIVE RTX 3090 |
| C | Keep a safe way back.md | 1 | A | A | J | save | LIVE RTX 3090 |
| D | Publish changes from one worker.md | 1 | A | A | K, L, M, N | demo, tx | MULTI-PROCESS LINUX |
| E | Get different drafts from one prompt.md | 1 | A | A | O | steer, flat | LIVE RTX 3090 |

| Key | Plain-English takeaway |
|---|---|
| B | Running eight drafts together raised the total number of tokens produced each second. |
| C | Qwen can test seven tokens while keeping the original memory intact. |
| D | A worker’s published files and model updates must belong to the same accepted branch. |
| E | Changing which parts of the model run produced eight different continuations on a test prompt. |

### 02-Mechanisms

| Key | Filename | zoom_level | parent | prerequisites | children | sources | epistemic_tier |
|---|---|---:|---|---|---|---|---|
| F | Fit drafts into unused cache slots.md | 2 | B | B | — | batch, smoke | LIVE RTX 3090 |
| G | Turn the query and leave the keys still.md | 2 | B | F | P | turn | LIVE RTX 3090 |
| H | Spend more bits on recent tokens.md | 2 | B | B | — | codec | LIVE RTX 3090 |
| I | Check that a probe leaves the draft intact.md | 2 | B | F | — | tree | LIVE RTX 3090 |
| J | Replay only the accepted steps.md | 2 | C | C | Q | save | LIVE RTX 3090 |
| K | Resume at the first unread token.md | 2 | D | D | — | resume, demo | MULTI-PROCESS LINUX |
| L | Send a checked result to another worker.md | 2 | D | K | R | proof, resume | MULTI-PROCESS LINUX |
| M | Keep file edits private until they agree.md | 2 | D | K | — | files | MULTI-PROCESS LINUX |
| N | Recover a decision after a crash.md | 2 | D | L, M | — | demo, tx | MULTI-PROCESS LINUX |
| O | Compare solvers on equal budgets.md | 2 | E | E | S, T | arena, replay | ARMED-GPU |

| Key | Plain-English takeaway |
|---|---|
| F | Eight short drafts fit in the spare half of an existing circular buffer. |
| G | Two readers can look at differently shifted passages without rewriting the saved keys. |
| H | The GPU checked two storage formats for attention data on generated inputs. |
| I | After a trial read, all eight continuations produced the same next sixteen tokens as their controls. |
| J | Recording each small update lets the engine rebuild exactly the part of the draft it accepts. |
| K | A saved position must say which token the model still needs to read. |
| L | A worker with the right premises can check a short proof without importing another worker’s cache. |
| M | A worker must check whether the files it relied on have changed before publishing its edits. |
| N | On restart the commit record tells the coordinator whether to undo work or finish it. |
| O | A fair comparison counts rejected work and needs a verified answer under the same budget. |

### 03-Sources

| Key | Filename | zoom_level | parent | prerequisites | children | sources | epistemic_tier |
|---|---|---:|---|---|---|---|---|
| P | Why moving text differs from deleting it.md | 3 | G | G | U | geometry, turn | THEORY-SOURCE |
| Q | What a checkpoint must remember.md | 3 | J | J | V | history, inverse, save | THEORY-SOURCE |
| R | How to combine conflicting reports.md | 3 | L | L | — | logic, proof, demo | THEORY-SOURCE |
| S | How a reminder can guide a choice.md | 3 | O | O | W | mind, steer | THEORY-SOURCE |
| T | Can the best answers fit the budget.md | 3 | O | O | X, Y | fair, arena, replay | THEORY-SOURCE |

| Key | Plain-English takeaway |
|---|---|
| P | Moving a whole passage preserves its internal positions while deleting a word can change everything that followed it. |
| Q | Keeping a starting state and its changes trades storage for replay work. |
| R | Recording support and objections separately keeps a conflict visible whichever report arrives first. |
| S | A reminder can guide a decision before it happens while a correction arrives after the choice. |
| T | Combining the best answers from two runs can require more work than a single run can afford. |

### 04-Graveyard-and-Reviews

| Key | Filename | zoom_level | parent | prerequisites | children | sources | epistemic_tier |
|---|---|---:|---|---|---|---|---|
| U | When compression changes predictions.md | 4 | P | P, H | — | compact, codec | DEMOTED-KILLED |
| V | Why the team stopped reversing updates.md | 4 | Q | Q | — | inverse, save | DEMOTED-KILLED |
| W | When a fresh start throws away good work.md | 4 | S | S | — | replay | DEMOTED-KILLED |
| X | When every flat proposal hit the limit.md | 4 | T | T | — | flat, smoke | LIVE RTX 3090 |
| Y | When starting from scratch won.md | 4 | T | T | — | fresh | DEMOTED-KILLED |

| Key | Plain-English takeaway |
|---|---|
| U | Two shortcuts changed model behavior enough to rule out treating them as lossless defaults. |
| V | A sound check for unstable reversal remained useful after forward replay became the default. |
| W | Starting over broke some wrong agreements but also discarded useful reasoning. |
| X | In a small live test the flat solver reached its length limit before completing any proposal. |
| Y | A stronger search that started from scratch solved the same test cases with less work. |

The final node preserves the later withdrawal of the discovery claim. The separate research programme around that experiment does not need another collection of mechanism notes in this vault.

---

## 3. Obsidian wiring and DAG verification

### Canonical front matter

Use the following form for the two-view attention lesson.

```yaml
---
zoom_level: 2
parent: "[[Share the start of eight drafts]]"
prerequisites:
  - "[[Fit drafts into unused cache slots]]"
children:
  - "[[Why moving text differs from deleting it]]"
sources:
  - turn
takeaway: "Two readers can look at differently shifted passages without rewriting the saved keys."
epistemic_tier: "LIVE RTX 3090"
---
```

Its visible footer should read:

> **Up** · [[Share the start of eight drafts]]
> **Prerequisites** · [[Fit drafts into unused cache slots]]
> **Built From** · [[Why moving text differs from deleting it]]
> **Next** · [[Check that a probe leaves the draft intact]]

Each note also displays its complete child list under **Zoom in**.

Atlas alone uses “Vault root” for Up and “Start here” for Prerequisites.

### Complete lateral-link register

The parent and prerequisite destinations come directly from the node register.

| Key | Built From | Next | Key | Built From | Next | Key | Built From | Next |
|---|---|---|---|---|---|---|---|---|
| A | B, D | B | J | Q | Q | S | E | W |
| B | F | F | K | D | L | T | O | X |
| C | J | J | L | R | R | U | H | C |
| D | K, N | K | M | R | N | V | J | A |
| E | S | O | N | K, M | A | W | O | T |
| F | B | G | O | T | S | X | O | Y |
| G | P | I | P | G | I | Y | T | A |
| H | P | U | Q | J | V | | | |
| I | F | H | R | L | M | | | |

### Acyclicity certificate

**Verified using Python’s `graphlib.TopologicalSorter` against the in-memory manifest.**

| Invariant | Result |
|---|---:|
| Unique notes | 25 |
| Root notes | 1 |
| Immediate parent edges | 24 |
| Prerequisite edges | 26 |
| Unresolved prerequisite references | 0 |
| Parent/child inconsistencies | 0 |
| Prerequisite cycles | 0 |
| Cycles in combined downward-containment and prerequisite graph | 0 |
| Notes covered by reading paths | 25/25 |
| Reading paths satisfying prerequisite order | 4/4 |

One valid topological ordering is:

```text
A B C D E F G H I J K L M N O P Q R S T U V W X Y
```

Every prerequisite precedes its dependent node in this ordering.

The graph visible in Obsidian will contain intentional return links. The prerequisite graph remains acyclic because navigation links have different semantics.

The following check should be retained in the future vault generator.

```python
from graphlib import TopologicalSorter

keys = set(notes)
assert keys == set("ABCDEFGHIJKLMNOPQRSTUVWXY")

dependencies = {}

for key, note in notes.items():
    parent = note["parent"]
    assert (parent is None) == (key == "A")

    expected_level = (
        0 if parent is None
        else notes[parent]["zoom_level"] + 1
    )
    assert note["zoom_level"] == expected_level

    actual_children = {
        k for k, child in notes.items()
        if child["parent"] == key
    }
    assert actual_children == set(note["children"])

    dependencies[key] = set(note["prerequisites"])
    assert dependencies[key] <= keys

assert sum(map(len, dependencies.values())) == 26
assert len(tuple(
    TopologicalSorter(dependencies).static_order()
)) == 25
```

---

## 4. Unified monochrome pictorial SVG grammar

Every illustration should make sense in grayscale. A reader should recognize an untouched page, a speculative change and a failed check from their shapes alone.

### Shared visual vocabulary

| Entity | Paper / dark | Shape and behavior |
|---|---|---|
| Ground | `#FAF9F6` / `#141516` | Continuous background with generous margins |
| Primary ink | `#202224` / `#F0EDE7` | Solid 1.6-unit outlines and explicit text fills |
| Stored state | `#DEDEDA` / `#36383A` | Thick clipped-corner slab, page spine or locked notebook |
| Secondary ink | `#666966` / `#BBBDB8` | Dimension lines, historical positions and secondary labels |
| Unused capacity | Secondary ink | Diagonal hatching at 45°, 1-unit strokes, 6-unit pitch |
| Speculative state | Secondary ink | Loose ribbon, unbound slip or dashed 4/3 outline |
| Active change | `#B8420C` / `#F27622` | One active tooth, arc, slip edge or 2.4-unit movement arrow |
| Accepted change | Primary ink | Solid tab joined to the binding or checked page |
| Failed alternative | `#955858` / `#CE9090` | Crossed notch, broken tooth or lightning bolt, accompanied by a word |
| Checked evidence | Primary ink | Folded slip with embossed seal |
| Physical work | Primary ink | Mechanical odometer that continues through rejected work |

**Color budget.** Keep 85–90% of visible marks neutral. Use one theme-dependent signal accent and reserve the muted error tone exclusively for failure contrast.

**Spatial convention.** Fixed state occupies the lower-left portion of the figure. Tentative work appears above it. The operation occupies the center. Accepted output appears to the right. Stack these positions vertically on narrow screens.

**Quantitative convention.** Dimension lines carry the actual quantities. A large truck and a small slip establish different objects. Their relative illustration sizes must never imply a measured ratio.

### Rendering requirements

- Start with a 320-unit-wide viewBox and variable height.
- Use 16-unit side insets and a minimum 14-unit source label size.
- Require at least 12 rendered pixels per label at mobile width.
- Supply `role="img"`, an accessible title, description and explicit text fills.
- Put the claim in the visible caption.
- Keep text outside silhouettes wherever possible.
- Use grouped ticks and state their scale.
- Reveal every comparison on scroll.
- Exclude decorative animation, hidden steps, horizontal pan traps and grids of labeled rectangles.

The following figure specifications cover all 25 lessons.

### Atlas and pillars

| Note | Opening question | Single pictorial SVG | Worked example and failure boundary |
|---|---|---|---|
| A | If a worker loses, what survives? | A closed ledger remains on the desk while a loose draft is pulled away. Its odometer keeps turning. | The original demonstration charged 840 accounting tokens, including 544 abandoned tokens. That leaves 296 other accounting tokens. Its 92 checks still missed mixed ownership. |
| B | Will eight drafts finish eight times sooner? | A bound prompt fans into eight ribbons through one feed roller. A single output counter spans all exits. | At 4,096 context, serial throughput was 138.501 tokens/s and eight diverse lanes produced 490.223 aggregate tokens/s. The paired median speedup was 3.539×. Single-lane performance was 0.988×. |
| C | What does undo cost if every step rewrites memory? | Six ghost notebooks stand beside a locked original and a seven-notch replay strip. | Six additional 48 MiB snapshots occupy 288 MiB. The listed recovery allocations require 12.208 MiB. The original state remains allocated. |
| D | Could individually correct files belong to the wrong worker? | Two folders have different corner cuts. A loose log from the losing folder catches in the winner’s binding. | The original worker 1 aborted, yet its log accompanied worker 2’s publication. The later ownership test rejects this splice explicitly. |
| E | Can eight readers of one prompt disagree? | Eight styluses encounter a comb of model layers. Only the middle teeth move, producing distinct trails. | A 61,440 B steering table gives 7,680 B per lane. Strength 0.35 produced eight distinct 64-token trajectories. Diversity alone establishes no accuracy gain. |

### Mechanisms

| Note | Opening question | Single pictorial SVG | Worked example and failure boundary |
|---|---|---|---|
| F | Is there space without allocating another cache? | A notched clock-ring with a hatched free semicircle. Eight 64-slot arcs occupy half its available space. | 2,048 allocated positions minus 1,024 visible positions leaves 1,024. Eight drafts of 64 consume 512. The test added zero key/value bytes and used 8,582,488 B of scratch. Check wrap separately. |
| G | Which reader must move when passages shift? | A frozen slab of saved keys faces two tilted query needles. Ghost arcs show the equivalent positive key rotation. | For offsets +24 and +96, counter-rotate the queries. The tested 1,572,864 key bytes stayed unchanged. Maximum output error was 2.421439 × 10⁻⁸ on seeded layer-zero inputs. |
| H | Why spend more bits on recent entries? | A recent ribbon passes through a fine comb with a residual thread. A global ribbon passes through a coarser comb into a spool. | Global storage changes from 10,240 folded bytes per token to 2,240, a factor of 4.57. The 9.14× comparison uses 20,480 unfolded bytes. The GPU comparison used generated tensors. |
| I | Did the test really begin with eight different drafts? | A punch initially cuts each slip after its shared space. Moving the punch one notch preserves each following digit. Pair every probed slip with a control. | The old implementation appended token 236743 eight times. Eight complete two-token suffixes produce 28 distinct pairs. All 128 continuation IDs matched. The separate 512/512 parity result carries no throughput claim. |
| J | If four of seven steps survive, what gets written? | A chip holds a changing row in registers above a locked matrix. A seven-tick replay wheel stops at four. A separate coil holds convolution history. | Replay four accepted updates. At zero acceptance leave the original untouched. Seven times 592,896 B gives 4,150,272 B of log. Add 8,650,752 B for convolution recovery. All eight tested prefix lengths matched. |
| K | How does a worker avoid reading the same token twice? | A bookmark sits between the last inked token and the waiting token. Only missing pages leave on a small cart. | At position 48, token 1337 remains pending in the demo. The separate warm migration transferred 13,822,036 B. The 128 B continuation refers to state that must still be available. |
| L | When can a worker skip moving its entire cache? | A folded proof slip passes through a checker’s stencil. A loaded cache truck waits on another lane. | The wire envelope occupies 32 + 96 + 40 + 64 = 232 B. The checker rejected 105/105 fake printouts. The receiving worker must already possess the relevant premises. |
| M | What happens when another worker changes a file I read? | Two traced copies share a page spine until one pencil edits it. A changed source leaf blocks the second copy at its matching notch. | Median 50-file creation took 341.02 µs on tmpfs and 1,523.96 µs on Btrfs. Stale reads can prevent publication even with disjoint writes. Process recovery leaves power-loss durability open. |
| N | Which side of the decision did the crash hit? | A prepared record hangs from a temporary hook. A fixed hook accepts one hard link. Lightning appears on each side of the decision, with a latch before directory synchronization. | Twenty-two kill points on two filesystems give 44 real process-kill runs. Undo incomplete work before the decision and replay a valid committed record afterward. An uncertain outcome blocks new transactions until recovery. |
| O | Did the additional work buy a better answer? | Eight feed teeth turn an odometer beneath the output ribbons. Rejected fragments also advance it. A separate stopwatch measures elapsed time. | Eight lanes times 128 rows consume 1,024 physical rows. Four complete bursts exhaust 4,096. The 24-second comparison is separate. The offline 6/20 to 7/20 result remains a selection replay. |

Two implementation details must survive illustration.

First, the recurrent verification kernel evolves provisional state in registers while writing its compact update log. Drawing all recovery data inside registers would conceal real storage.

Second, the transaction coordinator uses a synchronized temporary record followed by a no-replace `link()` operation, removal of the temporary name and directory synchronization. Several fault constants retain the word `RENAME`. Draw the actual operation implemented at `282288d2`.

### Sources

| Note | Pictorial SVG | Worked lesson |
|---|---|---|
| P | A three-piece ribbon with its middle segment removed. A carbon mark remains on the final piece. | Moving two positions together by 24 preserves their separation. Removing an intervening word can leave its influence inside later representations. |
| Q | Checkpoint pebbles on a curved path. A fading track and a retained starting pebble show two recovery strategies. | A recorded decay factor of 0.000328 implies a reciprocal of about 3,049. Reversing that factor can magnify error. This is arithmetic about a model update, with no measured thermodynamic claim. |
| R | Two independent stamp arms leave a tick and a cross on the same claim slip. | Two independent evidence bits give four states. The demonstration excluded disputed claim 777 and selected verified claim 1337. A tool execution error supplies no mathematical refutation. |
| S | A lever diverts a pen before it strikes. A later eraser leaves an indentation. | Connect Minsky’s limited reminder to the steering intervention across layers 6–24. Strong steering changed 18/32 output tokens, compared with 0/32 under tiny steering. This tests a steering operator. |
| T | Two ticket reels meet one physical stop pin. Excess tickets extend beyond the allowed budget. | The historical 18/30 union requires 241,002 generated tokens against 184,320 allowed. The excess is 56,682 tokens. This invalidates a naive budget-matched policy claim. |

### Graveyard and reviews

| Note | Pictorial SVG | Worked lesson |
|---|---|---|
| U | A narrow sieve drops teeth from a routing comb. An adjacent compressed page retains an outline of missing detail. | Aggressive recent-window compression produced 92/120 synthetic routing flips against 0/120 for the hybrid. Separately, 64 compact anchors left mean prediction divergence of 1.69048. Preserve optional mechanisms and retire the lossless-default claim. |
| V | A reverse crank jams near a tiny divisor. A clutch returns the mechanism to a saved page. | The repaired CPU comparator passed 468/468 checks and bounded the three-key case at 1000.00008859 against 1000.00008853. Keep it as a comparator. Forward replay became the preferred path. |
| W | A rewind spool tears off a useful line of algebra. A second pencil preserves an incumbent answer. | The tool-free policy tied flat at 14/30 and cost 15.23% more wall time. Unconditional rewind lost problems 08 and 17. Preferring the second branch on a tie lost one terminal task. |
| X | Three rolls of 32 tickets end in torn edges before the required terminator. The flat checker tray stays empty. | Each flat task logged 32/32 unterminated proposals at the length limit. Across the parallel comparison only one of 96 attempts parsed, and that proposal failed verification. |
| Y | Two odometers stop at the same finish line. A search starting from both ends meets in the middle. | The stored method spent 449,535 work units including discovery. A stronger fresh search spent 27,783. Both solved 64/64. The approximately 16.18× disadvantage led to withdrawal of the discovery claim. |

The Graveyard should feel like a set of experiments the reader can understand and challenge. Every retirement must answer what was tried, what failed, what survived and what replaced it.

---

## 5. Four curated reading paths

These paths belong directly on Atlas. Each sequence satisfies the prerequisite ordering.

### Executive tour — 15 minutes

[[Atlas]] → [[Share the start of eight drafts]] → [[Keep a safe way back]] → [[Publish changes from one worker]] → [[Get different drafts from one prompt]]

**Exit question.** Which results could you responsibly quote to someone deciding whether the whole solver is ready?

The reader should distinguish aggregate decoding throughput, recovery storage, transaction correctness and answer quality.

### Silicon kernel deep-dive — 36 minutes

[[Atlas]] → [[Share the start of eight drafts]] → [[Fit drafts into unused cache slots]] → [[Turn the query and leave the keys still]] → [[Why moving text differs from deleting it]] → [[Check that a probe leaves the draft intact]] → [[Spend more bits on recent tokens]] → [[When compression changes predictions]] → [[Keep a safe way back]] → [[Replay only the accepted steps]] → [[What a checkpoint must remember]] → [[Why the team stopped reversing updates]]

**Exit question.** Which writes disappeared, which allocations remained and which measurements used different workloads?

The reader should be able to derive the ring capacity, inverse rotation identity and complete recovery allocation.

### Distributed and transactional systems — 21 minutes

[[Atlas]] → [[Publish changes from one worker]] → [[Resume at the first unread token]] → [[Send a checked result to another worker]] → [[How to combine conflicting reports]] → [[Keep file edits private until they agree]] → [[Recover a decision after a crash]]

**Exit question.** When can another worker rely on the published result after the publishing process dies?

The reader should distinguish a continuation, a transferable proof, a private filesystem transaction and the final publication record.

### Society of Mind and sources — 24 minutes

[[Atlas]] → [[Get different drafts from one prompt]] → [[Compare solvers on equal budgets]] → [[How a reminder can guide a choice]] → [[When a fresh start throws away good work]] → [[Can the best answers fit the budget]] → [[When every flat proposal hit the limit]] → [[When starting from scratch won]]

**Exit question.** What distinguishes a different answer, a complete proposal and a verified improvement?

The reader should understand the motivation for steering, the cost of destructive retries and the importance of a strong competing method.

---

## 6. Socratic critique — six common traps

### Trap 1. Publishing the branch registry as a curriculum

**Would a new reader know what `W3-PII` asks them to understand?**

Use a title such as *Turn the query and leave the keys still*. Introduce the implementation identifier after the reader understands the problem.

Preserve all branch names, commits and superseded revisions in the evidence register. The number of development branches, ledger experiments and teaching notes answers three different questions.

The [campaign ledger](../AUTORESEARCH_LEDGER.md#L28) records twelve experimental and integration entries plus the master build in its final matrix.

### Trap 2. Dividing numbers measured over different work

**Did both timers enclose the same operation?**

The [inverse-rotation audit](round4_final_signoff.md#L253) distinguishes two measurements.

| Measurement | Actual scope |
|---|---|
| 10.240 µs | Two-view flash decoding for one layer, excluding reduction |
| 55.296 µs | Physical rebasing of three 64-token fragments across 25 windowed layers |

Their quotient cannot establish an end-to-end JOIN speedup.

The same discipline applies to 490.223 aggregate tokens/s. A batched throughput measurement leaves the time to a verified solution unanswered.

### Trap 3. Making real allocations disappear from the illustration

**Which bytes were excluded from the headline?**

The [independent storage calculation](round4_final_signoff.md#L187) establishes the following comparison.

| Recovery component | Bytes | MiB |
|---|---:|---:|
| Seven-token recurrent log | 4,150,272 | 3.958 |
| Convolution recovery | 8,650,752 | 8.250 |
| Total deferred recovery | 12,801,024 | 12.208 |
| Six additional snapshots | 301,989,888 | 288.000 |

The 72.76× reduction applies specifically to the recurrent log. The complete listed recovery allocation is 23.59× smaller than the snapshot ring.

The recorded 2.27× speedup is a separate primitive-level measurement. The retained files omit the 135 raw timing observations needed to reconstruct its confidence interval independently.

### Trap 4. Treating a proof witness as a compressed model checkpoint

**Could the recipient resume inference from the 232 B message alone?**

A checked proof allows a suitably prepared worker to reuse a conclusion. A migrated cache supplies model state.

The [Round 4 proof audit](round4_final_signoff.md#L288) distinguishes two historical denominators.

| Transfer | Bytes |
|---|---:|
| Proof witness | 232 |
| Earlier warm migration | 13,819,980 |
| Later warm migration | 13,822,036 |

The later ratio is approximately 59,577.74×. It compares message sizes for different useful operations.

The original seven-stage demonstration also carried three witnesses totaling 696 B and an additional 4,743,168 B recurrent log through a worker socket.

Draw both transfers. Use a sealed proof slip rather than implying a public-key signature.

### Trap 5. Treating old reviews as timeless verdicts

**Which revision earned each claim?**

The vault must preserve the sequence of discovery, failure and repair.

| Subject | Earlier finding | Subsequent evidence | Remaining boundary |
|---|---|---|---|
| ReTree probe | Eight suffixes collapsed to one initial token | Eight complete two-token suffixes, 28 distinct pairs, 128/128 continuation matches and 512/512 exact parity | Exact-only component evidence |
| Linux transactions | Round 2E withheld approval after metadata and directory-error discrepancies | Receipt v6 records closure at `282288d2`, 293/293 Clang checks and 44 process-kill runs | Synthetic cache, compact crash fixture, zero GPU calls |
| Integrated session | Standalone operations cleared for testing | Session smoke records `ok=false`, zero promoted lanes and zero continuation trials | Integrated continuation behavior remains unverified |
| Solver evaluation | Arena interface approved | Flat and parallel diagnostic receipts exist | Full matched-budget performance remains open |

The transaction lesson must explicitly explain the repaired ownership test. The later implementation attempts to seal worker 1’s log into worker 2’s transaction and expects an ownership error.

Its uncertain-decision test also verifies that a new transaction cannot begin until recovery resolves the previous decision.

These are valuable results within the recorded Linux scope. The formal integrated launch hold in the [Round 2E review](c6_round2e_micro_stamp.md#L159) remains part of the historical record.

### Trap 6. Hiding the live mini-canary because it complicates the narrative

**Did a proposed edit reach the checker?**

The live flat diagnostic provides an unusually clear opening lesson.

| Task | Attempts | Unterminated proposals at length limit | Successful parses |
|---|---:|---:|---:|
| `sort_n8` | 32 | 32 | 0 |
| `median_n9` | 32 | 32 | 0 |
| `extrema_n10` | 32 | 32 | 0 |
| **Total** | **96** | **96** | **0** |

Method: count the per-task `attempts` entries in the [flat live receipt](../receipts/c6-arena/mini-canary/raw_t_arm0_flat.json) with `finish=length`, `parse_ok=false` and the unterminated-proposal error.

The [parallel comparison receipt](../receipts/c6-arena/mini-canary/raw_t_arm1_bon.json) adds an important distinction. One proposal parsed successfully, on the sorting task in round 2, lane 6. It failed verification.

The generated flat text was omitted from the retained attempt records. Consequently, “Gemma produced prose instead of edits” remains a plausible explanation requiring a retained transcript. The observed failure is 32/32 incomplete proposals per task.

These diagnostics have hidden grades unset and explicitly identify themselves as mini-canaries. Neither supplies a final campaign ranking.

Put this finding on Atlas as well as in the detailed review lesson.

---

## 7. Evidence register

The following register supplies the exact sources for the node manifest. All paths are relative to the requested blueprint location unless an absolute link is given.

Engine revisions resolve in the [Eureka engine repository](file:///home/omen/worktrees/eureka-minsky-omega/). Lab revisions resolve in the [Minsky-Omega lab repository](file:///home/omen/worktrees/minsky-omega-lab/).

Historical files should retain their Git revision even when the current checkout contains a newer implementation.

For example:

```bash
git -C /home/omen/worktrees/eureka-minsky-omega \
    show 282288d2:host/llb_omega_tx.h
```

### Campaign-level sources

| Key | Evidence | Exact location |
|---|---|---|
| law | [Architecture](../MINSKY_OMEGA_ARCHITECTURE.md), [Campaign ledger](../AUTORESEARCH_LEDGER.md), [Round 4 sign-off](round4_final_signoff.md) | Architecture §§1, 3, 5 and 6. Ledger lines 12–21 and 28–53. |
| build | [Unified build receipt](../receipts/v1-unified/v1_unified_integration_receipt.json) | Engine `8cc5f3bc:host/llb_minsky_omega.h` and `tests/test_minsky_omega_umbrella.c` |
| demo | [Seven-stage demonstration](../receipts/w4-unified-engine/w4_unified_e2e_receipt.json), [ownership review](round4_final_signoff.md#L314) | Lab `3db3b607:omega/w4_unified/test_minsky_omega_v1_e2e.c`, lines 637–654 and 951–980. Publication header `omega/w4_unified/llb_minsky_omega_v1.h`, lines 264–319. |

### Silicon sources

| Key | Evidence | Exact implementation |
|---|---|---|
| batch | [Suffix batching](../receipts/w1-suffix-batch/w1_suffix_batch_receipt.json), [paired audit](round4_final_signoff.md#L109) | Engine `2607ad63:tests/gemma4_suffix_batch.c`, lines 79–105 and 1325–1337. `host/llb_gemma4_suffix_batch.h` |
| steer | [Steering telemetry](../receipts/w1-suffix-batch/w1_suffix_batch_receipt.json) | Engine `2607ad63:host/llb_gemma4_suffix_batch.h`, lines 363–466. `tests/gemma4_suffix_batch.c`, lines 827–859. |
| turn | [Live inverse rotation](../receipts/w3-join-hogwild/w3_inv_qrot_rtx3090_receipt.json) | Engine `ef188c83:tests/test_gemma4_join_hogwild.c`, lines 1314–1463. `host/llb_gemma4_join_hogwild.h`, lines 579–607. Unified `8cc5f3bc:host/llb_kv_view.h`. |
| codec | [RTX comparison](../receipts/w2-turboquant-qjl/w2_qjl_rtx3090_receipt.json), [CPU router ablation](../receipts/w2-turboquant-qjl/w2_qjl_cpu_receipt.json) | Engine `27f44f70:tests/test_gemma4_qjl.c`, lines 1242–1403 |
| tree | [Original CPU result](../receipts/w2-retree-dualgate/w2_retree_cpu_receipt.json), [suffix blocker](round4_final_signoff.md#L60), [later exact result](../receipts/c6-silicon/w2-3-retree/w2_3_retree_exact_rtx3090_receipt.json) | Engine `8cc5f3bc:tests/gemma4_retree_bench.c`, line 1397. Later implementation `793ba6c:tests/gemma4_retree_bench.c`, lines 1454–1486 and 1711–1745. |
| save | [GPU deferred commit](../receipts/w3-gdn-deferred/w3_gdn_deferred_rtx3090_receipt.json), [CPU and storage receipt](../receipts/w3-gdn-deferred/w3_gdn_deferred_cpu_receipt.json) | Engine `2a7bbdf4:host/llb_qwen_gdn_deferred.cuh` and `tests/test_qwen_gdn_unroll.c`, lines 1155–1190 |
| smoke | [Failed session smoke](../receipts/c6-silicon/unit2c-smoke/unit2c_smoke_batch_rtx3090_receipt.json) | Engine `793ba6c:tests/gemma4_minsky_session.c`, lines 1887–2250 |
| inverse | [Selective inverse comparator](../receipts/w2-gdn-unroll/w2_gdn_unroll_cpu_receipt.json) | Engine `aef18b27:host/llb_qwen_gdn_unroll.h` |
| compact | [Compaction CPU receipt](../receipts/w2-attention-matching/w2_am_cpu_receipt.json) | Lab `9f9f670:omega/w2_attention_matching/test_kv_manifold_compact.py` |

The later ReTree JSON contains its exactness counters and model paths. Its own JSON does not serialize the commit or hardware identity. Retain that provenance qualification alongside the campaign’s RTX attribution.

### Distributed and cognitive sources

| Key | Evidence | Exact implementation |
|---|---|---|
| resume | [Continuation and migration receipt](../receipts/w1-continuation-core/w1_continuation_oecp2_receipt.json) | Engine `f90969ed:host/llb_continuation.h` and `8cc5f3bc:host/llb_oecp2.h`, lines 2247–2350 |
| proof | [Proof witness receipt](../receipts/w3-proof-witnesses/w3_proof_witnesses_receipt.json) | Lab `d38dadd1:omega/w3_proof_witnesses/llb_proof_dag.h` and `omega/w3_proof_witnesses/c11_evidence_bridge.py`, lines 654–778 |
| files | [Filesystem transactions](../receipts/w3-world-stm/w3_world_stm_receipt.json) | Engine `3f7eaa8c:tests/test_world_stm_society.c` and `8cc5f3bc:host/llb_world_stm.h`, lines 1056–1275 |
| tx | [Round 2E hold](c6_round2e_micro_stamp.md), [v6 transaction receipt](../receipts/c6-tx/c6_tx_receipt.json), [closure summary](../receipts/c6-tx/SUMMARY.md) | Engine `282288d2:host/llb_omega_tx.h`, lines 3090–3170. [Ownership test](file:///home/omen/worktrees/eureka-minsky-omega-join/tests/test_omega_tx_e2e.c#L364) and [uncertain-decision test](file:///home/omen/worktrees/eureka-minsky-omega-join/tests/test_omega_tx_e2e.c#L1883). |
| replay | [Offline cognition receipt](../receipts/w1-cognition/offline_forensic_replay.json), [forensic summary](../receipts/w1-cognition/OFFLINE_FORENSIC_SUMMARY.md) | Lab `c28f959:omega/w1_cognition/run_offline_forensic_replay.py` and `omega/w1_cognition/minsky_cognition.py`, lines 899 and 942 |
| arena | [Frozen arena plan](../prereg/2026-12-26-c6-power-arena.md), [build receipt](../receipts/c6-arena/c6_arena_build_receipt.json), [earlier review](c6_round2e_micro_stamp.md) | Lab `7535edf8:omega/c6_arena/run.py`, lines 981–1032. [Quality judge](../c6_silicon/judge_quality.py). |
| flat | [Flat diagnostic](../receipts/c6-arena/mini-canary/raw_t_arm0_flat.json), [parallel diagnostic](../receipts/c6-arena/mini-canary/raw_t_arm1_bon.json), [launch log](../receipts/c6-arena/mini-canary/burst_c6_2b.log) | Lab `7535edf8:omega/c6_arena/run.py`, lines 537–548 and 779–783 |
| fresh | [Stage A receipt](../c7_rsi_roof/prototypes/stage_a_c11_receipt.json), [withdrawal ruling](../c7_rsi_roof/astra_reviews/round3_final_signoff.md), [stronger control comparison](../c7_rsi_roof/astra_reviews/round3_raw_astra.md#L507) | [Stage A C11 fixture](../c7_rsi_roof/prototypes/test_c7_stage_a.c#L2998), lines 2998 and 3730 |

### Intellectual sources

| Key | Source reading | Question carried into the local experiment |
|---|---|---|
| geometry | [Classics §4.1](../dossiers/classics_minsky_feynman_math.md#L303), [frontier §§1.1–1.2](../dossiers/frontier_arxiv_twitter.md#L22) | When does a position transformation preserve the answer? |
| history | [Classics §§2.1–2.3](../dossiers/classics_minsky_feynman_math.md#L130) | What information must survive to reverse or reproduce a calculation? |
| logic | [Classics §§3.1–3.3](../dossiers/classics_minsky_feynman_math.md#L225), [frontier §5.2](../dossiers/frontier_arxiv_twitter.md#L136) | Which evidence can merge safely, and which operations must reject conflicts? |
| mind | [Classics §§1.1–1.3](../dossiers/classics_minsky_feynman_math.md#L33), [frontier §3](../dossiers/frontier_arxiv_twitter.md#L76) | Can a limited intervention prevent an unwanted decision? |
| fair | [Ledger baseline corrections](../AUTORESEARCH_LEDGER.md#L12), [Round 4 priorities](round4_final_signoff.md#L382), [arena preregistration](../prereg/2026-12-26-c6-power-arena.md) | Would the proposed policy still win after charging all physical work? |

Three source qualifications deserve explicit mention.

1. The classics dossier identifies a locally mislabeled AIM-430 PDF containing a different conference panel. Do not cite it as Minsky’s original text.
2. The Feynman-inspired trajectory weighting proposed in the dossier remains an intellectual proposal without corresponding campaign validation.
3. Frontier research supplies candidate mechanisms and motivation. Every local performance claim requires its own experiment.

### Snapshot integrity

The following SHA-256 prefixes were recomputed from the inspected artifacts.

| Artifact | SHA-256 prefix |
|---|---|
| Architecture | `3f63a3d92a5c` |
| Autoresearch ledger | `5b64a9ff9b30` |
| Round 4 final sign-off | `7ffd13355479` |
| Round 2E micro-stamp | `275f61d80630` |
| Classics dossier | `3dd6e660972e` |
| Frontier dossier | `07522dd6c45c` |
| ReTree exact receipt | `bb0818fcf28a` |
| Transaction receipt v6 | `c2d5b0bba4ab` |
| Failed session smoke | `4f8769a59af4` |
| Flat mini-canary | `b925bc1f3567` |
| Parallel mini-canary | `3f833e9560b4` |

The campaign was still generating artifacts during inspection. These bindings identify the evidence used here. Historical reviews refer to their own earlier snapshots.

---

## 8. Publication acceptance checklist

Before materializing the vault, apply the following checks.

### Graph correctness

- Exactly 25 Markdown lessons.
- One canonical root.
- Every other note has one parent exactly one level above.
- Reciprocal parent and children metadata.
- Zero unresolved wikilinks.
- Acyclic prerequisite graph.
- All four reading paths executable in prerequisite order.
- Every mechanism and review reachable from Atlas.

### Scientific correctness

- Every number resolves to a receipt field, review calculation or explicit derivation.
- Every hardware claim identifies whether the inputs were generated, seeded or produced by actual inference.
- Every speed comparison identifies its baseline and timed operation.
- Every memory comparison distinguishes additional allocation, total recovery allocation and bytes moved.
- Every rejected policy carries a quantitative reason.
- Every historical hold remains visible alongside subsequent corrective evidence.
- Every proposed source mechanism remains distinguishable from a demonstrated implementation.

Apply the [Verdict Gates v2](file:///home/omen/agent-lib/entries/verdict-gates-v2.md), [tolerance doctrine](file:///home/omen/agent-lib/TOLERANCE-DOCTRINE.md) and [Elpis margins](file:///home/omen/lab/fabric/runs/wave-best/RULES-BETTER/ELPIS-MARGINS.md). Exact replay and approximate numerical changes have different acceptance contracts. Record near-tie flips and paired evidence under the original preregistration.

### Reader comprehension

A first-time reader should be able to answer these questions without an external glossary.

1. Why can eight drafts occupy spare cache positions?
2. Why can moving a query preserve attention while deleting earlier text changes the result?
3. Why does 3.958 MiB of log require 12.208 MiB of total recovery storage?
4. What can a receiving worker establish from a 232 B witness?
5. How does the coordinator prevent a losing worker’s log from entering a winning transaction?
6. What happens when a process dies after publication but before directory synchronization?
7. Why do eight distinct drafts provide insufficient evidence of eight useful solutions?
8. What did the live mini-canary actually demonstrate?

### Visual verification

Each future SVG should pass the technical-explainer geometry audit at desktop 1440 × 900 and mobile 390 × 844, in both paper and dark themes.

Require zero overlaps, clipped labels, stroke-crossed text, horizontal pan traps and unreadable foreground colors. Inspect screenshots independently.

This deliverable specifies the illustrations and their validation criteria. It does not claim that the future SVGs have already been rendered or browser-tested.

## SUMMARY

Build **25 independently understandable lessons** around one governing question about what survives speculative work.

| Level | Notes |
|---|---:|
| Atlas | 1 |
| Pillars | 4 |
| Mechanisms | 10 |
| Sources | 5 |
| Graveyard and reviews | 5 |
| **Total** | **25** |

The proposed structure has 24 canonical containment edges and 26 verified acyclic prerequisite edges. Four reading paths cover every lesson.

The most important editorial decision is to keep the successful hardware measurements and unsuccessful solver diagnostics equally visible. Eight drafts can produce substantially more tokens per second while a live solver still fails to submit a complete edit.

The next claim to earn is a verified improvement under equal budgets.
