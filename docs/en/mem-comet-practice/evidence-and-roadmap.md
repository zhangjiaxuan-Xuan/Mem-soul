# Evidence and Roadmap

**Date:** 2026-08-01  
**Source implementation:** Soul repository

This document separates measured facts from hypotheses and turns the practice
theory into a staged longmem program. It is intentionally conservative: an
experiment that shows cache continuation is not counted as proof of longmem.

## 1. Current evidence from Soul

### 1.1 Runtime workspace

Qwen3.5-4B can append new visual inputs to one hybrid cache without recomputing
the complete transcript. The five-minute monocular experiment reached 17,423
cache tokens, and the hybrid layers remained active. This supports the use of
Qwen's cache as a within-session working state.

It does not provide persistence, searchable semantics, or behavioral influence
after process restart. The cache is therefore not the longmem store.

### 1.2 External memory can alter a new session

The two-session spontaneous associative-memory prototype wrote 31 real visual
episodes in one process. In a fresh process and fresh Qwen cache, all 31
deterministic same-frame probes changed under memory activation; the activation
field covered 27 distinct traces. A green object cue reactivated a prior
green-object episode.

This is evidence that an external persistent memory can alter a later model
observation without a direct “remember this” request. It is not yet evidence of
better truthfulness: a whistle scene was once confused with a nearby headphone
trace. The next experiment must test cue specificity and contradiction handling.

### 1.3 Continuous live perception

MiniCPM-o-4.5-AWQ was run on one RTX 5080 with an Orin camera stream. The
five-minute test processed 1,498 frames at 4.986 Hz, made 300 decisions at
0.999 Hz, executed 40 sliding-window evictions, and peaked at 9.14 GB. The
model stayed silent under a production prompt. A forced-description diagnostic
produced text fragments across consecutive visual units, demonstrating live
state continuation.

This establishes the sensor front-end and a listen/speak gate. It does not show
that an old event changes behavior after the live cache is evicted.

### 1.4 Failure modes that shape the theory

- Qwen visual self-looping can turn a wrong task hypothesis into a repeated
  attractor.
- A side-by-side stereo image can be interpreted as a “find the difference” task
  without explicit sensor semantics.
- External memory can change attention while also producing false associations.
- A 5 Hz visual stream with an 8k-token sliding window only provides a bounded
  working horizon, not long-term persistence.

These failures require source-grounded events, bounded activation, competition,
refractory periods, contradiction evidence, and an explicit separation between
thinking, evidence, and memory reinforcement.

## 2. Current implementation boundary

Already available:

- Orin `ubuntu` capture and Tailscale/SSH transport;
- MiniCPM-o live visual loop on one RTX 5080;
- Qwen3.5-4B cache continuation experiments;
- a small decay/competition/refractory associative activation field;
- a two-session persistent-memory prototype;
- Soul's dynamic-understanding documents and reproducible logs.

Not yet a formal system:

- no stable `mem_comet` package;
- no versioned episode schema or migration;
- no evidence/outcome-gated writer;
- no disposition state runtime;
- no passive activation API separated from explicit retrieval;
- no vector-RAG and binary-intervention baselines in one harness;
- no behavioral evaluation fixture;
- no live-to-Qwen longmem bridge;
- no process recovery, service mode, or long-duration soak test.

## 3. First implementation slice

The first slice should not attempt the full Mem-Comet manifold. It should make
the central causal claim measurable with simple storage.

### Step 0: freeze the vocabulary

Use four explicit record types:

```text
EvidenceEvent -> EpisodicTrace -> ActivationState -> DispositionState
```

Keep `activation`, `access`, and `reinforcement` as separate fields and events.
Do not use the overloaded word `clarity` for truth, strength, and availability.

### Step 1: JSONL episode store

Implement append-only JSONL for the first fixture. Each record should include:

```json
{
  "trace_id": "...",
  "episode_id": "...",
  "created_at": "...",
  "context": {},
  "observation": {},
  "action": {},
  "outcome": {},
  "source": {},
  "confidence": 0.0,
  "strength": 0.0,
  "context_scope": [],
  "support_ids": [],
  "contradiction_ids": []
}
```

JSONL is intentionally replaceable. It provides auditability before SQLite,
FAISS, or a learned embedding is justified.

### Step 2: deterministic activation runtime

Use a small deterministic embedding fixture first. On every observation:

1. compute a cue match;
2. seed a bounded active set;
3. propagate one or two association hops;
4. decay and apply refractory/competition;
5. emit `implicit_bias` and `conscious_candidates` separately;
6. write an activation trace for audit.

### Step 3: disposition and behavior adapter

Represent dispositions as inspectable weighted tendencies. Feed them into a
small action scorer around a fake policy before connecting Qwen. The adapter
must support:

- no-memory mode;
- explicit packet-only mode;
- implicit-bias-only mode;
- combined mode;
- disabling reinforcement and decay independently.

This isolates the research variable from language-model prompt variance.

### Step 4: controlled cross-session fixture

Use two contexts and two actions:

```text
C1: repeated evidence supports A over B
C2: repeated evidence supports B over A
```

Reset the process between conditioning and probe. Probe full cues, partial cues,
similar foils, and reversal evidence without asking for a memory report.

Required baselines:

1. no memory;
2. full history/context;
3. ordinary vector-RAG top-k;
4. binary memory intervention;
5. episodic-only Soul;
6. episodic + activation + disposition Soul.

### Step 5: connect recorded visual evidence

Only after the synthetic fixture is discriminative should recorded Orin frames
be converted into evidence events. Run the event extractor sequentially on the
single GPU, keep MiniCPM-o and Qwen separate, and preserve frame IDs and model
outputs as provenance. Do not write free-form model thinking directly into
longmem.

## 4. Evaluation metrics

Primary metrics:

- **behavior shift:** change in action/attention probability under matched
  current input;
- **cue latency:** time or frames until the disposition affects behavior;
- **cross-session persistence:** effect after Qwen cache reset;
- **context specificity:** correct cue versus visually similar foil;
- **reversal time:** trials needed to suppress an old disposition after verified
  contradictory outcomes;
- **implicit/access split:** behavior change with and without a visible memory
  packet;
- **false-attractor rate:** incorrect behavior caused by a plausible old trace.

Secondary diagnostics:

- memory QA accuracy;
- activation rank and hop depth;
- packet token cost;
- write rate and duplicate rate;
- memory lifetime and active-set size;
- live-front-end latency.

Recall@K is useful as a diagnostic, but it is not the primary success criterion.

## 5. Recommended execution order

1. Agree on the central claim and terms in
   `perception-triggered-dispositional-memory.md`.
2. Implement the JSONL schema and deterministic activation fixture.
3. Add the six baselines and cross-session behavior tests.
4. Add outcome-gated reinforcement, contradiction, and reversal.
5. Connect the recorded visual event stream.
6. Run the same ablations with Qwen as the behavior model.
7. Only then return to live Orin input and measure end-to-end latency.
8. Treat learned gates, graph databases, and latent integration as later
   experiments, not prerequisites.

With one RTX 5080, Qwen and MiniCPM-o should run sequentially during this
program. A second GPU would enable parallel live perception and deep
consolidation, but is not required to test the core theory.

## 6. Research claim discipline

The first small-conference paper should claim only what the ablations support:

```text
passive cue activation + persistent disposition
can cause measurable cross-session behavior changes
under bounded, auditable memory dynamics
```

It should not claim human-like recall, consciousness, a biological hippocampus,
or that a live KV cache itself is longmem.
