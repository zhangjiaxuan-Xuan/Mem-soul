# Mem-soul

Mem-soul is an idea archive about dynamic long-term memory.

This is not a formal academic publication. It is a public archive of ideas,
notes, and intuitions. The goal is to preserve the direction, let interested
people read it quickly, and maybe find collaborators who want to turn some of
the ideas into working systems.

## The Idea in Plain Words

Most memory systems are treated like static databases: store something, search
for similar items, and delete old entries when needed.

Mem-soul explores a different picture:

**memory as a living system.**

In this view, memory is always changing. Every moment writes something back into
the memory store. Retrieval is local and task-dependent. Forgetting is not just
"this item has a low score"; it is more like a memory drifting outside the
current shape of the whole memory system.

The interesting part is that memory, retrieval, writing, clarity, decay, and
value may all be connected. A memory that is stable, clear, easy to connect with
other memories, and repeatedly used should decay more slowly. But it should not
become immortal. It should still slowly change with the whole system.

## Why It Might Matter

- It treats long-term memory as a continuous process, not just a vector store.
- It separates natural sensory memory from processed semantic or action memory.
- It suggests that repeated use can make memory more stable without freezing it.
- It explores whether something like "value" can emerge from memory stability,
  clarity, continuity, novelty, conflict, and decay risk.
- It gives a possible direction for building agents with richer long-term memory.

## Documents

English versions:

- `docs/en/mem-base-concept.md`: full dynamic memory concept.
- `docs/en/mem-base-simple.md`: simplified minimal version.
- `docs/en/mem-base-value.md`: value concepts emerging from memory.
- `docs/en/mem-new-multimodal.md`: multimodal memory extension.
- `docs/en/mem-comet-practice/`: practice-derived Mem-Comet theory from the
  Soul implementation and experiments; this branch does not rewrite the
  original `docs/en/mem-comet.md`.

Chinese versions:

- `docs/zh-CN/mem-base-concept.md`
- `docs/zh-CN/mem-base-simple.md`
- `docs/zh-CN/mem-base-value.md`
- `docs/zh-CN/mem-new-multimodal.md`
- `docs/zh-CN/query-adaptive-self-descriptive-memory-graph.md`: a Chinese
  theory draft of the Query-Adaptive Self-Descriptive Memory Graph (QASDMG),
  where repeated retrieval paths reshape the access graph and compile useful
  multi-hop associations into auditable shortcuts.

## Chinese README

See `README.zh-CN.md`.

## License

This project is released under the MIT License. See `LICENSE`.
