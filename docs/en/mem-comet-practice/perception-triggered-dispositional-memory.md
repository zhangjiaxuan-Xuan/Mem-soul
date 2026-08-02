# Perception-Triggered Dispositional Memory

**Practice branch:** Mem-Comet / Soul  
**Version:** v0.1 practice theory  
**Date:** 2026-08-01  
**Status:** falsifiable research hypothesis, partially supported by Soul experiments

## 1. Why this branch exists

The original Mem-Comet theory describes a dynamic memory manifold: external
observation lands in a perceptual space, a local comet field supplies related
information, a post-perception center is written back, and behavior changes the
next observation. It is intentionally broad.

Soul experiments add a narrower question:

> Can a continuously observing agent acquire a persistent behavioral disposition
> from passive experience, so that a later perceptual cue changes what it attends
> to, expects, says, or does without an explicit request to remember?

This question is more specific than “can the agent answer a question about the
past?” It also separates the useful long-term mechanism from the storage medium.
SQLite, JSONL, vectors, or a graph are implementation choices. The theory is
about how a persistent memory state enters the perception-action loop.

## 2. Central claim

The central practice-derived claim is:

> Long-term memory can influence behavior before it becomes an explicit verbal
> recollection. Current multimodal perception passively activates related
> episodic traces; graded activation accumulates into a slowly changing
> disposition state; only activation above an access threshold is expanded into
> an explicit memory packet.

The distinction is essential:

```text
activation != explicit access != reinforcement
```

- **Activation:** a stored trace becomes relevant to the current perceptual
  state.
- **Access:** the trace is admitted to the model's explicit working context and
  can be reported or reconstructed.
- **Reinforcement:** new evidence or an outcome increases the trace's future
  influence.

A trace may be activated below the access threshold and still change action
  ranking, attention allocation, expected outcomes, or the probability of
  speaking. A trace must not be reinforced merely because the system repeatedly
  imagined or retrieved it.

## 3. State variables

At time (t), the runtime maintains four distinct objects:

\[
E_t = \text{episodic evidence},\qquad
A_t = \text{active trace field},
\]
\[
D_t = \text{disposition state},\qquad
W_t = \text{model working state}.
\]

`E_t` contains time-stamped, source-grounded observations and outcomes. `A_t`
is short-lived and cue-driven. `D_t` is a slower state containing habits,
expectations, preferences, aversions, familiar procedures, and open commitments.
`W_t` is the current model context/cache; it is not the long-term store.

The desired loop is:

```text
continuous observation
  -> evidence event
  -> passive activation
  -> disposition update
  -> behavior influence
  -> outcome evidence
  -> consolidation
```

## 4. Minimal dynamics

Let (z_t) be the current multimodal cue in the memory space and (m_i) a
stored episodic trace. The initial activation is:

\[
a_i^{(0)}(t)=
\operatorname{match}(z_t,m_i)\,
s_i\,q_i\,c_i(t)\,r_i(t)
\]

where (s_i) is trace strength, (q_i) is evidence clarity, (c_i(t)) is
context fit, and (r_i(t)) is a recency or availability prior. A bounded
associative update is:

\[
a_i(t+1)=
\operatorname{clip}\left(
\rho a_i(t)+\beta u_i(t)+
\eta\sum_j A_{ji}\phi(a_j(t))-
\kappa\,\operatorname{competition}_i-
\gamma\,\operatorname{refractory}_i,
0,1\right).
\]

The field is deliberately bounded. Decay, competition, a refractory period,
limited hop depth, and a global activation budget prevent one mistaken trace
from becoming an unlimited attractor.

The disposition state is slower:

\[
D_{t+1}=\lambda_DD_t+
\sum_i h(a_i(t),e_t,o_t)\,v_i,
\qquad 0\leq\lambda_D<1,
\]

where (v_i) is the behavioral implication of a trace and (h) is an update
gate. In the first implementation, (D_t) can be a small, inspectable vector
or a collection of weighted disposition records. It does not need a learned
latent layer.

The behavior model sees the current observation and disposition:

\[
\operatorname{score}(a\mid o_t,D_t)=
\operatorname{base}(a\mid o_t)+
g(o_t,D_t)\,\operatorname{bias}(a,D_t).
\]

The first term preserves the no-memory model. The second term is the measurable
behavioral effect of longmem. Explicit access is thresholded separately:

\[
\max_i a_i(t)>\theta_{\mathrm{access}}
\Rightarrow
\text{emit a bounded Memory Packet into }W_t.
\]

Below that threshold, (D_t) can still affect behavior without producing a
memory sentence.

## 5. Memory formation and correction

Every frame must not become a long-term memory. The live stream first becomes a
grounded evidence event:

```json
{
  "time": "...",
  "observation": "...",
  "entities": [],
  "change": "...",
  "source_frames": [],
  "confidence": 0.0,
  "prediction_error": 0.0
}
```

An event can update a trace or disposition only when there is support from one
or more of:

- repeated independent observations;
- a confirmed action outcome;
- a later observation that verifies the prediction;
- an explicit user correction.

Model thinking, self-description, or a memory packet that merely repeats an old
trace is not independent evidence. This rule is required because Soul's visual
thinking experiments showed that a mistaken interpretation can become a
self-reinforcing attractor when the model's own output is fed back as truth.

Contradictory evidence should lower context-specific confidence, add a
counterexample, or split a trace. It should not silently overwrite a clear
episode.

## 6. Relation to Mem-Comet

The practice theory does not replace the original equations. It gives them a
testable runtime interpretation:

| Original Mem-Comet term | Practice interpretation |
| --- | --- |
| Perceptual landing | Encode a live observation into a grounded cue/event |
| Comet field | Recent working context plus currently active memory traces |
| Relatedness retrieval | Seed selection for passive activation, not an agent tool call |
| Post-perception center | Current evidence combined with active disposition |
| Center write | Evidence-gated episode/trace update |
| Decay and boundary | Availability and disposition decay with bounded capacity |
| Behavior model | Policy whose action/attention scores receive memory bias |
| Second-order trace | A later confirmed reactivation or reinterpretation |

The original Mem-Comet theory allows a continuous memory manifold. The practice
branch adds a strict claim boundary: only the behavior-changing, cue-triggered
part is currently targeted for implementation and evaluation.

## 7. What is and is not the novelty

“Silent automatic recall” alone is not a sufficient novelty claim. Recent agent
memory work already studies selective intervention, proactive extraction,
multimodal consolidation, and behavior changes caused by memory management.
The defensible working novelty is the combination of:

1. task-free, continuous multimodal cueing;
2. passive graded activation before explicit recall;
3. a persistent disposition state that changes behavior even when no memory text
   is injected;
4. outcome-gated reinforcement and reversal under contradictory evidence;
5. evaluation by causal behavior change, not only historical QA.

This is a working research position, not a claim that the complete mechanism is
unprecedented. A formal paper must include stronger literature comparison and
the baselines in the accompanying roadmap.

## 8. Falsifiable predictions

The theory predicts that, after repeated conditioning:

1. a partial perceptual cue changes action or attention distribution without a
   memory question;
2. the effect is stronger for context-matching cues than for visually similar
   foils;
3. the effect survives a process restart but not deletion of persistent traces;
4. disposition influence decays gradually rather than disappearing after one
   context window;
5. confirmed reversal reduces the old bias faster than uncorrelated exposure;
6. suppressing passive activation removes the behavioral effect even if the
   same memory documents remain available to an explicit retrieval tool.

If these predictions fail against no-memory, ordinary vector-RAG, and binary
intervention baselines, this theory should be narrowed rather than protected by
additional prompt rules.

## 9. Boundary conditions

This theory does not claim:

- consciousness or human-equivalent episodic memory;
- that a model vision encoder is a biological hippocampus;
- that Qwen or MiniCPM-o's KV cache is persistent longmem;
- that every activated trace should be verbalized;
- that a larger memory store automatically gives better behavior;
- that a single live-camera demonstration proves long-term learning.

The first useful implementation can remain JSONL plus a small in-memory
activation field. The research contribution, if supported, will come from the
runtime semantics and behavioral ablations, not from the database technology.
