# Minimal Dynamic Memory for Multimodal Inputs

This is an English archive version of the multimodal minimal-memory note.

The note follows the same Occam-style simplification as MDGM: the full theory is
not directly turned into a large algorithm. Instead, the first implementation
should keep only the mechanisms that are easiest to validate.

## Core Mechanisms

- dynamic Gaussian tendency
- local dynamic top-$K$ retrieval
- mandatory writing at every time step
- separate update rules for natural sensory information and processed
  information
- logarithmic plateauing of forgetting factors
- a developmental prior from basic information toward complex information

## Minimal Memory Slot

$$
M_i(t)=
\left\{
\mu_i(t),
C_i^{(1)}(t),
C_i^{(2)}(t),
q_i(t),
\lambda_i(t),
n_i(t)
\right\}
$$

Here, $C_i^{(1)}(t)$ stores natural sensory information and $C_i^{(2)}(t)$
stores processed information such as language, action, planning, semantic state,
or behavioral transition.

## Dynamic Boundary

The model uses:

$$
D_i(t)=
\frac{|\mu_i(t)-m_t|^2}{\sigma_t^2+\epsilon}
$$

and forgets memory when:

$$
D_i(t)>B_t
$$

## Multimodal Update Intuition

Natural information can be replaced by a similar clearer observation. Processed
information is filtered and stitched so that behavioral and semantic continuity
is preserved.

## Developmental Prior

The system first stabilizes simple sensory structures, then uses that stability
to slow the decay of more complex multimodal structures.

This file is an archive translation. The Chinese version in `docs/zh-CN/`
contains the fuller original note.
