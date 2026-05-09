# Dynamic Gaussian-Tending Long-Term Memory Model

This document is an English archive version of the original Chinese idea note.
It describes a closed-loop memory module where long-term memory is treated as a
continuous dynamical system rather than a fixed database.

## Core Idea

The memory store is updated at every time step:

$$
o(t) \rightarrow U(t) \rightarrow (x^{(1)}(t), x^{(2)}(t), K(t)) \rightarrow \mathcal{M}(t)
$$

Here, $o(t)$ is the external information stream, $U(t)$ is the usage layer,
$x^{(1)}(t)$ represents natural sensory information, $x^{(2)}(t)$ represents
processed information, and $K(t)$ is the dynamic retrieval count.

The memory store is not forced into a standard normal distribution. Instead, it
weakly tends toward a dynamic Gaussian-like shape through local retrieval,
continuous writing, exponential decay, plateauing forgetting factors, and a
dynamic forgetting boundary.

## Single Memory State

Each memory slot keeps a state such as:

$$
M_i(t)=
\left\{
z_i(t),
C_i^{(1)}(t),
C_i^{(2)}(t),
\lambda_i(t),
\Sigma_i(t),
n_i(t),
b_i(t)
\right\}
$$

where $z_i(t)$ contains memory position, priority, and clarity-related latent
variables.

## Dynamic Distribution

At a macro level, the memory store is approximated as a truncated dynamic
Gaussian plus a free blank region:

$$
p_{\mathcal{M},t}(z)
\approx
\alpha_t
\left[
\mathcal{N}(z;\bar z_t,\bar\Sigma_t)
\right]_{\mathcal{E}_t(z)\leq R_t^2}
+
(1-\alpha_t)U(\Omega_{\mathrm{free}}(t))
$$

The survival energy is:

$$
\mathcal{E}_i(t)=
(z_i(t)-\bar z_t)^\top
\bar\Sigma_t^{-1}
(z_i(t)-\bar z_t)
$$

Forgetting is therefore treated as crossing one unified dynamic boundary:

$$
\mathcal{E}_i(t)>R_t^2
$$

## Retrieval and Writing

Retrieval is local and uses a dynamic $K(t)$ instead of a global fixed top-k.
Every time step must also write into memory; there is no pure read-only state.

Natural sensory information is mainly updated through replacement, while
processed information is updated through a filter-and-stitch mechanism so that
language, action, plan, and semantic transitions can form continuous chains.

## Developmental Prior

The extended part of the note adds a developmental prior: simple and highly
assimilable sensory structures should stabilize earlier, while complex symbolic
or cross-modal structures become stable only after lower-level support is
available.

This file is an archive translation. The Chinese version in `docs/zh-CN/`
contains the fuller original derivation.
