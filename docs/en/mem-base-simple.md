# Minimal Dynamic Gaussian Memory

This is an English archive version of the simplified memory model note.

The purpose of this version is to reduce the full theory into a first
implementable model, called Minimal Dynamic Gaussian Memory, or MDGM.

## Kept Mechanisms

The minimal version keeps six mechanisms:

- dynamic Gaussian tendency
- local dynamic top-$K$ retrieval
- writing at every time step
- separate updates for natural and processed information
- logarithmic plateauing of the forgetting factor
- a developmental prior

## Memory State

Each memory is reduced to:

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

The global memory state keeps:

$$
m_t,\quad \sigma_t^2,\quad B_t
$$

where $m_t$ is the memory center, $\sigma_t^2$ is the memory scale, and $B_t$
is the dynamic forgetting boundary.

## Boundary

The full energy boundary is simplified to:

$$
D_i(t)=
\frac{|\mu_i(t)-m_t|^2}{\sigma_t^2+\epsilon}
$$

A memory survives if:

$$
D_i(t)\leq B_t
$$

and is forgotten if:

$$
D_i(t)>B_t
$$

## Retrieval

Local retrieval uses a Gaussian kernel over the nearest dynamic set
$\mathcal{K}_t$:

$$
p_i(t)=
\frac{
e^{-\frac{d_i(t)}{2\sigma_t^2}}
}{
\sum_{j\in\mathcal{K}_t}
e^{-\frac{d_j(t)}{2\sigma_t^2}}
}
$$

## Update Policy

If the input is not similar to existing memory, a new memory is created. If it
is similar enough, the existing memory is updated.

Natural information is replaced when the old version is blurry. Processed
information is filtered and stitched to preserve temporal continuity.

## Forgetting Factor

Repeated retrieval and writing reduce forgetting speed, but memory never becomes
immortal:

$$
\lambda_i(t)
=
\lambda_{\min}
+
(\lambda_0-\lambda_{\min})(1+n_i(t))^{-\beta}
$$

This file is an archive translation. The Chinese version in `docs/zh-CN/`
contains the fuller original note.
