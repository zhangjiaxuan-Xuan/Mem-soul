# Mem-soul

Mem-soul is an idea archive about dynamic long-term memory: memory as a living
system that is continuously written, locally retrieved, softly forgotten, and
reshaped by experience.

> This is not a rigorous academic publication. It is an exploratory archive for
> preservation, discussion, inspiration, and possible collaboration.

## The Core Intuition

Most memory systems are treated like static vector databases: write something,
retrieve top-k neighbors, maybe delete old entries. Mem-soul explores a different
picture:

**long-term memory is a continuous dynamical field.**

The memory store is always being updated by the external stream and the usage
layer:

$$
o(t) \rightarrow U(t) \rightarrow
\left(x^{(1)}(t),x^{(2)}(t),K(t)\right)
\rightarrow \mathcal{M}(t)
$$

The subtle point is that forgetting is not modeled as a simple low-score rule.
Instead, each memory survives or disappears according to its position inside a
dynamic Gaussian-like memory body:

$$
\mathcal{E}_i(t)=
\left(z_i(t)-\bar z_t\right)^\top
\bar\Sigma_t^{-1}
\left(z_i(t)-\bar z_t\right)
$$

$$
\mathcal{E}_i(t) > R_t^2
\Rightarrow
M_i(t) \rightarrow \Omega_{\mathrm{free}}(t)
$$

This makes forgetting a unified dynamic boundary, not a separate mixture of
"weak memory" and "far from center" heuristics.

## Why This Might Be Interesting

- Memory is not read-only: every time step writes something back into the memory
  system.
- Retrieval is local and task-dependent through a dynamic $K(t)$, rather than a
  fixed global top-k.
- Natural sensory content and processed semantic/action content are updated
  differently: replace for blurry natural information, filter-and-stitch for
  processed temporal chains.
- Repeated use lowers the forgetting factor, but does not make memory immortal:

$$
\lambda_i(t)
=
\lambda_{\min}
+
\left(\lambda_i(0)-\lambda_{\min}\right)
(1+N_i(t))^{-\beta_\lambda}
$$

- The value-note explores whether "value" can emerge from memory stability,
  clarity, assimilability, retrievability, continuity, novelty, conflict, and
  decay risk rather than being injected as an external reward.

## Main Documents

English versions:

- `docs/en/mem-base-concept.md`: closed-loop dynamic Gaussian memory concept.
- `docs/en/mem-base-simple.md`: minimal implementable dynamic memory model.
- `docs/en/mem-base-value.md`: value concepts emerging from memory dynamics.
- `docs/en/mem-new-multimodal.md`: multimodal minimal-memory extension.

Chinese versions:

- `docs/zh-CN/mem-base-concept.md`
- `docs/zh-CN/mem-base-simple.md`
- `docs/zh-CN/mem-base-value.md`
- `docs/zh-CN/mem-new-multimodal.md`

## Chinese README

See `README.zh-CN.md`.

## License

This project is released under the MIT License. See `LICENSE`.
