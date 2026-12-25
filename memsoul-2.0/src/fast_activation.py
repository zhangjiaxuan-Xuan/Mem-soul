"""Vectorized activation-core routines for batched episode/time data.

These implementations replace the per-episode Python loops used by E53/E59:
  - HMM-EM forward/backward and weighted ridge over all episodes at once;
  - causal HMM filter targets over all episodes/time steps;
  - batched GRU router with gates for all time steps;
  - batched residual online adaptation.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def fit_hmm_em_fast(
    X, Y, K=3, gamma=200.0, stay=0.8, ridge=1e-2, iters=20, W0=None
):
    """Batched HMM-EM. X: (E,T,D), Y: (E,T,O) -> W (K,O,D), last posterior."""
    E, T, D = X.shape
    O = Y.shape[-1]
    device = X.device
    if W0 is None:
        W = torch.randn(K, O, D, device=device) * 0.3
    else:
        W = W0.clone()
    Tmat = torch.full((K, K), (1.0 - stay) / (K - 1), device=device)
    Tmat.fill_diagonal_(stay)
    logT = torch.log(Tmat + 1e-8)
    post = torch.zeros(E, T, K, device=device)
    eye = torch.eye(D, device=device)
    for _ in range(iters):
        with torch.no_grad():
            pred = torch.einsum("etd,kod->etko", X, W)
            errs = ((Y[:, :, None, :] - pred) ** 2).mean(-1)
            emit = -gamma * errs
            alpha = torch.zeros(E, T, K, device=device)
            beta = torch.zeros(E, T, K, device=device)
            alpha[:, 0] = emit[:, 0] - math.log(K)
            for t in range(1, T):
                alpha[:, t] = emit[:, t] + torch.logsumexp(
                    alpha[:, t - 1][:, :, None] + logT[None, :, :], dim=1
                )
            for t in range(T - 2, -1, -1):
                beta[:, t] = torch.logsumexp(
                    logT[None, :, :]
                    + (emit[:, t + 1] + beta[:, t + 1])[:, None, :],
                    dim=2,
                )
            post = torch.softmax(alpha + beta, dim=-1)
            w = post.reshape(-1, K)
            Xf = X.reshape(-1, D)
            Yf = Y.reshape(-1, O)
            XTX = torch.einsum("nd,ne,nk->kde", Xf, Xf, w)
            XTY = torch.einsum("nd,no,nk->kdo", Xf, Yf, w)
            W = torch.linalg.solve(
                XTX + ridge * eye[None, :, :], XTY
            ).transpose(-1, -2)
    return W, post


def hmm_filter_targets_fast(X, Y, W, gamma=200.0, stay=0.8):
    """Causal filter targets f_t=p(mode_t|y_<t) for all episodes/time steps."""
    E, T, D = X.shape
    K = W.shape[0]
    device = X.device
    Tmat = torch.full((K, K), (1.0 - stay) / (K - 1), device=device)
    Tmat.fill_diagonal_(stay)
    f = torch.ones(E, K, device=device) / K
    targets = torch.zeros(E, T, K, device=device)
    for t in range(T):
        targets[:, t] = f
        pred = torch.einsum("ed,kod->eko", X[:, t], W)
        errs = ((Y[:, t][:, None, :] - pred) ** 2).mean(-1)
        post = f * torch.softmax(-gamma * errs, dim=-1)
        post = post / (post.sum(-1, keepdim=True) + 1e-8)
        f = post @ Tmat
    return targets


class GRURouterFast(nn.Module):
    def __init__(self, H, K, input_dim=5):
        super().__init__()
        self.gru = nn.GRU(input_dim, H, batch_first=True)
        self.gate = nn.Linear(H, K)

    def forward(self, X):
        out, _ = self.gru(X)
        return torch.softmax(self.gate(out), dim=-1)


def train_router_fast(W, X, Y, targets, router, epochs=100, lr=0.05, lambda_aux=0.01):
    """Batched router training with prediction MSE + causal-filter CE."""
    opt = torch.optim.Adam(router.parameters(), lr=lr)
    Wd = W.detach()
    for _ in range(epochs):
        opt.zero_grad()
        g = router(X)
        expert_pred = torch.einsum("etd,kod->etko", X, Wd)
        pred = (g.unsqueeze(-1) * expert_pred).sum(2)
        loss = ((pred - Y) ** 2).mean()
        aux = -(targets * torch.log(g + 1e-8)).sum(-1).mean()
        (loss + lambda_aux * aux).backward()
        opt.step()


def eval_residuals_fast(base_pred, W, router, X, Y, eta=0.05):
    """Batched evaluation of T-only, T+shared, T+local, local-only.

    residual/online updates are sequential in time but vectorized across
    episodes and modes.
    """
    E, T, _ = X.shape
    K = W.shape[0]
    device = X.device
    gates = router(X).detach()
    base = base_pred.detach()
    P = {name: torch.zeros_like(base) for name in ("T_only", "T_shared", "T_local", "local_only")}
    P["T_only"] = base.clone()
    # Residuals are per episode; initialize per mode.
    R_local = torch.zeros(E, K, 2, 5, device=device)
    R_shared = torch.zeros(E, 2, 5, device=device)
    Wl = W.detach().unsqueeze(0).expand(E, K, 2, 5).clone()
    for t in range(T):
        phi = X[:, t]  # E,5
        g = gates[:, t]  # E,K
        # T + local
        e_local = torch.einsum("ekod,ed->eko", R_local, phi)
        P["T_local"][:, t] = base[:, t] + (g.unsqueeze(-1) * e_local).sum(1)
        # local-only (EM experts + online)
        e_only = torch.einsum("ekod,ed->eko", Wl, phi)
        P["local_only"][:, t] = (g.unsqueeze(-1) * e_only).sum(1)
        # T + shared
        e_shared = torch.einsum("eod,ed->eo", R_shared, phi)
        P["T_shared"][:, t] = base[:, t] + e_shared
        if t == T - 1:
            break
        # update after observing y_t
        err_local = Y[:, t] - P["T_local"][:, t]  # E,2
        R_local = R_local + eta * g[:, :, None, None] * err_local[:, None, :, None] * phi[:, None, None, :]
        err_only = Y[:, t] - P["local_only"][:, t]
        Wl = Wl + eta * g[:, :, None, None] * err_only[:, None, :, None] * phi[:, None, None, :]
        err_shared = Y[:, t] - P["T_shared"][:, t]
        R_shared = R_shared + eta * err_shared[:, :, None] * phi[:, None, :]
    return P
