#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Secure leader-following consensus simulation with security + networking extensions.

This script is a cumulative "Section 6" implementation:

6.1  FDI (False Data Injection) in addition to DoS
6.2  Partial channel compromise: selective removal of *edges* and/or leader links b_i
6.3  Delays τ_ij(t), stochastic packet losses, asynchronous exchange
6.4  Online attack detection + mode switching
6.5  Relaxed connectivity: allow *temporarily disconnected* graphs and track
     consensus under *joint connectivity* (union graph over a time window).

Key modelling choices:
  - Each directed link j→i produces packets with payload y = x_j + Δ_j.
  - Packets arrive after delay and may be dropped; follower keeps last received y.
  - Observer runs on *fresh* packets; detection uses residual innovation.
  - Joint connectivity diagnostics compute λ_min(F_union) over a sliding window.

Important note:
  This is an engineering simulation. It provides empirical diagnostics and a
  simple numeric LKF monitor, but does not attempt a full Lyapunov–Krasovskii proof.

Run:
    python secure_consensus_dos_fdi_partial_channels_delay_loss_detect_joint_sim.py
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple, DefaultDict
from collections import defaultdict
import heapq
import math
import argparse
import json
import copy
import os
import sys
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

# SciPy removed for portability (incl. 32-bit Windows).
# Small numerical helpers are implemented below.

import matplotlib.pyplot as plt
import matplotlib as mpl

# --- Русификация встроенного инструмента "Настройка подграфиков" (toolbar -> Configure subplots)
def _patch_matplotlib_subplot_tool_ru() -> None:
    """Переводит окно настройки подграфиков Matplotlib на русский.

    В Matplotlib строки окна (title, подсказка, подписи слайдеров и кнопка Reset)
    зашиты в коде. Здесь мы подменяем handler тулбара и используем локализованный
    вариант SubplotTool, чтобы не ломать логику subplots_adjust.
    """
    try:
        import matplotlib.backend_bases as _bb
        from matplotlib.figure import Figure as _Figure
        from matplotlib.widgets import Slider as _Slider, Button as _Button, Widget as _Widget
    except Exception:
        return

    class _SubplotToolRU(_Widget):
        def __init__(self, targetfig, toolfig):
            self.figure = toolfig
            self.targetfig = targetfig
            self.drawon = True

            toolfig.subplots_adjust(left=0.20, right=0.90)
            toolfig.suptitle("Перемещайте ползунки, чтобы изменить параметры расположения подграфиков")

            # Важно: subplots_adjust ждёт ключи left/bottom/right/top/wspace/hspace.
            self._param_names = ["left", "bottom", "right", "top", "wspace", "hspace"]
            self._label_ru = {
                "left": "слева",
                "bottom": "снизу",
                "right": "справа",
                "top": "сверху",
                "wspace": "гор. интервал",
                "hspace": "верт. интервал",
            }

            self._sliders = []
            # Последняя ось будет удалена — место под кнопку.
            for pname, ax in zip(self._param_names, toolfig.subplots(len(self._param_names) + 1)):
                ax.set_navigate(False)
                s = _Slider(
                    ax,
                    self._label_ru.get(pname, pname),
                    0, 1,
                    valinit=getattr(targetfig.subplotpars, pname)
                )
                s.on_changed(self._on_slider_changed)
                self._sliders.append(s)

            toolfig.axes[-1].remove()

            # Кнопка "Сброс"
            bax = toolfig.add_axes([0.8, 0.05, 0.15, 0.075])
            self.buttonreset = _Button(bax, "Сброс")
            self.buttonreset.on_clicked(self._on_reset)

        def _on_slider_changed(self, _):
            self.targetfig.subplots_adjust(
                **{p: s.val for p, s in zip(self._param_names, self._sliders)}
            )
            if self.drawon:
                self.targetfig.canvas.draw_idle()

        def _on_reset(self, event):
            for s in self._sliders:
                s.reset()

    # Подмена функции тулбара (Configure subplots)
    def _configure_subplots_ru(self, *args):
        if hasattr(self, "subplot_tool"):
            self.subplot_tool.figure.canvas.manager.show()
            return
        with mpl.rc_context({"toolbar": "none"}):  # без тулбара у окна инструмента
            manager = type(self.canvas).new_manager(_Figure(figsize=(6, 3)), -1)
        manager.set_window_title("Настройка подграфиков")
        tool_fig = manager.canvas.figure
        tool_fig.subplots_adjust(top=0.90)

        self.subplot_tool = _SubplotToolRU(self.canvas.figure, tool_fig)

        cid = self.canvas.mpl_connect("close_event", lambda e: manager.destroy())

        def on_tool_fig_close(e):
            self.canvas.mpl_disconnect(cid)
            del self.subplot_tool

        tool_fig.canvas.mpl_connect("close_event", on_tool_fig_close)

    _bb.NavigationToolbar2.configure_subplots = _configure_subplots_ru

# Патчим сразу при импорте (до создания окон)
_patch_matplotlib_subplot_tool_ru()



# ---------------------------- Utilities ----------------------------

def sat_vec(v: NDArray[np.float64], limit: float) -> NDArray[np.float64]:
    """Vector saturation by Euclidean norm."""
    nrm = float(np.linalg.norm(v))
    if nrm <= limit or nrm == 0.0:
        return v
    return (limit / nrm) * v


def build_adj(n: int, edges_1based: Sequence[Tuple[int, int]]) -> NDArray[np.float64]:
    """Build undirected adjacency from 1-based edges."""
    A = np.zeros((n, n), dtype=float)
    for i, j in edges_1based:
        i0, j0 = i - 1, j - 1
        if i0 == j0:
            continue
        A[i0, j0] = 1.0
        A[j0, i0] = 1.0
    np.fill_diagonal(A, 0.0)
    return A


# ---------------------------- Numeric helpers (no SciPy) ----------------------------

def sqrtm_psd(M: NDArray[np.float64]) -> NDArray[np.float64]:
    """Matrix square-root for symmetric positive semidefinite matrices via eigendecomposition."""
    Ms = 0.5 * (M + M.T)
    w, V = np.linalg.eigh(Ms)
    w = np.clip(w, 0.0, None)
    return (V * np.sqrt(w)) @ V.T


def solve_continuous_are_np(A: NDArray[np.float64],
                            B: NDArray[np.float64],
                            Q: NDArray[np.float64],
                            R: NDArray[np.float64]) -> NDArray[np.float64]:
    """Solve continuous-time ARE using Hamiltonian eigen-decomposition (Laub method).

    Solves: A^T P + P A - P B R^{-1} B^T P + Q = 0
    """
    n = A.shape[0]
    R = 0.5 * (R + R.T)
    Q = 0.5 * (Q + Q.T)
    try:
        Rinv = np.linalg.inv(R)
    except np.linalg.LinAlgError:
        Rinv = np.linalg.pinv(R)
    G = B @ Rinv @ B.T
    H = np.block([[A, -G], [-Q, -A.T]])

    eigvals, eigvecs = np.linalg.eig(H)
    # Select n eigenvectors associated with eigenvalues in the open left half-plane
    sel = [i for i, lam in enumerate(eigvals) if lam.real < 0]
    if len(sel) < n:
        # Fallback: take n eigenvalues with smallest real parts
        sel = sorted(range(len(eigvals)), key=lambda i: eigvals[i].real)[:n]
    V = eigvecs[:, sel]
    V1 = V[:n, :]
    V2 = V[n:, :]

    try:
        P = V2 @ np.linalg.inv(V1)
    except np.linalg.LinAlgError:
        P = V2 @ np.linalg.pinv(V1)

    P = np.real_if_close(P)
    P = 0.5 * (P + P.T)
    return P


# ---------------------------- Topology ----------------------------

@dataclass(frozen=True)
class Topology:
    name: str
    A: NDArray[np.float64]          # (N,N) adjacency among followers
    b: NDArray[np.float64]          # (N,) leader link indicators/weights

    def laplacian(self, A_eff: Optional[NDArray[np.float64]] = None) -> NDArray[np.float64]:
        A_use = self.A if A_eff is None else A_eff
        D = np.diag(A_use.sum(axis=1))
        return D - A_use

    def F(self,
          A_eff: Optional[NDArray[np.float64]] = None,
          b_eff: Optional[NDArray[np.float64]] = None) -> NDArray[np.float64]:
        """F = L + B, where B = diag(b)."""
        A_use = self.A if A_eff is None else A_eff
        b_use = self.b if b_eff is None else b_eff
        return self.laplacian(A_use) + np.diag(b_use)


# ---------------------------- H∞ ARE ----------------------------

def solve_hinf_are(A: NDArray[np.float64],
                   B1: NDArray[np.float64],
                   B2: NDArray[np.float64],
                   Q: NDArray[np.float64],
                   R: NDArray[np.float64],
                   epsilon: float) -> NDArray[np.float64]:
    """Solve the H∞-style ARE used in the project without SciPy.

    Original equation:
        A^T P + P A + Q - P( (1/ε) B1 R^{-1} B1^T - B2 B2^T )P = 0

    If the matrix -M is PSD, the equation becomes a standard ARE with Bc such that Bc Bc^T = -M.
    For portability (incl. 32-bit Windows), we always build a PSD approximation of -M and solve
    the corresponding standard ARE. This keeps the project runnable without SciPy/compilers.
    """
    Rinv = np.linalg.pinv(R)
    M = (1.0 / max(epsilon, 1e-9)) * (B1 @ Rinv @ B1.T) - (B2 @ B2.T)
    # Use PSD approximation of -M
    S = -0.5 * (M + M.T)
    Bc = sqrtm_psd(S)
    # Standard ARE: A^T P + P A - P Bc I^{-1} Bc^T P + Q = 0
    P = solve_continuous_are_np(A, Bc, Q, np.eye(Bc.shape[1]))
    return P


# ---------------------------- Attacks (FDI + selective channel compromise) ----------------------------

@dataclass(frozen=True)
class FDIObserverParams:
    L_gain: float = 8.0
    alpha: float = 2.0
    gamma: float = 6.0
    d_max: float = 2.0


@dataclass(frozen=True)
class EdgeAttackInterval:
    t0: float
    t1: float
    attacked_edges: Tuple[Tuple[int, int], ...] = ()
    attacked_leader_links: Tuple[int, ...] = ()

    def active(self, t: float) -> bool:
        return self.t0 <= t <= self.t1


def apply_edge_attacks(topo: Topology,
                       t: float,
                       topo_idx: int,
                       edge_attack_schedule: List[List[EdgeAttackInterval]],
                       adaptive_reweight: bool = True) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Apply selective removal of edges and leader-links according to schedule."""
    A_eff = topo.A.copy()
    b_eff = topo.b.copy()

    if topo_idx < len(edge_attack_schedule):
        for itv in edge_attack_schedule[topo_idx]:
            if itv.active(t):
                for (i, k) in itv.attacked_edges:
                    i0, k0 = i - 1, k - 1
                    if 0 <= i0 < A_eff.shape[0] and 0 <= k0 < A_eff.shape[0]:
                        A_eff[i0, k0] = 0.0
                        A_eff[k0, i0] = 0.0
                for i in itv.attacked_leader_links:
                    i0 = i - 1
                    if 0 <= i0 < b_eff.shape[0]:
                        b_eff[i0] = 0.0

    if adaptive_reweight:
        orig = topo.A
        orig_sum = orig.sum(axis=1)
        new_sum = A_eff.sum(axis=1)
        for r in range(A_eff.shape[0]):
            if new_sum[r] > 1e-12:
                A_eff[r, :] *= (orig_sum[r] / new_sum[r]) if orig_sum[r] > 1e-12 else 1.0
        A_eff = 0.5 * (A_eff + A_eff.T)
        np.fill_diagonal(A_eff, 0.0)

    return A_eff, b_eff


# ---------------------------- Network layer (6.3) ----------------------------

@dataclass(frozen=True)
class NetworkParams:
    """
    Asynchronous sampling + delay + stochastic packet loss.

    - Each directed link j->i has its own send clock (next_send_time[i,j]).
    - When a send is due, a packet is generated with payload and scheduled to arrive after delay.
    - Packet may be dropped with loss probability.
    """
    base_period: float = 0.01       # average time between transmissions per link (s)
    jitter: float = 0.005           # uniform jitter added to base_period (s)
    delay_min: float = 0.0
    delay_max: float = 0.08
    loss_prob: float = 0.07         # Bernoulli drop probability per sent packet
    drop_arrivals_during_dos: bool = True
    seed: int = 123

@dataclass(frozen=True)
class DetectionParams:
    """Online attack detection + mode switching (Section 6.4).

    Detection signals:
      - FDI: large, persistent innovation/residual in the observer on *fresh* packets
      - DoS / severe packet loss: persistent silence on a link (no received packets)

    Mode switching (per follower):
      - normal: use all trusted links
      - defense: drop links flagged as attacked and reduce coupling gain
      - local: if no trusted links remain, fall back to a purely local stabilizer u = -K_self x_i
    """
    # Residual smoothing (EWMA)
    ewma_beta: float = 0.12

    # FDI detection thresholds (norms)
    fdi_residual_thresh: float = 0.35
    fdi_dhat_thresh: float = 0.50
    fdi_persist: int = 8        # how many *fresh* packets in a row must look bad

    # FDI clear condition
    fdi_residual_clear: float = 0.22
    fdi_dhat_clear: float = 0.35
    fdi_clear: int = 20

    # DoS detection based on link silence
    dos_silence_factor: float = 4.0   # multiplier of (period + delay_max)
    dos_persist: int = 6              # how many consecutive checks must indicate silence
    dos_clear: int = 10
    p_false_loss: float = 1e-3        # control false alarm due to random packet losses

    # Mode switching
    defense_gain_scale: float = 0.65  # reduce coupling gain under attack (0..1)
    use_local_fallback: bool = True


@dataclass
class LinkStats:
    sent: int = 0
    delivered: int = 0
    dropped_loss: int = 0
    dropped_dos: int = 0
    delay_sum: float = 0.0


class NetworkEmulator:
    """
    Maintains sample-and-hold measurements for each receiver i (1..N) and sender j (0..N).
    """
    def __init__(self, N: int, n: int, params: NetworkParams):
        self.N = N
        self.n = n
        self.nodes = N + 1
        self.params = params
        self.rng = np.random.default_rng(params.seed)

        # last received measurement y_ij (for follower i, sender j)
        self.last_y = np.full((N, self.nodes, n), np.nan, dtype=float)
        self.has_y = np.zeros((N, self.nodes), dtype=bool)
        # last receive time per link (receiver ii, sender j)
        self.last_rx_time = np.full((N, self.nodes), -np.inf, dtype=float)
        # whether a *new* packet arrived on this link at the current step
        self.new_rx = np.zeros((N, self.nodes), dtype=bool)

        # per-link asynchronous clock
        self.next_send_time = np.zeros((N, self.nodes), dtype=float)
        for i in range(N):
            for j in range(self.nodes):
                # randomize phase; self-links unused but harmless
                self.next_send_time[i, j] = float(self.rng.uniform(0.0, params.base_period))

        # per-link arrival heap: (arrival_time, payload_vector)
        self.heaps: DefaultDict[Tuple[int, int], List[Tuple[float, NDArray[np.float64]]]] = defaultdict(list)

        # per-link stats
        self.stats: DefaultDict[Tuple[int, int], LinkStats] = defaultdict(LinkStats)

    def delay_func(self, t: float, i: int, j: int) -> float:
        # You can replace this with any τ_ij(t).
        return float(self.rng.uniform(self.params.delay_min, self.params.delay_max))

    def loss_func(self, t: float, i: int, j: int) -> float:
        # You can replace this with any p_ij(t).
        return float(self.params.loss_prob)

    def _schedule_send(self, t: float, i: int, j: int, payload: NDArray[np.float64]) -> None:
        st = self.stats[(i, j)]
        st.sent += 1
        # loss?
        if self.rng.random() < self.loss_func(t, i, j):
            st.dropped_loss += 1
            return
        tau = self.delay_func(t, i, j)
        arrival = t + tau
        heapq.heappush(self.heaps[(i, j)], (arrival, payload.copy()))
        st.delay_sum += tau

    def step(self,
             t: float,
             dos: bool,
             link_available: Callable[[int, int], bool],
             payload_of: Callable[[int], NDArray[np.float64]]) -> None:
        """
        1) deliver packets scheduled up to time t
        2) attempt sends on due links (if not in DoS)
        """
        # Deliver arrivals
        self.new_rx[:] = False
        for i in range(1, self.nodes):
            ii = i - 1
            for j in range(self.nodes):
                heap = self.heaps[(i, j)]
                while heap and heap[0][0] <= t:
                    arrival_time, payload = heapq.heappop(heap)
                    st = self.stats[(i, j)]
                    if dos and self.params.drop_arrivals_during_dos:
                        st.dropped_dos += 1
                        continue
                    self.last_y[ii, j] = payload
                    self.has_y[ii, j] = True
                    self.last_rx_time[ii, j] = float(arrival_time)
                    self.new_rx[ii, j] = True
                    st.delivered += 1

        # Send attempts
        if dos:
            return

        for i in range(1, self.nodes):
            ii = i - 1
            for j in range(self.nodes):
                if j == i:
                    continue
                if not link_available(i, j):
                    continue
                if t + 1e-12 >= self.next_send_time[ii, j]:
                    # schedule next send time
                    per = self.params.base_period + float(self.rng.uniform(-self.params.jitter, self.params.jitter))
                    per = max(0.001, per)
                    self.next_send_time[ii, j] = t + per

                    # generate packet
                    payload = payload_of(j)
                    self._schedule_send(t, i, j, payload)

    def init_measurements(self, X_init: NDArray[np.float64]) -> None:
        """
        Give all available links an initial measurement at t=0 (no delay),
        to avoid NaNs at startup.
        """
        for i in range(1, self.nodes):
            ii = i - 1
            for j in range(self.nodes):
                if j == i:
                    continue
                self.last_y[ii, j] = X_init[j]
                self.has_y[ii, j] = True
                self.last_rx_time[ii, j] = 0.0


# ---------------------------- Simulation core ----------------------------

def simulate(
    topologies: List[Topology],
    dos_schedule: List[List[Tuple[float, float]]],
    edge_attack_schedule: List[List[EdgeAttackInterval]],
    fdi_schedule: Dict[int, List[Tuple[float, float]]],
    delta_func: Optional[Callable[[float, int, int], NDArray[np.float64]]],
    net: NetworkParams,
    A: NDArray[np.float64],
    B1: NDArray[np.float64],
    B2: NDArray[np.float64],
    K: NDArray[np.float64],
    obs: FDIObserverParams = FDIObserverParams(),
    enable_observer: bool = True,
    adaptive_reweight: bool = True,
    monitor_lkf: bool = False,
    detect: DetectionParams = DetectionParams(),
    enable_detection: bool = True,
    mode_switching: bool = True,
    K_self: Optional[NDArray[np.float64]] = None,
    passive_dos_model: bool = False,
    # ---- 6.5 joint connectivity / relaxed connectedness ----
    joint_window: float = 20.0,
    use_windowed_graph: bool = True,
    T: float = 30.0,
    dt: float = 0.002,
    switch_period: float = 10.0,
    seed: int = 7,
) -> Dict[str, NDArray[np.float64]]:
    """
    Discrete-time (Euler) simulation with a network layer.

    Adds Section 6.4:
      - online detection of DoS/FDI attacks
      - per-follower mode switching when an attack is detected

    Returns dict with:
      - t: (steps,)
      - X: (steps, nodes, n)
      - err_max: (steps,)
      - delta_true: (steps, nodes, n)
      - dhat_mean: (steps, nodes, n)
      - lambda_min_F: (steps,)
      - lambda_min_F_union: (steps,)  sliding-window union connectivity diagnostic (6.5)
      - lkf: (steps,) optional numeric LKF monitor
      - dos_true: (steps,)   true DoS indicator (from schedule)
      - fdi_true_sender: (steps, nodes)  true FDI active by sender j
      - dos_detect_overall: (steps,)  fraction of links flagged DoS (detector)
      - fdi_detect_overall: (steps,)  fraction of links flagged FDI (detector)
      - dos_detect_sender: (steps, nodes) fraction of followers flagging sender j as DoS-silent
      - fdi_detect_sender: (steps, nodes) fraction of followers flagging sender j as FDI
      - mode_hist: (steps, N)  0=normal,1=defense(drop+gain),2=local fallback
      - mode_frac_local: (steps,) fraction of followers in local fallback
      - loss_rate_overall: scalar
      - avg_delay_overall: scalar
    """
    rng = np.random.default_rng(seed)

    N = topologies[0].A.shape[0]
    n = A.shape[0]
    nodes = N + 1
    m_in = B1.shape[1]

    steps = int(np.floor(T / dt)) + 1
    t_arr = np.linspace(0.0, T, steps)

    def topo_index(t: float) -> int:
        return int(t // switch_period) % len(topologies)

    def dos_active(t: float, idx: int) -> bool:
        if idx >= len(dos_schedule):
            return False
        for (a, b) in dos_schedule[idx]:
            if a <= t <= b:
                return True
        return False

    def fdi_active(t: float, sender: int) -> bool:
        if sender not in fdi_schedule:
            return False
        for (a, b) in fdi_schedule[sender]:
            if a <= t <= b:
                return True
        return False

    if delta_func is None:
        def delta_func(t: float, sender: int, topo_idx: int) -> NDArray[np.float64]:
            return np.array([0.6*np.sin(1.2*t + 0.3*sender), 0.4*np.cos(0.9*t + 0.2*sender)], dtype=float)

    # Disturbances (Example 1)
    def w_all(t: float) -> NDArray[np.float64]:
        return np.array([
            np.cos(t),
            np.sin(t),
            np.cos(2.0 * t),
            2.0 * np.sin(t),
            np.cos(3.0 * t),
        ], dtype=float)

    # initial physical states
    X0 = np.zeros((nodes, n), dtype=float)
    X0[0] = np.array([0.0, 0.0])
    X0[1] = np.array([1.0, 0.0])
    X0[2] = np.array([-1.0, 0.5])
    X0[3] = np.array([0.8, -0.8])
    X0[4] = np.array([-0.6, 0.6])

    # observer internal states
    Xhat = np.zeros((N, nodes, n), dtype=float)
    Dhat = np.zeros((N, nodes, n), dtype=float)
    for i in range(N):
        for j in range(nodes):
            Xhat[i, j] = X0[j]

    L = obs.L_gain * np.eye(n)

    # local stabilizer (does not require communication): u = -K_self x_i
    if K_self is None:
        Pself = solve_continuous_are_np(A, B1, np.eye(n), np.eye(m_in))
        K_self = (B1.T @ Pself)  # R = I
    K_self = np.asarray(K_self, dtype=float)

    # network emulator (holds last received measurements)
    netemu = NetworkEmulator(N=N, n=n, params=net)
    netemu.init_measurements(X0)

    # history buffers
    X_hist = np.zeros((steps, nodes, n), dtype=float)
    delta_true = np.zeros((steps, nodes, n), dtype=float)
    dhat_mean = np.zeros((steps, nodes, n), dtype=float)
    err_max = np.zeros((steps,), dtype=float)
    lambda_min_F = np.zeros((steps,), dtype=float)
    lambda_min_F_union = np.zeros((steps,), dtype=float)
    lkf = np.full((steps,), np.nan, dtype=float)

    # ---- detection / mode history ----
    dos_true = np.zeros((steps,), dtype=float)
    fdi_true_sender = np.zeros((steps, nodes), dtype=float)
    dos_detect_overall = np.zeros((steps,), dtype=float)
    fdi_detect_overall = np.zeros((steps,), dtype=float)
    dos_detect_sender = np.zeros((steps, nodes), dtype=float)
    fdi_detect_sender = np.zeros((steps, nodes), dtype=float)
    mode_hist = np.zeros((steps, N), dtype=int)
    mode_frac_local = np.zeros((steps,), dtype=float)

    # ---- attack detector state (6.4) ----
    fdi_flag = np.zeros((N, nodes), dtype=bool)   # receiver ii, sender j
    dos_flag = np.zeros((N, nodes), dtype=bool)
    fdi_cnt = np.zeros((N, nodes), dtype=int)
    fdi_clr = np.zeros((N, nodes), dtype=int)
    dos_cnt = np.zeros((N, nodes), dtype=int)
    dos_clr = np.zeros((N, nodes), dtype=int)
    resid_ewma = np.zeros((N, nodes), dtype=float)

    # Choose DoS persistence to keep false alarms from random losses low:
    # P(K consecutive losses) = p^K  <= p_false  =>  K >= log(p_false)/log(p)
    if 0.0 < net.loss_prob < 1.0:
        k_loss = int(np.ceil(np.log(detect.p_false_loss) / np.log(net.loss_prob)))
    else:
        k_loss = detect.dos_persist
    dos_persist = max(detect.dos_persist, max(1, k_loss))

    expected_link_period = net.base_period + abs(net.jitter) + net.delay_max
    dos_timeout = detect.dos_silence_factor * max(1e-3, expected_link_period)

    # for numeric LKF monitoring: keep error history to approximate integral term
    tau_max = net.delay_max
    hist_len = int(np.ceil(tau_max / dt)) + 1
    e_hist = np.zeros((hist_len, N, n), dtype=float)
    e_idx = 0

    X = X0.copy()

    # ---- 6.5: sliding-window union/average graph bookkeeping ----
    # Window length in steps (at least 1)
    W = max(1, int(round(max(0.0, joint_window) / dt)))
    # store recent A_eff / b_eff for exact window subtraction
    A_hist = np.zeros((steps, N, N), dtype=float)
    b_hist = np.zeros((steps, N), dtype=float)
    A_sum = np.zeros((N, N), dtype=float)
    b_sum = np.zeros((N,), dtype=float)
    # union as counts of active edges/leader-links (boolean OR over the window)
    A_cnt = np.zeros((N, N), dtype=int)
    b_cnt = np.zeros((N,), dtype=int)

    # Recency limit for using held measurements in the controller under windowed graphs.
    # If joint_window is huge, you can lower this to avoid overly stale information.
    use_recency = float(joint_window) if joint_window > 0 else 0.0

    for s, t in enumerate(t_arr):
        t = float(t)
        idx = topo_index(t)
        topo = topologies[idx]
        dos = dos_active(t, idx)

        # effective graph after selective channel compromise
        A_eff, b_eff = apply_edge_attacks(topo, t, idx, edge_attack_schedule, adaptive_reweight=adaptive_reweight)

        # ---- 6.5: update windowed union/average graphs ----
        A_hist[s] = A_eff
        b_hist[s] = b_eff
        A_sum += A_eff
        b_sum += b_eff
        A_cnt += (A_eff > 0.0).astype(int)
        b_cnt += (b_eff > 0.0).astype(int)
        if s - W >= 0:
            A_old = A_hist[s - W]
            b_old = b_hist[s - W]
            A_sum -= A_old
            b_sum -= b_old
            A_cnt -= (A_old > 0.0).astype(int)
            b_cnt -= (b_old > 0.0).astype(int)

        den = float(min(s + 1, W))
        A_bar = A_sum / den
        b_bar = b_sum / den
        A_union = (A_cnt > 0).astype(float)
        b_union = (b_cnt > 0).astype(float)

        # Instantaneous and union F diagnostics
        F_eff = topo.F(A_eff=A_eff, b_eff=b_eff)
        try:
            lambda_min_F[s] = float(np.min(np.linalg.eigvalsh(F_eff)))
        except Exception:
            lambda_min_F[s] = np.nan

        # Sliding-window union connectivity diagnostic: λ_min(F_union)
        try:
            topo_ref = topologies[0]
            F_u = topo_ref.F(A_eff=A_union, b_eff=b_union)
            lambda_min_F_union[s] = float(np.min(np.linalg.eigvalsh(F_u)))
        except Exception:
            lambda_min_F_union[s] = np.nan

        # true injection per sender (before the network)
        Delta = np.zeros((nodes, n), dtype=float)
        for j in range(nodes):
            if (not dos) and fdi_active(t, j):
                Delta[j] = np.asarray(delta_func(t, j, idx), dtype=float).reshape((n,))
        delta_true[s] = Delta

        # define link availability for net layer
        def link_available(i: int, j: int) -> bool:
            # i: 1..N receiver node index in global state, j: 0..N sender
            if j == i:
                return False
            if j == 0:
                return (b_eff[i - 1] != 0.0)
            return (A_eff[i - 1, j - 1] != 0.0)

        def payload_of(sender: int) -> NDArray[np.float64]:
            return X[sender] + Delta[sender]

        # advance network to current time: deliver + possibly send
        netemu.step(t=t, dos=dos, link_available=link_available, payload_of=payload_of)

        # ---- true attack indicators for plotting ----
        dos_true[s] = 1.0 if dos else 0.0
        for j in range(nodes):
            fdi_true_sender[s, j] = 1.0 if fdi_active(t, j) else 0.0

        # ---- detection: DoS by link silence ----
        if enable_detection:
            for i in range(1, nodes):
                ii = i - 1
                for j in range(nodes):
                    if j == i:
                        dos_flag[ii, j] = False
                        dos_cnt[ii, j] = 0
                        dos_clr[ii, j] = 0
                        continue
                    if not link_available(i, j):
                        dos_flag[ii, j] = False
                        dos_cnt[ii, j] = 0
                        dos_clr[ii, j] = 0
                        continue

                    silence = float(t - netemu.last_rx_time[ii, j])
                    silent_now = silence > dos_timeout

                    if silent_now:
                        dos_cnt[ii, j] += 1
                        dos_clr[ii, j] = 0
                    else:
                        dos_cnt[ii, j] = max(0, dos_cnt[ii, j] - 1)
                        if dos_flag[ii, j]:
                            dos_clr[ii, j] += 1

                    if (not dos_flag[ii, j]) and dos_cnt[ii, j] >= dos_persist:
                        dos_flag[ii, j] = True
                        dos_clr[ii, j] = 0

                    if dos_flag[ii, j] and dos_clr[ii, j] >= detect.dos_clear:
                        dos_flag[ii, j] = False
                        dos_cnt[ii, j] = 0
                        dos_clr[ii, j] = 0

        # ---- control and physical update ----
        w = w_all(t)
        dX = np.zeros_like(X)

        # leader
        dX[0] = A @ X[0] + (B2 * w[0]).reshape(-1)

        for i in range(1, nodes):
            ii = i - 1
            ui = np.zeros((m_in,), dtype=float)

            # Passive model (original paper): during DoS, set u=0.
            # Section 6.4 extension: you may instead switch to a local stabilizer.
            if passive_dos_model and dos:
                if mode_switching and detect.use_local_fallback:
                    ui = -(K_self @ X[i])
                    mode_hist[s, ii] = 2
                else:
                    mode_hist[s, ii] = 0
                    ui[:] = 0.0
            else:
                diff = np.zeros((n,), dtype=float)
                used_links = 0

                # choose which graph weights the controller uses:
                #   - instantaneous (A_eff, b_eff)
                #   - windowed average (A_bar, b_bar) to better reflect joint connectivity (6.5)
                A_ctrl = A_bar if use_windowed_graph else A_eff
                b_ctrl = b_bar if use_windowed_graph else b_eff

                def fresh(sender: int) -> bool:
                    if use_recency <= 1e-12:
                        return True
                    return (t - float(netemu.last_rx_time[ii, sender])) <= use_recency

                def trusted(sender: int) -> bool:
                    if not enable_detection:
                        return True
                    return (not dos_flag[ii, sender]) and (not fdi_flag[ii, sender])

                # follower-follower interactions: use observer estimates for trusted links
                for k in range(1, nodes):
                    aik = float(A_ctrl[i - 1, k - 1])
                    if aik != 0.0 and trusted(k) and fresh(k):
                        diff += aik * (Xhat[ii, k] - X[i])
                        used_links += 1

                # leader term
                bi = float(b_ctrl[i - 1])
                if bi != 0.0 and trusted(0) and fresh(0):
                    diff += bi * (Xhat[ii, 0] - X[i])
                    used_links += 1

                attacked_i = False
                if enable_detection:
                    attacked_i = bool(np.any(dos_flag[ii, :]) or np.any(fdi_flag[ii, :]))

                if used_links == 0:
                    if mode_switching and detect.use_local_fallback:
                        ui = -(K_self @ X[i])
                        mode_hist[s, ii] = 2
                    else:
                        ui[:] = 0.0
                        mode_hist[s, ii] = 0
                else:
                    u_cons = K @ diff
                    if mode_switching and attacked_i:
                        ui = detect.defense_gain_scale * u_cons
                        mode_hist[s, ii] = 1
                    else:
                        ui = u_cons
                        mode_hist[s, ii] = 0

            dX[i] = A @ X[i] + B1 @ ui + (B2 * w[i]).reshape(-1)

        # ---- observer update (uses last received measurements) ----
        dXhat = np.zeros_like(Xhat)
        dDhat = np.zeros_like(Dhat)

        if enable_observer:
            for i in range(1, nodes):
                ii = i - 1
                for j in range(nodes):
                    xh = Xhat[ii, j]
                    dh = Dhat[ii, j]

                    # Networked observer update:
                    #   - only incorporate measurement innovation on *fresh* packets
                    #   - otherwise propagate the model (and decay dhat)
                    if netemu.new_rx[ii, j]:
                        y = netemu.last_y[ii, j]
                        r = y - xh - dh
                        dXhat[ii, j] = A @ xh + L @ r
                        dDhat[ii, j] = -obs.alpha * dh + obs.gamma * sat_vec(r, obs.d_max)

                        # ---- detection: FDI by persistent innovation on fresh packets ----
                        if enable_detection and (j != i):
                            rn = float(np.linalg.norm(r))
                            dn = float(np.linalg.norm(dh))
                            beta = float(detect.ewma_beta)
                            resid_ewma[ii, j] = (1.0 - beta) * resid_ewma[ii, j] + beta * rn

                            bad = (resid_ewma[ii, j] > detect.fdi_residual_thresh) or (dn > detect.fdi_dhat_thresh)
                            if bad:
                                fdi_cnt[ii, j] += 1
                                fdi_clr[ii, j] = 0
                            else:
                                fdi_cnt[ii, j] = max(0, fdi_cnt[ii, j] - 1)

                            if (not fdi_flag[ii, j]) and (fdi_cnt[ii, j] >= detect.fdi_persist):
                                fdi_flag[ii, j] = True
                                fdi_clr[ii, j] = 0

                            if fdi_flag[ii, j]:
                                good = (resid_ewma[ii, j] < detect.fdi_residual_clear) and (dn < detect.fdi_dhat_clear)
                                if good:
                                    fdi_clr[ii, j] += 1
                                else:
                                    fdi_clr[ii, j] = 0

                                if fdi_clr[ii, j] >= detect.fdi_clear:
                                    fdi_flag[ii, j] = False
                                    fdi_cnt[ii, j] = 0
                                    fdi_clr[ii, j] = 0
                    else:
                        dXhat[ii, j] = A @ xh
                        dDhat[ii, j] = -obs.alpha * dh
        else:
            dXhat[:] = 0.0
            dDhat[:] = -obs.alpha * Dhat

        # store history
        X_hist[s] = X
        err_max[s] = float(np.max([np.linalg.norm(X[i] - X[0]) for i in range(1, nodes)]))
        dhat_mean[s] = np.mean(Dhat, axis=0)

        # numeric LKF monitoring (very simple)
        if monitor_lkf:
            e = np.stack([X[i] - X[0] for i in range(1, nodes)], axis=0)  # (N,n)
            e_hist[e_idx % hist_len] = e
            e_idx += 1
            V1 = float(np.sum(e**2))
            V2 = float(np.sum(e_hist**2) * dt)
            lkf[s] = V1 + V2

        # ---- aggregate detection metrics for plotting ----
        if enable_detection:
            mask = np.ones((N, nodes), dtype=bool)
            for i in range(1, nodes):
                mask[i - 1, i] = False

            dos_detect_overall[s] = float(np.mean(dos_flag[mask]))
            fdi_detect_overall[s] = float(np.mean(fdi_flag[mask]))

            for j in range(nodes):
                dos_detect_sender[s, j] = float(np.mean(dos_flag[:, j]))
                fdi_detect_sender[s, j] = float(np.mean(fdi_flag[:, j]))
        else:
            dos_detect_overall[s] = 0.0
            fdi_detect_overall[s] = 0.0

        mode_frac_local[s] = float(np.mean(mode_hist[s, :] == 2))

        # Euler step
        if s < steps - 1:
            X = X + dt * dX
            Xhat = Xhat + dt * dXhat
            Dhat = Dhat + dt * dDhat

    # aggregate network stats
    tot_sent = sum(st.sent for st in netemu.stats.values())
    tot_deliv = sum(st.delivered for st in netemu.stats.values())
    tot_drop_loss = sum(st.dropped_loss for st in netemu.stats.values())
    tot_drop_dos = sum(st.dropped_dos for st in netemu.stats.values())
    avg_delay = (sum(st.delay_sum for st in netemu.stats.values()) / max(1, (tot_sent - tot_drop_loss))) if tot_sent else 0.0
    loss_rate = (tot_drop_loss / max(1, tot_sent)) if tot_sent else 0.0

    return {
        "t": t_arr,
        "X": X_hist,
        "err_max": err_max,
        "delta_true": delta_true,
        "dhat_mean": dhat_mean,
        "lambda_min_F": lambda_min_F,
        "lambda_min_F_union": lambda_min_F_union,
        "lkf": lkf,
        "dos_true": dos_true,
        "fdi_true_sender": fdi_true_sender,
        "dos_detect_overall": dos_detect_overall,
        "fdi_detect_overall": fdi_detect_overall,
        "dos_detect_sender": dos_detect_sender,
        "fdi_detect_sender": fdi_detect_sender,
        "mode_hist": mode_hist,
        "mode_frac_local": mode_frac_local,
        "loss_rate_overall": np.array([loss_rate], dtype=float),
        "avg_delay_overall": np.array([avg_delay], dtype=float),
        "net_sent": np.array([tot_sent], dtype=float),
        "net_delivered": np.array([tot_deliv], dtype=float),
        "net_dropped_loss": np.array([tot_drop_loss], dtype=float),
        "net_dropped_dos": np.array([tot_drop_dos], dtype=float),
    }


# ---------------------------- Connectivity checks (joint connectivity) ----------------------------

def joint_connectivity_report(topologies: List[Topology],
                              edge_attack_schedule: List[List[EdgeAttackInterval]],
                              T: float,
                              dt_check: float,
                              switch_period: float) -> None:
    """
    Simple "joint connectivity" diagnostic: over windows of length dt_check,
    build the union graph of A_eff and leader links b_eff across the window and
    report λ_min(F_union). This is NOT a proof, just a sanity check.
    """
    def topo_index(t: float) -> int:
        return int(t // switch_period) % len(topologies)

    t0 = 0.0
    while t0 < T - 1e-9:
        t1 = min(T, t0 + dt_check)
        N = topologies[0].A.shape[0]
        A_union = np.zeros((N, N), dtype=float)
        b_union = np.zeros((N,), dtype=float)

        # sample a few points in the window
        ts = np.linspace(t0, t1, 8)
        for t in ts:
            idx = topo_index(float(t))
            topo = topologies[idx]
            A_eff, b_eff = apply_edge_attacks(topo, float(t), idx, edge_attack_schedule, adaptive_reweight=False)
            A_union = np.maximum(A_union, (A_eff > 0).astype(float))
            b_union = np.maximum(b_union, (b_eff > 0).astype(float))

        # build union F and check λ_min
        topo_ref = topologies[0]
        F_u = topo_ref.F(A_eff=A_union, b_eff=b_union)
        lam = float(np.min(np.linalg.eigvalsh(F_u)))
        ok = lam > 1e-9
        print(f"[совместная-связность] window {t0:5.2f}–{t1:5.2f} s: lambda_min(F_union)={lam:.4g}  {'OK' if ok else 'FAIL'}")
        t0 = t1


def min_lambda_union_consecutive(topologies: List[Topology], span: int = 2) -> float:
    """Compute min λ_min(F_union) across unions of `span` consecutive topologies (cyclic).

    This is a simple design-time proxy for Section 6.5 when instantaneous graphs
    may be disconnected, but their union over time windows is leader-reachable.
    """
    if not topologies:
        raise ValueError("topologies is empty")
    span = max(1, int(span))

    M = len(topologies)
    N = topologies[0].A.shape[0]
    topo_ref = topologies[0]
    best = float("inf")

    for start in range(M):
        A_u = np.zeros((N, N), dtype=float)
        b_u = np.zeros((N,), dtype=float)
        for k in range(span):
            topo = topologies[(start + k) % M]
            A_u = np.maximum(A_u, (topo.A > 0).astype(float))
            b_u = np.maximum(b_u, (topo.b > 0).astype(float))
        F_u = topo_ref.F(A_eff=A_u, b_eff=b_u)
        lam = float(np.min(np.linalg.eigvalsh(F_u)))
        best = min(best, lam)

    return float(best)
# (one definition above is enough; keep API surface small)
# ---------------------------- Plotting ----------------------------

def plot_results_full(res: Dict[str, NDArray[np.float64]],
                      dos_schedule: List[List[Tuple[float, float]]],
                      edge_attack_schedule: List[List[EdgeAttackInterval]],
                      fdi_schedule: Dict[int, List[Tuple[float, float]]],
                      topology_names: Optional[Sequence[str]] = None,
                      states_mode: str = "first",
                      include_timeline: bool = False) -> "plt.Figure":
    """Построение всех графиков в ОДНОМ окне (одна фигура).

    Важно: чтобы *все* панели были реально видны на экране, мы раскладываем их
    не в одну длинную «колонну», а сеткой (2 колонки). Если включён таймлайн DoS,
    он занимает всю верхнюю строку (на две колонки).

    Порядок панелей:
      - (опц.) DoS интервалы (таймлайн)
      - Состояния (x1/x2 или одна компонента)
      - max||x_i-x0|| + подсветка атак
      - 6.4 Обнаружение атак / переключение режимов
      - 6.5 Диагностика связности (λ_min)
      - LKF monitor (опционально)
      - (опц.) FDI: ||Δ|| vs ||d̂||
      - (опц.) Доли обнаружения по отправителям

    Возвращает Figure.
    """
    t = res["t"]
    X = res["X"]
    err = res["err_max"]
    Delta = res["delta_true"]
    Dhatm = res["dhat_mean"]
    lam = res["lambda_min_F"]
    lam_u = res.get("lambda_min_F_union", None)
    lkf = res["lkf"]

    nodes = X.shape[1]
    n = X.shape[2]

    attacked_senders = sorted(list(fdi_schedule.keys()))
    has_fdi_panel = bool(attacked_senders)
    has_sender_det = has_fdi_panel and ("fdi_detect_sender" in res) and ("dos_detect_sender" in res)

    # --- Панели как функции рисования ---
    def _panel_timeline(ax):
        M = len(dos_schedule)
        if topology_names is None or len(topology_names) < M:
            names = [f"G{i+1}" for i in range(M)]
        else:
            names = list(topology_names)[:M]
        _t0 = float(t[0]) if len(t) else 0.0
        _t1 = float(t[-1]) if len(t) else 0.0
        for i in range(M):
            y = M - 1 - i  # ATK1 наверху
            for (a, b) in dos_schedule[i]:
                a2 = max(float(a), _t0)
                b2 = min(float(b), _t1)
                if b2 > a2:
                    ax.broken_barh([(a2, b2 - a2)], (y - 0.35, 0.70))
        ax.set_yticks([M - 1 - i for i in range(M)])
        ax.set_yticklabels([f"DoS{i+1} ({names[i]})" for i in range(M)])
        ax.set_ylim(-0.8, M - 0.2)
        ax.set_title("Интервалы DoS-атак (блокировка связи)")
        ax.grid(True, axis="x")

    def _panel_states(ax):
        sm = states_mode if states_mode in ("first", "second", "both") else "first"
        def _an(j: int) -> str:
            return "лидер 0" if j == 0 else f"агент {j}"

        if sm == "both" and n >= 2:
            for j in range(nodes):
                ax.plot(t, X[:, j, 0], label=f"x1: {_an(j)}")
                ax.plot(t, X[:, j, 1], "--", label=f"x2: {_an(j)}")
            ax.set_title("Состояния (x1 и x2)")
            ax.legend(ncol=2, fontsize=8)
        else:
            k = 0 if sm == "first" else min(1, n - 1)
            for j in range(nodes):
                ax.plot(t, X[:, j, k], label=_an(j))
            ax.set_title("Состояния (x1)" if k == 0 else "Состояния (x2)")
            ax.legend(ncol=2, fontsize=8)
        ax.grid(True)

    def _panel_error(ax):
        ax.plot(t, err)
        ax.set_title("Расхождение с лидером: max ||x_i − x0||")
        ax.set_ylabel("max||x_i−x0||")
        ax.grid(True)

        # Подсветка атак «полосками» внизу оси Y
        y0, y1 = ax.get_ylim()
        h = (y1 - y0) * 0.08 if (y1 - y0) > 0 else 0.1

        # DoS окна по индексам топологии
        for topo_idx, sched in enumerate(dos_schedule):
            for (a, b) in sched:
                ax.broken_barh([(a, b - a)], (y0 + topo_idx * h, h * 0.8), alpha=0.25)

        # Выборочные атаки на рёбра/leader-links
        offset = len(dos_schedule)
        for topo_idx, itvs in enumerate(edge_attack_schedule):
            for itv in itvs:
                ax.broken_barh([(itv.t0, itv.t1 - itv.t0)], (y0 + (offset + topo_idx) * h, h * 0.8), alpha=0.25)

    def _panel_detect(ax):
        if ("dos_true" in res) and ("dos_detect_overall" in res):
            ax.plot(t, res["dos_true"], label="DoS: истинно (расписание)")
            ax.plot(t, res["dos_detect_overall"], label="DoS: обнаружено (доля)")
            ax.plot(t, res.get("fdi_detect_overall", np.zeros_like(t)), label="FDI: обнаружено (доля)")
            ax.plot(t, res.get("mode_frac_local", np.zeros_like(t)), "--", label="доля локального резерва")
            ax.set_title("Обнаружение атак и адаптивное переключение режимов (6.4)")
            ax.set_ylim(-0.05, 1.05)
            ax.legend(ncol=2, fontsize=8)
        else:
            ax.text(0.5, 0.5, "Модуль обнаружения атак отключён или недоступен", ha="center", va="center")
            ax.set_title("Обнаружение атак (6.4)")
        ax.grid(True)

    def _panel_connect(ax):
        ax.plot(t, lam, label="мгновенная λ_min(F(t))")
        if lam_u is not None:
            ax.plot(t, lam_u, "--", label="совместная λ_min(F_union) (окно)")
            ax.set_title("Диагностика связности: мгновенная vs совместная (6.5)")
            ax.legend(ncol=2, fontsize=8)
        else:
            ax.set_title("Мгновенная λ_min(F(t)) (после частичной компрометации каналов)")
        ax.grid(True)

    def _panel_lkf(ax):
        if np.all(np.isnan(lkf)):
            ax.text(0.5, 0.5, "Монитор ЛКФ выключен", ha="center", va="center")
        else:
            ax.plot(t, lkf)
        ax.set_title("Численный монитор Ляпунова–Красовского (опционально)")
        ax.grid(True)

    def _panel_fdi(ax):
        for j in attacked_senders:
            ax.plot(t, np.linalg.norm(Delta[:, j, :], axis=1), label=f"||Δ_{j}|| истинно")
            ax.plot(t, np.linalg.norm(Dhatm[:, j, :], axis=1), "--", label=f"||d̂_{j}|| среднее")
        ax.set_title("FDI: истинная подмена vs оценка подмены (среднее по агентам)")
        ax.grid(True)
        ax.legend(ncol=2, fontsize=8)

    def _panel_sender_det(ax):
        for j in attacked_senders:
            ax.plot(t, res["fdi_detect_sender"][:, j], label=f"FDI: доля обнаружения (отправитель {j})")
        ax.plot(t, res["dos_detect_sender"][:, 0], "--", label="DoS-тиша: доля обнаружения (лидер 0)")
        ax.set_title("Доли обнаружения атак по отправителям (выборочно)")
        ax.grid(True)
        ax.legend(ncol=2, fontsize=8)

    panels: List[Callable[[mpl.axes.Axes], None]] = []
    if include_timeline:
        panels.append(_panel_timeline)

    panels.extend([_panel_states, _panel_error, _panel_detect, _panel_connect, _panel_lkf])
    if has_fdi_panel:
        panels.append(_panel_fdi)
    if has_sender_det:
        panels.append(_panel_sender_det)

    # --- Размещение: 2 колонки, таймлайн сверху на 2 колонки ---
    n_total = len(panels)
    t0 = float(t[0]) if len(t) else 0.0
    t1 = float(t[-1]) if len(t) else 0.0

    if include_timeline:
        n_other = n_total - 1
        nrows_other = max(1, int(math.ceil(n_other / 2))) if n_other > 0 else 1
        nrows = 1 + nrows_other
        fig = plt.figure(figsize=(16, 3.8 * nrows), constrained_layout=True)
        gs = fig.add_gridspec(nrows, 2, height_ratios=[1.0] + [1.0] * nrows_other)

        ax0 = fig.add_subplot(gs[0, :])
        panels[0](ax0)

        first_share = ax0
        axes_all = [ax0]
        for i in range(n_other):
            r = 1 + i // 2
            c = i % 2
            ax = fig.add_subplot(gs[r, c], sharex=first_share)
            panels[i + 1](ax)
            axes_all.append(ax)

        # Если последняя ячейка пустая — скрыть
        if (n_other % 2) == 1:
            ax_empty = fig.add_subplot(gs[1 + n_other // 2, 1], sharex=first_share)
            ax_empty.set_visible(False)

    else:
        nrows = max(1, int(math.ceil(n_total / 2)))
        fig = plt.figure(figsize=(16, 3.8 * nrows), constrained_layout=True)
        gs = fig.add_gridspec(nrows, 2)
        axes_all = []
        first_share = None
        for i in range(n_total):
            r = i // 2
            c = i % 2
            if first_share is None:
                ax = fig.add_subplot(gs[r, c])
                first_share = ax
            else:
                ax = fig.add_subplot(gs[r, c], sharex=first_share)
            panels[i](ax)
            axes_all.append(ax)

        if (n_total % 2) == 1:
            ax_empty = fig.add_subplot(gs[n_total // 2, 1], sharex=first_share)
            ax_empty.set_visible(False)

    # Общие ограничения оси времени
    try:
        for ax in axes_all:
            ax.set_xlim(t0, t1)
    except Exception:
        pass

    # Общая подпись времени снизу
    try:
        fig.supxlabel("Время, с")
    except Exception:
        # fallback
        if axes_all:
            axes_all[-1].set_xlabel("t, с")

    return fig

def plot_results_classic(res: Dict[str, NDArray[np.float64]],
                         dos_schedule: List[List[Tuple[float, float]]],
                         edge_attack_schedule: List[List[EdgeAttackInterval]],
                         fdi_schedule: Dict[int, List[Tuple[float, float]]],
                         topology_names: Optional[Sequence[str]] = None,
                         states_mode: str = "both") -> "plt.Figure":
    """Классический вид (как на ранних скриншотах): 3 панели."""
    t = res["t"]
    X = res["X"]
    err = res["err_max"]

    nodes = X.shape[1]
    n = X.shape[2]

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

    # 1) DoS intervals
    ax0 = axes[0]
    M = len(dos_schedule)
    if topology_names is None or len(topology_names) < M:
        names = [f"G{i+1}" for i in range(M)]
    else:
        names = list(topology_names)[:M]

    for i in range(M):
        y = M - 1 - i  # ATK1 on top
        for (a, b) in dos_schedule[i]:
            ax0.broken_barh([(a, b - a)], (y - 0.35, 0.70))
    ax0.set_yticks([M - 1 - i for i in range(M)])
    ax0.set_yticklabels([f"DoS{i+1} ({names[i]})" for i in range(M)])
    ax0.set_ylim(-0.8, M - 0.2)
    ax0.set_title("Интервалы DoS-атак (блокировка связи)")
    ax0.grid(True, axis="x")

    # 2) States
    ax1 = axes[1]
    if states_mode not in ("first", "second", "both"):
        states_mode = "both"

    def _an(j: int) -> str:
        return "лидер 0" if j == 0 else f"агент {j}"

    if states_mode == "both" and n >= 2:
        for j in range(nodes):
            ax1.plot(t, X[:, j, 0], label=f"x1: {_an(j)}")
            ax1.plot(t, X[:, j, 1], "--", label=f"x2: {_an(j)}")
        ax1.set_title("Состояния (x1 и x2)")
        ax1.legend(ncol=4, fontsize=8)
    else:
        k = 0 if states_mode == "first" else min(1, n - 1)
        for j in range(nodes):
            ax1.plot(t, X[:, j, k], label=_an(j))
        ax1.set_title(f"Состояния (компонента {'x1' if k == 0 else 'x2'})")
        ax1.legend(ncol=4, fontsize=8)
    ax1.grid(True)

    # 3) Error / divergence
    ax2 = axes[2]
    ax2.plot(t, err)
    ax2.set_title("Расхождение с лидером: max ||x_i − x0||")
    ax2.grid(True)
    ax2.set_xlabel("Время, с")

    # Ограничим ось X реальной длительностью симуляции (особенно если расписания атак выходят за T)
    try:
        axes[-1].set_xlim(float(t[0]), float(t[-1]))
    except Exception:
        pass

    fig.tight_layout()
    return fig


def plot_results(res: Dict[str, NDArray[np.float64]],
                 dos_schedule: List[List[Tuple[float, float]]],
                 edge_attack_schedule: List[List[EdgeAttackInterval]],
                 fdi_schedule: Dict[int, List[Tuple[float, float]]],
                 plot_mode: str = "all",
                 topology_names: Optional[Sequence[str]] = None,
                 states_mode: str = "both") -> "plt.Figure":
    """Диспетчер построения графиков."""
    if plot_mode == "full":
        return plot_results_full(res, dos_schedule, edge_attack_schedule, fdi_schedule,
                                 topology_names=topology_names,
                                 states_mode=states_mode if states_mode in ("first", "second", "both") else "first",
                                 include_timeline=False)
    if plot_mode == "all":
        return plot_results_full(res, dos_schedule, edge_attack_schedule, fdi_schedule,
                                 topology_names=topology_names,
                                 states_mode=states_mode if states_mode in ("first", "second", "both") else "both",
                                 include_timeline=True)
    return plot_results_classic(res, dos_schedule, edge_attack_schedule, fdi_schedule,
                               topology_names=topology_names, states_mode=states_mode)



# ---------------------------- Main (All-in-One) ----------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Unified secure consensus simulator: DoS + FDI + selective channel attacks + delay/loss/async + attack detection + joint connectivity.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--profile", default="detect", choices=[
        "baseline", "dos", "dos_fdi", "partial", "net", "detect", "joint"
    ], help="Профиль сценария (набор настроек по умолчанию).")
    p.add_argument("--scenario-file", type=str, default="",
                   help="Путь к JSON-сценарию, который переопределяет настройки (DoS/FDI/параметры симуляции/фичи).")
    p.add_argument("--dos-schedule", type=str, default="",
                   help="Быстрая подмена расписания DoS. Формат: "
                        "\"a-b,c-d; e-f,...\" (группы через ';' для каждой топологии). "
                        "Если задана одна группа — применяется ко всем топологиям.")
    p.add_argument("--plot-mode", default="all", choices=["classic", "full", "all"],
                   help="Режим построения графиков: classic (3 панели), full (все панели 6.1–6.5) или all (full + отдельная панель DoS-интервалов сверху).")
    p.add_argument("--states-mode", default="both", choices=["first", "second", "both"],
                   help="Как рисовать состояния: first/second компонента или обе.")
    p.add_argument("--export-scenario", type=str, default="",
                   help="Сохранить эффективные настройки (после профиля и overrides) в JSON-файл.")
    p.add_argument("--export-only", action="store_true", default=False,
                   help="Вместо запуска — только экспортировать сценарий и выйти.")
    p.add_argument("--list-scenarios", action="store_true", default=False,
                   help="Показать доступные встроенные профили и найденные JSON-сценарии и выйти.")
    p.add_argument("--menu", action="store_true", default=False,
                   help="Открыть консольное меню выбора сценария (профиль или JSON) перед запуском.")
    p.add_argument("--gui", action="store_true", default=False,
                   help="Запуск в графическом интерфейсе (одно окно настроек внутри программы).")
    p.add_argument("--wizard", action="store_true", default=False,
                   help="Интерактивный мастер: создать/настроить DoS/FDI (и при желании сохранить в JSON) перед запуском.")
    p.add_argument("--edit-scenario", type=str, default="",
                   help="Открыть существующий JSON-сценарий в интерактивном мастере редактирования.")
    p.add_argument("--T", type=float, default=30.0, help="Горизонт моделирования, секунды.")
    p.add_argument("--dt", type=float, default=0.002, help="Шаг интегрирования, секунды.")
    p.add_argument("--switch-period", type=float, default=10.0, help="Период переключения топологий, секунды.")
    p.add_argument("--seed", type=int, default=7, help="Случайное зерно (сеть + стохастика).")

    # Feature toggles (override profile defaults)
    p.add_argument("--no-dos", action="store_true", help="Отключить DoS-атаки (даже если профиль их включает).")
    p.add_argument("--no-fdi", action="store_true", help="Отключить FDI-атаки (даже если профиль их включает).")
    p.add_argument("--no-edge-attacks", action="store_true", help="Отключить выборочные атаки на рёбра и leader-links.")
    p.add_argument("--perfect-network", action="store_true", help="Отключить задержки/потери/асинхронность (идеальная синхронная сеть).")
    p.add_argument("--no-detection", action="store_true", help="Отключить онлайн-обнаружение атак и переключение режимов.")
    p.add_argument("--no-observer", action="store_true", help="Отключить наблюдатель подавления FDI (используются «сырые» принятые данные).")
    p.add_argument("--no-windowed-graph", action="store_true", help="Отключить оконные веса графа (6.5).")

    # Network parameters (used when not perfect-network)
    p.add_argument("--base-period", type=float, default=0.012, help="Средний период отправки по направленному каналу (асинхронность).")
    p.add_argument("--jitter", type=float, default=0.006, help="Амплитуда джиттера времени отправки.")
    p.add_argument("--delay-min", type=float, default=0.0, help="Минимальная сетевая задержка.")
    p.add_argument("--delay-max", type=float, default=0.08, help="Максимальная сетевая задержка.")
    p.add_argument("--loss-prob", type=float, default=0.08, help="Вероятность потери пакета.")
    p.add_argument("--drop-arrivals-during-dos", action="store_true", default=True, help="Выбрасывать пакеты, пришедшие в окна DoS.")

    # Joint connectivity settings (used for profile=joint by default)
    p.add_argument("--joint-window", type=float, default=20.0, help="Длина окна для проверки joint-связности и оконного управления.")

    # Diagnostics
    p.add_argument("--monitor-lkf", action="store_true", default=False, help="Включить численный монитор (в духе функционала Ляпунова–Красовского).")
    p.add_argument("--no-show", action="store_true", help="Не показывать графики (удобно для запуска без GUI).")
    p.add_argument("--save-fig", type=str, default="", help="Если задано — сохранить рисунок по этому пути (вместо и/или вместе с показом).")
    p.add_argument("--report-joint", action="store_true", default=False, help="Печатать отчёт по joint-связности по временным окнам.")
    return p.parse_args()


def build_topologies_connected() -> List[Topology]:
    # Switching topologies from Fig. 2 (Example 1) (followers 1..4, leader links in b)
    top_a = Topology("G1", build_adj(4, [(1, 4), (4, 3), (3, 2)]), b=np.array([1, 0, 1, 0], dtype=float))
    top_b = Topology("G2", build_adj(4, [(1, 4), (4, 3), (1, 2)]), b=np.array([0, 1, 0, 0], dtype=float))
    top_c = Topology("G3", build_adj(4, [(1, 4), (4, 3), (3, 2), (2, 1)]), b=np.array([0, 1, 1, 0], dtype=float))
    return [top_a, top_b, top_c]


def build_topologies_joint_disconnected() -> List[Topology]:
    # 6.5 scenario: instantaneous graphs may be disconnected, but unions are leader-reachable.
    top_a = Topology("G1_disc", build_adj(4, [(1, 2), (3, 4)]), b=np.array([1, 0, 0, 0], dtype=float))
    top_b = Topology("G2_disc", build_adj(4, [(2, 3)]),        b=np.array([0, 0, 0, 1], dtype=float))
    top_c = Topology("G3_disc", build_adj(4, [(1, 4)]),        b=np.array([0, 0, 1, 0], dtype=float))
    return [top_a, top_b, top_c]


def choose_epsilon_instant(topologies: List[Topology], eps_default: float = 0.1) -> float:
    mins = [float(np.min(np.linalg.eigvalsh(t.F()))) for t in topologies]
    m = 2.0 * min(mins)
    if m <= 0:
        raise ValueError(f"Instantaneous connectivity metric m=2*min λ_min(F_k) is nonpositive: {m}")
    eps = eps_default
    if not (0.0 < eps < m):
        eps = 0.5 * m
    eps = min(eps, 0.9 * m)
    return max(eps, 1e-3)


def choose_epsilon_joint(topologies: List[Topology], span: int = 2, eps_default: float = 0.1) -> Tuple[float, float, float]:
    lam_inst = min(float(np.min(np.linalg.eigvalsh(t.F()))) for t in topologies)
    lam_joint = min_lambda_union_consecutive(topologies, span=span)
    if lam_joint <= 0:
        raise ValueError("Joint connectivity proxy λ_min(F_union) is not positive; check topologies / leader links.")
    m_joint = 2.0 * lam_joint
    eps = eps_default
    if not (0.0 < eps < m_joint):
        eps = 0.5 * m_joint
    eps = min(eps, 0.9 * m_joint)
    eps = max(eps, 1e-3)
    return eps, lam_inst, lam_joint


def build_dos_schedule_default() -> List[List[Tuple[float, float]]]:
    return [
        [(1.0, 1.7), (4.0, 4.6), (7.5, 8.2)],
        [(11.0, 11.6), (14.3, 15.0), (18.0, 18.6)],
        [(21.0, 21.6), (24.5, 25.2), (28.0, 28.6)],
    ]


def build_fdi_demo_spec() -> Dict[str, object]:
    """Демо-настройки FDI, пригодные для экспорта в JSON."""
    return {
        "senders": {
            "2": {
                "intervals": [[6.0, 9.0], [16.0, 19.0], [26.0, 28.0]],
                "delta_type": "const",
                "delta": [14.0, -10.0]
            },
            "4": {
                "intervals": [[12.0, 13.4], [22.5, 24.0]],
                "delta_type": "sin_cos",
                "params": {"a": 8.0, "b": 6.0, "w1": 3.0, "w2": 2.0, "phi1": 0.0, "phi2": 0.0}
            }
        }
    }


def build_fdi_from_spec(fdi_spec: Dict[str, object],
                        state_dim: int = 2) -> Tuple[Dict[int, List[Tuple[float, float]]],
                                                    Callable[[float, int, int], NDArray[np.float64]]]:
    """Собирает (fdi_schedule, delta_func) из JSON-спека.

    delta_type:
      - const:   delta = [d1, d2, ...]
      - sin_cos: delta = [a*sin(w1*t+phi1), b*cos(w2*t+phi2)]  (для 2D)
    """
    senders = dict(fdi_spec.get("senders", {})) if isinstance(fdi_spec, dict) else {}
    schedule: Dict[int, List[Tuple[float, float]]] = {}
    models: Dict[int, Callable[[float], NDArray[np.float64]]] = {}

    for k, spec in senders.items():
        try:
            sender = int(k)
        except Exception:
            continue
        if not isinstance(spec, dict):
            continue

        itv: List[Tuple[float, float]] = []
        for pair in spec.get("intervals", []):
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                a, b = float(pair[0]), float(pair[1])
                if b < a:
                    a, b = b, a
                itv.append((a, b))
        if itv:
            schedule[sender] = itv

        dtype = str(spec.get("delta_type", "const")).strip().lower()
        if dtype == "sin_cos":
            params = spec.get("params", {}) if isinstance(spec.get("params", {}), dict) else {}
            a = float(params.get("a", 0.0))
            b = float(params.get("b", 0.0))
            w1 = float(params.get("w1", 1.0))
            w2 = float(params.get("w2", 1.0))
            phi1 = float(params.get("phi1", 0.0))
            phi2 = float(params.get("phi2", 0.0))

            def _m(t: float, a=a, b=b, w1=w1, w2=w2, phi1=phi1, phi2=phi2) -> NDArray[np.float64]:
                if state_dim < 2:
                    return np.array([a * math.sin(w1 * t + phi1)], dtype=float)
                return np.array([a * math.sin(w1 * t + phi1), b * math.cos(w2 * t + phi2)], dtype=float)

            models[sender] = _m
        else:
            vec = spec.get("delta", [0.0] * state_dim)
            if not isinstance(vec, (list, tuple)):
                vec = [0.0] * state_dim
            v = np.array([float(x) for x in list(vec)[:state_dim]], dtype=float)
            if v.size < state_dim:
                v = np.pad(v, (0, state_dim - v.size), mode="constant", constant_values=0.0)

            def _m(t: float, v=v) -> NDArray[np.float64]:
                return v.copy()

            models[sender] = _m

    def delta_func(t: float, sender: int, topo_idx: int) -> NDArray[np.float64]:
        m = models.get(sender, None)
        if m is None:
            return np.zeros((state_dim,), dtype=float)
        return m(float(t))

    return schedule, delta_func


def build_fdi_demo() -> Tuple[Dict[int, List[Tuple[float, float]]], Callable[[float, int, int], NDArray[np.float64]]]:
    spec = build_fdi_demo_spec()
    return build_fdi_from_spec(spec, state_dim=2)


def build_edge_attack_demo() -> List[List[EdgeAttackInterval]]:
    return [
        [EdgeAttackInterval(4.0, 5.0, attacked_edges=((4, 3),), attacked_leader_links=())],
        [EdgeAttackInterval(14.0, 15.5, attacked_edges=((1, 4),), attacked_leader_links=(2,))],
        [EdgeAttackInterval(24.0, 25.0, attacked_edges=((2, 3),), attacked_leader_links=(4,))],
    ]


def make_network_params(args: argparse.Namespace) -> NetworkParams:
    if args.perfect_network:
        return NetworkParams(
            base_period=args.dt,
            jitter=0.0,
            delay_min=0.0,
            delay_max=0.0,
            loss_prob=0.0,
            drop_arrivals_during_dos=False,
            seed=args.seed,
        )
    return NetworkParams(
        base_period=args.base_period,
        jitter=args.jitter,
        delay_min=args.delay_min,
        delay_max=args.delay_max,
        loss_prob=args.loss_prob,
        drop_arrivals_during_dos=args.drop_arrivals_during_dos,
        seed=args.seed,
    )


# ---------------------------- Scenario I/O (JSON) ----------------------------

def discover_scenario_files() -> Dict[str, str]:
    """Ищет JSON-сценарии рядом со скриптом и в папке ./scenarios."""
    out: Dict[str, str] = {}
    dirs: List[Path] = []
    try:
        base = Path(__file__).resolve().parent
        dirs.extend([base, base / "scenarios"])
    except Exception:
        pass
    cwd = Path.cwd()
    dirs.extend([cwd, cwd / "scenarios"])

    for d in dirs:
        if not d.exists() or not d.is_dir():
            continue
        for p in sorted(d.glob("*.json")):
            name = p.stem
            if name not in out:
                out[name] = str(p)
    return out


def _parse_interval_token(tok: str) -> Optional[Tuple[float, float]]:
    tok = tok.strip().replace("..", "-")
    if "-" not in tok:
        return None
    a_s, b_s = tok.split("-", 1)
    try:
        a = float(a_s.strip())
        b = float(b_s.strip())
    except Exception:
        return None
    if b < a:
        a, b = b, a
    return (a, b)


def parse_dos_schedule_string(s: str, M: int) -> List[List[Tuple[float, float]]]:
    """Формат: 'a-b,c-d; e-f,g-h; ...'  (группы по топологиям через ';')."""
    M = max(1, int(M))
    s = (s or "").strip()
    if not s:
        return [[] for _ in range(M)]
    groups = [g.strip() for g in s.split(";") if g.strip()]
    if not groups:
        return [[] for _ in range(M)]
    parsed: List[List[Tuple[float, float]]] = []
    for g in groups:
        itvs: List[Tuple[float, float]] = []
        for tok in [t.strip() for t in g.split(",") if t.strip()]:
            itv = _parse_interval_token(tok)
            if itv is not None:
                itvs.append(itv)
        parsed.append(itvs)
    if len(parsed) == 1:
        return [parsed[0] for _ in range(M)]
    if len(parsed) < M:
        parsed.extend([[] for _ in range(M - len(parsed))])
    return parsed[:M]


def load_scenario_file(path: str) -> Dict[str, object]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Scenario file not found: {path}")
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("Scenario JSON must be an object at top-level")
    return data


def export_scenario_file(path: str,
                         args: argparse.Namespace,
                         profile: str,
                         features: Dict[str, bool],
                         dos_schedule: List[List[Tuple[float, float]]],
                         fdi_spec: Dict[str, object],
                         net: NetworkParams) -> None:
    payload = {
        "meta": {"name": Path(path).stem, "generated_by": "secure_consensus_all_in_one.py"},
        "sim": {
            "profile": profile,
            "T": float(args.T),
            "dt": float(args.dt),
            "switch_period": float(args.switch_period),
            "seed": int(args.seed),
            "joint_window": float(args.joint_window)
        },
        "features": dict(features),
        "network": {
            "base_period": float(net.base_period),
            "jitter": float(net.jitter),
            "delay_min": float(net.delay_min),
            "delay_max": float(net.delay_max),
            "loss_prob": float(net.loss_prob),
            "drop_arrivals_during_dos": bool(net.drop_arrivals_during_dos),
            "seed": int(net.seed)
        },
        "plot": {
            "plot_mode": str(getattr(args, "plot_mode", "classic")),
            "states_mode": str(getattr(args, "states_mode", "both"))
        },
        "dos_schedule": [[[float(a), float(b)] for (a, b) in grp] for grp in dos_schedule],
        "fdi": fdi_spec if isinstance(fdi_spec, dict) else {}
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)




def apply_scenario_overrides(args: argparse.Namespace, scenario: Dict[str, object]) -> None:
    """Применяет секции sim/network/plot из scenario к argparse args (мягко, с проверками)."""
    if not isinstance(scenario, dict):
        return

    sim = scenario.get('sim', {})
    if isinstance(sim, dict):
        if 'profile' in sim:
            args.profile = str(sim.get('profile', args.profile))
        if 'T' in sim:
            args.T = float(sim.get('T', args.T))
        if 'dt' in sim:
            args.dt = float(sim.get('dt', args.dt))
        if 'switch_period' in sim:
            args.switch_period = float(sim.get('switch_period', args.switch_period))
        if 'seed' in sim:
            args.seed = int(sim.get('seed', args.seed))
        if 'joint_window' in sim:
            args.joint_window = float(sim.get('joint_window', args.joint_window))

    netj = scenario.get('network', {})
    if isinstance(netj, dict):
        if 'base_period' in netj:
            args.base_period = float(netj.get('base_period', args.base_period))
        if 'jitter' in netj:
            args.jitter = float(netj.get('jitter', args.jitter))
        if 'delay_min' in netj:
            args.delay_min = float(netj.get('delay_min', args.delay_min))
        if 'delay_max' in netj:
            args.delay_max = float(netj.get('delay_max', args.delay_max))
        if 'loss_prob' in netj:
            args.loss_prob = float(netj.get('loss_prob', args.loss_prob))
        if 'drop_arrivals_during_dos' in netj:
            args.drop_arrivals_during_dos = bool(netj.get('drop_arrivals_during_dos', args.drop_arrivals_during_dos))

    plotj = scenario.get('plot', {})
    if isinstance(plotj, dict):
        if 'plot_mode' in plotj:
            args.plot_mode = str(plotj.get('plot_mode', args.plot_mode))
        if 'states_mode' in plotj:
            args.states_mode = str(plotj.get('states_mode', args.states_mode))


def _ask_str(prompt: str, default: str = "") -> str:
    try:
        s = input(f"{prompt} [{default}]: ").strip()
    except Exception:
        return default
    return s if s != "" else default


def _ask_float(prompt: str, default: float) -> float:
    s = _ask_str(prompt, str(default))
    try:
        return float(s)
    except Exception:
        return float(default)


def _ask_int(prompt: str, default: int) -> int:
    s = _ask_str(prompt, str(default))
    try:
        return int(s)
    except Exception:
        return int(default)


def _ask_yesno(prompt: str, default: bool) -> bool:
    d = "y" if default else "n"
    s = _ask_str(prompt + " (y/n)", d).lower().strip()
    if s in ("y", "yes", "да", "д", "1", "true", "t"):
        return True
    if s in ("n", "no", "нет", "н", "0", "false", "f"):
        return False
    return bool(default)


def _format_intervals(itvs: Sequence[Sequence[float]]) -> str:
    parts = []
    for pair in itvs:
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            parts.append(f"{float(pair[0]):g}-{float(pair[1]):g}")
    return ",".join(parts)


def scenario_wizard(args: argparse.Namespace,
                    existing: Optional[Dict[str, object]] = None,
                    M_default: int = 3) -> Dict[str, object]:
    """Интерактивный мастер для настройки DoS/FDI и сохранения в JSON.

    Возвращает dict сценария в том же формате, что экспорт.
    """
    # глубокая копия (без copy.deepcopy зависимости от объектов)
    scenario = {}
    if isinstance(existing, dict) and existing:
        scenario = json.loads(json.dumps(existing, ensure_ascii=False))
    else:
        scenario = {}

    meta = scenario.get("meta", {}) if isinstance(scenario.get("meta", {}), dict) else {}
    sim = scenario.get("sim", {}) if isinstance(scenario.get("sim", {}), dict) else {}
    features = scenario.get("features", {}) if isinstance(scenario.get("features", {}), dict) else {}
    plotj = scenario.get("plot", {}) if isinstance(scenario.get("plot", {}), dict) else {}
    netj = scenario.get("network", {}) if isinstance(scenario.get("network", {}), dict) else {}
    dosj = scenario.get("dos_schedule", None)
    fdij = scenario.get("fdi", {}) if isinstance(scenario.get("fdi", {}), dict) else {}

    print("\n=== Мастер сценария: DoS / FDI ===")
    print("Подсказка по DoS формату:  1-1.7,4-4.6; 11-11.6; 21-21.6")
    print("  группы через ';' = по топологиям, одна группа = применится ко всем.\n")

    # SIM section
    prof_default = str(sim.get("profile", getattr(args, "profile", "detect")))
    profile = _ask_str("Базовый профиль (baseline/dos/dos_fdi/partial/net/detect/joint)", prof_default)
    sim["profile"] = profile

    sim["T"] = _ask_float("T (сек)", float(sim.get("T", getattr(args, "T", 30.0))))
    sim["dt"] = _ask_float("dt (сек)", float(sim.get("dt", getattr(args, "dt", 0.002))))
    sim["switch_period"] = _ask_float("switch_period (сек)", float(sim.get("switch_period", getattr(args, "switch_period", 10.0))))
    sim["seed"] = _ask_int("seed", int(sim.get("seed", getattr(args, "seed", 7))))
    sim["joint_window"] = _ask_float("joint_window (сек)", float(sim.get("joint_window", getattr(args, "joint_window", 20.0))))

    # синхронизируем args (чтобы сразу запускалось тем, что выбрали в мастере)
    try:
        args.profile = str(sim.get("profile", args.profile))
        args.T = float(sim.get("T", args.T))
        args.dt = float(sim.get("dt", args.dt))
        args.switch_period = float(sim.get("switch_period", args.switch_period))
        args.seed = int(sim.get("seed", args.seed))
        args.joint_window = float(sim.get("joint_window", args.joint_window))
    except Exception:
        pass

    # PLOT section
    plotj["plot_mode"] = _ask_str("plot_mode (classic/full)", str(plotj.get("plot_mode", getattr(args, "plot_mode", "classic"))))
    plotj["states_mode"] = _ask_str("states_mode (both/first/second)", str(plotj.get("states_mode", getattr(args, "states_mode", "both"))))

    try:
        args.plot_mode = str(plotj.get("plot_mode", getattr(args, "plot_mode", "classic")))
        args.states_mode = str(plotj.get("states_mode", getattr(args, "states_mode", "both")))
    except Exception:
        pass

    # FEATURE toggles (ограничимся тем, что просили — DoS/FDI)
    dos_on = _ask_yesno("Включить DoS?", bool(features.get("dos", True)))
    fdi_on = _ask_yesno("Включить FDI?", bool(features.get("fdi", True)))
    features["dos"] = dos_on
    features["fdi"] = fdi_on

    # DoS schedule
    if dos_on:
        ds_default_str = ""
        if isinstance(dosj, list) and dosj:
            # попробуем собрать компактную строку (если M совпадает)
            grp_strs = []
            for grp in dosj[:max(1, int(M_default))]:
                grp_strs.append(_format_intervals(grp if isinstance(grp, list) else []))
            ds_default_str = "; ".join(grp_strs).strip("; ").strip()
        if not ds_default_str:
            ds_default_str = "1-1.7,4-4.6; 11  ;  "  # подсказка/заглушка

        s = _ask_str("DoS расписание", ds_default_str).strip()
        # если пользователь оставил «пустые» группы, parse_* всё равно отработает
        dos_schedule = parse_dos_schedule_string(s, M_default)
        scenario["dos_schedule"] = [[[float(a), float(b)] for (a, b) in grp] for grp in dos_schedule]
    else:
        scenario["dos_schedule"] = [[] for _ in range(max(1, int(M_default)))]

    # FDI spec
    if fdi_on:
        senders = {}
        existing_senders = {}
        if isinstance(fdij.get("senders", {}), dict):
            existing_senders = dict(fdij.get("senders", {}))

        # default senders list
        default_sender_list = ",".join(sorted([str(k) for k in existing_senders.keys()], key=lambda x: int(x) if x.isdigit() else 10**9))
        if not default_sender_list:
            default_sender_list = "2,4"

        sender_csv = _ask_str("Отправители-нарушители (номера агентов через запятую)", default_sender_list)
        sender_ids = []
        for tok in [t.strip() for t in sender_csv.split(",") if t.strip()]:
            try:
                sender_ids.append(int(tok))
            except Exception:
                pass

        for sid in sender_ids:
            skey = str(sid)
            es = existing_senders.get(skey, {}) if isinstance(existing_senders.get(skey, {}), dict) else {}

            itv_default = ""
            if isinstance(es.get("intervals", []), list) and es.get("intervals", []):
                itv_default = _format_intervals(es.get("intervals", []))
            if not itv_default:
                itv_default = "6-9,16-19,26-28"

            itv_str = _ask_str(f"FDI интервалы для sender={sid}", itv_default)
            itvs = []
            for tok in [t.strip() for t in itv_str.split(",") if t.strip()]:
                itv = _parse_interval_token(tok)
                if itv is not None:
                    itvs.append([float(itv[0]), float(itv[1])])

            dtype_default = str(es.get("delta_type", "const"))
            dtype = _ask_str(f"delta_type для sender={sid} (const/sin_cos)", dtype_default).strip().lower()
            spec = {"intervals": itvs, "delta_type": dtype}

            if dtype == "sin_cos":
                params = es.get("params", {}) if isinstance(es.get("params", {}), dict) else {}
                a = _ask_float(f"a (амплитуда sin) для sender={sid}", float(params.get("a", 8.0)))
                b = _ask_float(f"b (амплитуда cos) для sender={sid}", float(params.get("b", 6.0)))
                w1 = _ask_float(f"w1 (частота sin) для sender={sid}", float(params.get("w1", 3.0)))
                w2 = _ask_float(f"w2 (частота cos) для sender={sid}", float(params.get("w2", 2.0)))
                phi1 = _ask_float(f"phi1 (фаза sin) для sender={sid}", float(params.get("phi1", 0.0)))
                phi2 = _ask_float(f"phi2 (фаза cos) для sender={sid}", float(params.get("phi2", 0.0)))
                spec["params"] = {"a": a, "b": b, "w1": w1, "w2": w2, "phi1": phi1, "phi2": phi2}
            else:
                # const vector
                vec_default = es.get("delta", [14.0, -10.0])
                if not isinstance(vec_default, (list, tuple)):
                    vec_default = [14.0, -10.0]
                vec_default_str = ",".join([str(float(x)) for x in list(vec_default)[:2]])
                vec_str = _ask_str(f"delta вектор (d1,d2) для sender={sid}", vec_default_str)
                parts = []
                for tok in [t.strip() for t in vec_str.split(",") if t.strip()]:
                    try:
                        parts.append(float(tok))
                    except Exception:
                        pass
                if len(parts) < 2:
                    parts = (parts + [0.0, 0.0])[:2]
                spec["delta"] = [float(parts[0]), float(parts[1])]

            senders[skey] = spec

        scenario["fdi"] = {"senders": senders}
    else:
        scenario["fdi"] = {}

    # Keep/merge network if present
    if not isinstance(netj, dict):
        netj = {}
    # Если пользователь не заполнял ранее — возьмём из args, чтобы экспорт был «рабочим»
    if "base_period" not in netj:
        netj["base_period"] = float(getattr(args, "base_period", 0.012))
    if "jitter" not in netj:
        netj["jitter"] = float(getattr(args, "jitter", 0.006))
    if "delay_min" not in netj:
        netj["delay_min"] = float(getattr(args, "delay_min", 0.0))
    if "delay_max" not in netj:
        netj["delay_max"] = float(getattr(args, "delay_max", 0.08))
    if "loss_prob" not in netj:
        netj["loss_prob"] = float(getattr(args, "loss_prob", 0.08))
    if "drop_arrivals_during_dos" not in netj:
        netj["drop_arrivals_during_dos"] = bool(getattr(args, "drop_arrivals_during_dos", True))
    scenario["network"] = netj

    # Meta
    if not isinstance(meta, dict):
        meta = {}
    if "name" not in meta:
        meta["name"] = "custom"
    meta["edited_by"] = "wizard"
    scenario["meta"] = meta
    scenario["sim"] = sim
    scenario["features"] = features
    scenario["plot"] = plotj

    # Save?
    if _ask_yesno("Сохранить сценарий в JSON файл?", True):
        default_path = ""
        try:
            base = Path(__file__).resolve().parent / "scenarios"
            base.mkdir(parents=True, exist_ok=True)
            ts = __import__("datetime").datetime.now().strftime("%Y%m%d_%H%M%S")
            default_path = str(base / f"scenario_{ts}.json")
        except Exception:
            default_path = f"scenario_{__import__('datetime').datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        out_path = _ask_str("Путь для сохранения", default_path).strip()
        if out_path:
            try:
                export_scenario_file(out_path, args=args, profile=sim.get("profile", getattr(args, "profile", "detect")),
                                     features=features, dos_schedule=[[(float(a), float(b)) for a, b in grp] for grp in scenario.get("dos_schedule", [[] for _ in range(M_default)])],
                                     fdi_spec=scenario.get("fdi", {}) if isinstance(scenario.get("fdi", {}), dict) else {},
                                     net=make_network_params(args) if not getattr(args, "perfect_network", False) else NetworkParams(base_period=args.dt, jitter=0.0, delay_min=0.0, delay_max=0.0, loss_prob=0.0,
                                                                                                                        drop_arrivals_during_dos=False, seed=args.seed))
                print(f"Сохранено: {out_path}")
                meta["saved_path"] = out_path
                scenario["meta"] = meta
            except Exception as e:
                print(f"Не удалось сохранить сценарий: {e}")

    print("=== Мастер завершён ===\n")
    return scenario


# ---------------------------- GUI: one-window настройки ----------------------------

def make_default_args() -> argparse.Namespace:
    """Создаёт args с теми же значениями по умолчанию, что и parse_args().

    Нужно для GUI (мы не хотим зависеть от sys.argv и не хотим .bat/.cmd).
    """
    return argparse.Namespace(
        profile="detect",
        scenario_file="",
        dos_schedule="",
        plot_mode="all",
        states_mode="both",
        export_scenario="",
        export_only=False,
        list_scenarios=False,
        menu=False,
        gui=False,
        wizard=False,
        edit_scenario="",
        T=30.0,
        dt=0.002,
        switch_period=10.0,
        seed=7,
        no_dos=False,
        no_fdi=False,
        no_edge_attacks=False,
        perfect_network=False,
        no_detection=False,
        no_observer=False,
        no_windowed_graph=False,
        base_period=0.012,
        jitter=0.006,
        delay_min=0.0,
        delay_max=0.08,
        loss_prob=0.08,
        drop_arrivals_during_dos=True,
        joint_window=20.0,
        monitor_lkf=False,
        no_show=False,
        save_fig="",
        report_joint=False,
    )


def _intervals_to_text(itvs: Sequence[Tuple[float, float]]) -> str:
    return ",".join([f"{float(a):g}-{float(b):g}" for a, b in itvs])


def _parse_intervals_csv(s: str) -> List[List[float]]:
    out: List[List[float]] = []
    s = (s or "").strip()
    if not s:
        return out
    for tok in [t.strip() for t in s.split(",") if t.strip()]:
        itv = _parse_interval_token(tok)
        if itv is not None:
            out.append([float(itv[0]), float(itv[1])])
    return out


def _parse_kv_params(s: str) -> Dict[str, float]:
    """Парсер вида: a=8,b=6,w1=3,w2=2,phi1=0,phi2=0"""
    out: Dict[str, float] = {}
    s = (s or "").strip()
    if not s:
        return out
    for part in [p.strip() for p in s.split(",") if p.strip()]:
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        k = k.strip()
        try:
            out[k] = float(v.strip())
        except Exception:
            continue
    return out


def run_simulation_return_fig(args: argparse.Namespace,
                              scenario: Optional[Dict[str, object]] = None) -> "plt.Figure":
    """Запуск симуляции по args+scenario и возврат Figure (без plt.show()).

    Используется GUI. CLI-режим может продолжать пользоваться main().
    """
    scenario = scenario or {}

    # Example 1 system matrices
    A = np.array([[0.0, -1.0],
                  [2.0,  1.0]])
    B1 = np.array([[1.0, 0.0],
                   [0.0, 2.0]])
    B2 = np.array([[0.0],
                   [1.0]])

    Q = 5.0 * np.eye(2)
    R = 0.1 * np.eye(2)

    # -------------------- profile presets --------------------
    profile = args.profile

    # Defaults per profile
    enable_dos = profile in ("dos", "dos_fdi", "partial", "net", "detect")
    enable_fdi = profile in ("dos_fdi", "partial", "net", "detect")
    enable_edges = profile in ("partial", "net", "detect")
    enable_network = profile in ("net", "detect", "joint")
    enable_detection = profile in ("detect", "joint")
    enable_observer = profile in ("dos_fdi", "partial", "net", "detect", "joint")
    use_windowed_graph = profile == "joint"
    passive_dos_model = profile in ("dos", "dos_fdi", "partial")

    # Scenario feature overrides (JSON -> features)
    featj = scenario.get('features', {})
    if isinstance(featj, dict):
        if 'dos' in featj: enable_dos = bool(featj.get('dos'))
        if 'fdi' in featj: enable_fdi = bool(featj.get('fdi'))
        if 'edge_attacks' in featj: enable_edges = bool(featj.get('edge_attacks'))
        if 'network' in featj: enable_network = bool(featj.get('network'))
        if 'detection' in featj: enable_detection = bool(featj.get('detection'))
        if 'observer' in featj: enable_observer = bool(featj.get('observer'))
        if 'windowed_graph' in featj: use_windowed_graph = bool(featj.get('windowed_graph'))
        if 'passive_dos_model' in featj: passive_dos_model = bool(featj.get('passive_dos_model'))

    # Overrides (args)
    if getattr(args, 'no_dos', False):
        enable_dos = False
    if getattr(args, 'no_fdi', False):
        enable_fdi = False
    if getattr(args, 'no_edge_attacks', False):
        enable_edges = False
    if getattr(args, 'no_detection', False):
        enable_detection = False
    if getattr(args, 'no_observer', False):
        enable_observer = False
    if getattr(args, 'no_windowed_graph', False):
        use_windowed_graph = False
    if getattr(args, 'perfect_network', False):
        enable_network = False

    # Topologies and epsilon selection
    if profile == "joint":
        topologies = build_topologies_joint_disconnected()
        epsilon, _, _ = choose_epsilon_joint(topologies, span=2, eps_default=0.1)
    else:
        topologies = build_topologies_connected()
        epsilon = choose_epsilon_instant(topologies, eps_default=0.1)

    P = solve_hinf_are(A, B1, B2, Q, R, epsilon)
    K = (1.0 / epsilon) * np.linalg.inv(R) @ B1.T @ P

    # Schedules / attacks
    M = len(topologies)
    dos_schedule = build_dos_schedule_default() if enable_dos else [[] for _ in range(M)]
    if len(dos_schedule) != M:
        if len(dos_schedule) < M:
            dos_schedule.extend([[] for _ in range(M - len(dos_schedule))])
        dos_schedule = dos_schedule[:M]

    # Scenario override (JSON) -> dos_schedule
    if isinstance(scenario.get("dos_schedule", None), list):
        try:
            ds: List[List[Tuple[float, float]]] = []
            for grp in scenario.get("dos_schedule", []):
                g: List[Tuple[float, float]] = []
                if isinstance(grp, list):
                    for pair in grp:
                        if isinstance(pair, (list, tuple)) and len(pair) == 2:
                            a, b = float(pair[0]), float(pair[1])
                            if b < a:
                                a, b = b, a
                            g.append((a, b))
                ds.append(g)
            if ds:
                if len(ds) < M:
                    ds.extend([[] for _ in range(M - len(ds))])
                dos_schedule = ds[:M]
        except Exception:
            pass

    # Quick override from CLI string
    if getattr(args, "dos_schedule", ""):
        dos_schedule = parse_dos_schedule_string(args.dos_schedule, M)

    edge_attack_schedule = build_edge_attack_demo() if enable_edges else [[] for _ in range(M)]
    if len(edge_attack_schedule) != M:
        if len(edge_attack_schedule) < M:
            edge_attack_schedule.extend([[] for _ in range(M - len(edge_attack_schedule))])
        edge_attack_schedule = edge_attack_schedule[:M]

    fdi_spec: Dict[str, object] = {}
    if enable_fdi:
        fdi_spec = scenario.get("fdi", {}) if isinstance(scenario.get("fdi", {}), dict) else {}
        if not (isinstance(fdi_spec.get("senders", {}), dict) and fdi_spec.get("senders", {})):
            fdi_spec = build_fdi_demo_spec()
        fdi_schedule, delta_func = build_fdi_from_spec(fdi_spec, state_dim=2)
    else:
        fdi_schedule, delta_func = {}, None
        fdi_spec = {}

    # Network (6.3)
    if enable_network:
        net = make_network_params(args)
    else:
        net = NetworkParams(base_period=args.dt, jitter=0.0, delay_min=0.0, delay_max=0.0, loss_prob=0.0,
                            drop_arrivals_during_dos=False, seed=args.seed)

    # Observer params (6.1) and detection params (6.4)
    obs = FDIObserverParams(L_gain=4.0, alpha=1.2, gamma=7.0, d_max=25.0)
    detect = DetectionParams()

    res = simulate(
        topologies=topologies,
        dos_schedule=dos_schedule,
        edge_attack_schedule=edge_attack_schedule,
        fdi_schedule=fdi_schedule,
        delta_func=delta_func,
        net=net,
        A=A, B1=B1, B2=B2, K=K,
        obs=obs,
        enable_observer=enable_observer,
        adaptive_reweight=True,
        monitor_lkf=bool(getattr(args, 'monitor_lkf', False)),
        detect=detect,
        enable_detection=enable_detection,
        mode_switching=True,
        K_self=None,
        passive_dos_model=passive_dos_model,
        joint_window=float(getattr(args, 'joint_window', 20.0)),
        use_windowed_graph=use_windowed_graph,
        T=float(getattr(args, 'T', 30.0)),
        dt=float(getattr(args, 'dt', 0.002)),
        switch_period=float(getattr(args, 'switch_period', 10.0)),
        seed=int(getattr(args, 'seed', 7)),
    )

    fig = plot_results(res, dos_schedule, edge_attack_schedule, fdi_schedule,
                       plot_mode=str(getattr(args, 'plot_mode', 'all')),
                       topology_names=[t.name for t in topologies],
                       states_mode=str(getattr(args, 'states_mode', 'both')))
    return fig


def launch_gui() -> None:
    """Единое окно настроек: всё настраивается внутри программы."""
    try:
        import tkinter as tk
        from tkinter import ttk, filedialog, messagebox
    except Exception as e:
        # В режиме .pyw консоли нет. Дадим понятную ошибку наверх,
        # чтобы внешний launcher смог показать MessageBox и записать лог.
        raise RuntimeError(
            "GUI недоступен (tkinter не найден). Установи Python с поддержкой Tk/Tcl (tkinter)."
        ) from e

    # ---------------- GUI root ----------------
    root = tk.Tk()
    root.title("Secure Consensus — настройки и запуск")
    root.geometry("1020x760")

    # ---------------- vars ----------------
    # В GUI показываем понятные подписи на русском, но внутренняя логика
    # использует короткие машинные значения (baseline/dos/...; all/full/classic).
    PROFILE_LABELS = {
        "baseline": "Без атак (чистый консенсус)",
        "dos": "Только DoS (блокировка связи)",
        "dos_fdi": "DoS + FDI (блокировка + подмена данных)",
        "partial": "Выборочные атаки на каналы (рёбра/связь с лидером)",
        "net": "Нестабильная сеть (задержки/потери/джиттер)",
        "detect": "Защита (детектор атак + наблюдатель FDI)",
        "joint": "Joint‑связность (анализ связности в окне)",
    }
    PROFILE_FROM_LABEL = {v: k for k, v in PROFILE_LABELS.items()}

    PLOT_LABELS = {
        "all": "Все графики + таймлайн DoS сверху (рекомендуется)",
        "full": "Все графики 6.1–6.5 (без отдельного таймлайна DoS)",
        "classic": "Классика: 3 панели (DoS / состояния / расхождение)",
    }
    PLOT_FROM_LABEL = {v: k for k, v in PLOT_LABELS.items()}

    STATES_LABELS = {
        "both": "Обе компоненты: x1 и x2",
        "first": "Только x1",
        "second": "Только x2",
    }
    STATES_FROM_LABEL = {v: k for k, v in STATES_LABELS.items()}

    TYPE_LABELS = {
        "const": "Постоянная подмена",
        "sin_cos": "Синус/косинус",
    }
    TYPE_FROM_LABEL = {v: k for k, v in TYPE_LABELS.items()}

    v_profile = tk.StringVar(value=PROFILE_LABELS["detect"])
    v_plot_mode = tk.StringVar(value=PLOT_LABELS["all"])
    v_states_mode = tk.StringVar(value=STATES_LABELS["both"])

    v_T = tk.DoubleVar(value=30.0)
    v_dt = tk.DoubleVar(value=0.002)
    v_switch = tk.DoubleVar(value=10.0)
    v_seed = tk.IntVar(value=7)
    v_joint = tk.DoubleVar(value=20.0)

    # features
    v_feat_dos = tk.BooleanVar(value=True)
    v_feat_fdi = tk.BooleanVar(value=True)
    v_feat_edges = tk.BooleanVar(value=True)
    v_feat_network = tk.BooleanVar(value=True)
    v_feat_detect = tk.BooleanVar(value=True)
    v_feat_observer = tk.BooleanVar(value=True)
    v_feat_window = tk.BooleanVar(value=False)
    v_feat_passive = tk.BooleanVar(value=False)

    # network
    v_perfect_net = tk.BooleanVar(value=False)
    v_base_period = tk.DoubleVar(value=0.012)
    v_jitter = tk.DoubleVar(value=0.006)
    v_delay_min = tk.DoubleVar(value=0.0)
    v_delay_max = tk.DoubleVar(value=0.08)
    v_loss_prob = tk.DoubleVar(value=0.08)
    v_drop_dos = tk.BooleanVar(value=True)

    # output
    v_monitor_lkf = tk.BooleanVar(value=False)
    v_report_joint = tk.BooleanVar(value=False)
    v_no_show = tk.BooleanVar(value=False)
    v_save_fig = tk.StringVar(value="")

    # DoS schedule strings (3 группы)
    _ds_default = build_dos_schedule_default()
    v_dos_g1 = tk.StringVar(value=_intervals_to_text(_ds_default[0]))
    v_dos_g2 = tk.StringVar(value=_intervals_to_text(_ds_default[1]))
    v_dos_g3 = tk.StringVar(value=_intervals_to_text(_ds_default[2]))

    # FDI sender rows
    sender_rows: List[Dict[str, tk.Variable]] = []

    def _add_sender_row(sender: int = 2,
                        intervals: str = "6-9,16-19,26-28",
                        delta_type: str = "const",
                        delta: str = "14,-10",
                        params: str = "a=8,b=6,w1=3,w2=2,phi1=0,phi2=0"):
        row = {
            "sender": tk.IntVar(value=int(sender)),
            "intervals": tk.StringVar(value=str(intervals)),
            "delta_type": tk.StringVar(value=str(TYPE_LABELS.get(str(delta_type), str(delta_type)))),
            "delta": tk.StringVar(value=str(delta)),
            "params": tk.StringVar(value=str(params)),
        }
        sender_rows.append(row)
        # Важно: рендер вызываем отдельно (после того + когда UI уже собран).

    # prefill typical two senders
    _add_sender_row(2, "6-9,16-19,26-28", "const", "14,-10")
    _add_sender_row(4, "12-13.4,22.5-24", "sin_cos", "", "a=8,b=6,w1=3,w2=2,phi1=0,phi2=0")

    # ---------------- layout ----------------
    nb = ttk.Notebook(root)
    nb.pack(fill="both", expand=True)

    tab_main = ttk.Frame(nb)
    tab_att = ttk.Frame(nb)
    tab_net = ttk.Frame(nb)
    tab_io = ttk.Frame(nb)
    tab_help = ttk.Frame(nb)
    tab_log = ttk.Frame(nb)
    nb.add(tab_main, text="Симуляция")
    nb.add(tab_att, text="Атаки (DoS/FDI)")
    nb.add(tab_net, text="Сеть")
    nb.add(tab_io, text="Графики/Вывод")
    nb.add(tab_help, text="Справка")
    nb.add(tab_log, text="Лог")

    # ---------------- log widget ----------------
    log_frame = ttk.Frame(tab_log)
    log_frame.pack(fill="both", expand=True)
    txt = tk.Text(log_frame, wrap="word")
    log_scroll = ttk.Scrollbar(log_frame, orient="vertical", command=txt.yview)
    txt.configure(yscrollcommand=log_scroll.set)
    txt.pack(side="left", fill="both", expand=True)
    log_scroll.pack(side="right", fill="y")

    class _TextWriter:
        def write(self, s: str):
            if not s:
                return
            def _ins():
                try:
                    txt.insert("end", s)
                    txt.see("end")
                except Exception:
                    pass
            try:
                root.after(0, _ins)
            except Exception:
                pass
        def flush(self):
            return

    # ---------------- help tab ----------------
    help_frame = ttk.Frame(tab_help)
    help_frame.pack(fill="both", expand=True)
    help_txt = tk.Text(help_frame, wrap="word")
    help_scroll = ttk.Scrollbar(help_frame, orient="vertical", command=help_txt.yview)
    help_txt.configure(yscrollcommand=help_scroll.set)
    help_txt.pack(side="left", fill="both", expand=True)
    help_scroll.pack(side="right", fill="y")
    _HELP = """\
Secure Consensus — встроенная справка (подробно)

ВАЖНО
  • Всё настраивается внутри этой программы (вкладки сверху).
  • Никакие README/руководства рядом не нужны: всё описание здесь.
  • Если что‑то пошло не так — открой вкладку «Лог» или файл crash.log рядом с программой.

1) Что это за программа
  Это симулятор защищённого консенсуса «лидер–ведомые» (leader–following):
    • Агент 0 — лидер (опорная траектория/сигнал).
    • Агенты 1..N — ведомые (дроны), пытаются согласоваться с лидером.
  Состояние каждого агента — 2‑мерный вектор x=[x1, x2].
  В программе реализованы модули из разделов 6.1–6.5:
    6.1 — подавление/компенсация FDI (наблюдатель),
    6.2 — устойчивость при DoS,
    6.3 — асинхронная сеть (задержки/потери/джиттер),
    6.4 — обнаружение атак (DoS/FDI) и переключение режимов,
    6.5 — связность графа и joint‑связность (окно объединения топологий).

2) Быстрый старт (3 шага)
  1) Вкладка «Симуляция»: выбери «Сценарий (профиль)».
  2) Вкладка «Атаки (DoS/FDI)»: задай интервалы атак (если нужны).
  3) Вкладка «Графики/Вывод»: оставь «Набор графиков = Все графики».
     Нажми «Запустить моделирование».

3) Сценарии (профили) — что включено по умолчанию
  • Без атак — чистый консенсус.
  • Только DoS — включены интервалы DoS (блокировка связи).
  • DoS + FDI — DoS + подмена данных от выбранных отправителей.
  • Выборочные атаки — компрометация отдельных рёбер/связей с лидером по расписанию.
  • Нестабильная сеть — задержки/потери/асинхронность (6.3).
  • Защита — включает детектор (6.4) и наблюдатель подавления FDI (6.1).
  • Joint‑связность — включает расчёт показателей совместной связности (6.5).

4) Вкладка «Симуляция» — ключевые параметры (что означает)
  • Длительность T (сек) — сколько секунд моделируем.
  • Шаг интегрирования dt (сек) — чем меньше, тем точнее (и медленнее).
  • Период переключения топологий — как часто меняется G1/G2/G3.
  • Случайное зерно (seed) — фиксирует случайность (чтобы повторять результаты).
  • Окно joint‑связности — длина окна для объединения топологий в 6.5.
  • Модули (галочки) — включают/выключают части алгоритма:
      DoS — моделирование окон блокировки связи,
      FDI — подмена данных (False Data Injection),
      Атаки на рёбра/связь с лидером — выборочная компрометация каналов,
      Нестабильная сеть — задержки/потери/джиттер (6.3),
      Обнаружение атак — детектор и переключение режимов (6.4),
      Наблюдатель подавления FDI — компенсация подмены (6.1),
      Оконный граф/Joint‑связность — расчёт λ_min (6.5),
      Пассивная DoS‑модель — во время DoS управление «замирает» (u=0).

5) Вкладка «Атаки (DoS/FDI)» — как задавать интервалы (с примерами)

  5.1 DoS — блокировка связи
    DoS задаётся отдельно для каждой из 3 топологий (G1, G2, G3).
    Формат интервалов:
      1-1.7, 4-4.6, 7.5-8.2
    Это означает: DoS активен на [1;1.7], [4;4.6], [7.5;8.2] секунд.

    Пример (типовой):
      G1: 1-2, 9-11
      G2: 3-4.5
      G3: 6-7, 12-13

  5.2 FDI — подмена данных от выбранного отправителя
    FDI задаётся по отправителям (sender = номер агента, который «врет»).
    Для каждого отправителя задаются интервалы и тип подмены:

    • Постоянная подмена:
        Δ = [d1, d2]
      Пример:
        Отправитель 2, интервалы 6-9,16-19,26-28, Δ = 14,-10

    • Синус/косинус:
        Δ(t) = [a*sin(w1*t+phi1), b*cos(w2*t+phi2)]
      Пример:
        Отправитель 4, интервалы 12-13.4,22.5-24,
        params: a=8,b=6,w1=3,w2=2,phi1=0,phi2=0

  Пояснение важное:
    DoS мешает доставке сообщений (связь «падает» на интервалах).
    FDI не обрывает связь, а искажает передаваемые данные (приходит, но с подменой).

6) Вкладка «Сеть» — как работает (6.3)
  Если «Идеальная сеть» включена — сообщения приходят сразу, без потерь.
  Если выключена — включается модель сети:
    • Период отправки (base_period) — как часто агент шлёт данные.
    • Джиттер (jitter) — случайный сдвиг момента отправки.
    • Задержка min/max — диапазон задержки доставки.
    • Вероятность потерь (loss_prob) — шанс потерять пакет.
    • «Выбрасывать пакеты во время DoS» — пакеты, пришедшие в DoS‑окно, удаляются.

7) Вкладка «Графики/Вывод» — что означает каждый график

  Режим «Все графики» показывает полный набор + таймлайн DoS сверху.

  7.1 Интервалы DoS‑атак (таймлайн)
    Полосы на оси времени показывают, когда активен DoS по G1/G2/G3.

  7.2 Состояния
    Линии x1/x2 для лидера и ведомых.
    Идеально: ведомые сходятся к траектории лидера.

  7.3 Расхождение с лидером: max ||x_i − x0||
    В каждый момент времени берётся максимум по ведомым (1..N):
      max_i ||x_i(t) − x0(t)||
    Чем меньше — тем лучше согласование.

  7.4 Обнаружение атак и режимы (6.4)
    Показывает:
      • фактическую атаку vs обнаруженную (DoS/FDI),
      • переключение защитных режимов,
      • долю времени, когда система в «локальном резервном режиме» (если применяется).

  7.5 Связность (6.5): λ_min(F(t)) и (опционально) λ_min(F_union)
    • λ_min(F(t)) — мгновенная связность (по текущей топологии).
    • λ_min(F_union) — связность объединения топологий в joint‑окне.
    Если λ_min близка к нулю/отрицательна — связность плохая, консенсус хуже.

  7.6 FDI: истинная подмена Δ vs оценка подмены d̂ (если FDI включена)
    • Δ — “что реально подмешали”
    • d̂ — “что наблюдатель оценил и попытался компенсировать”
    Чем ближе d̂ к Δ — тем лучше подавление FDI.

  7.7 Доли обнаружения по отправителям (если доступны)
    Для каждого sender показывает долю обнаружения/срабатывания детектора.

  Режим «Классика» — только 3 панели:
    • DoS интервалы
    • Состояния
    • Расхождение max||xi−x0||

8) Примеры “как быстро получить нужный сценарий”
  • Хочу увидеть только DoS:
      Профиль: «Только DoS»
      В «Атаки» заполняю интервалы в G1/G2/G3
      Графики: all или classic

  • Хочу DoS + FDI и включить защиту:
      Профиль: «Защита»
      В «Атаки» добавляю отправителей FDI (2 и/или 4), задаю интервалы
      Графики: all

  • Хочу проверить сеть с потерями:
      Профиль: «Нестабильная сеть» или «Защита»
      Вкладка «Сеть»: отключаю «Идеальная сеть», ставлю delay/loss/jitter

9) Частые проблемы и решения
  • Не запускается GUI:
      Проверь, что установлен Python с tkinter (обычно ставится вместе с Python).
      Смотри crash.log рядом с программой.
  • Ошибки установки пакетов:
      Проверь Интернет/прокси. Смотри install.log.
  • Графики “не влезают”:
      Включи «Все графики» — там сетка 2 колонки и всё видно.
      Увеличь окно или уменьши масштаб Windows.

Если хочешь — можно сохранять сценарии в JSON прямо из программы:
  вкладка «Симуляция» → «Сохранить JSON…» и потом «Загрузить JSON…».
    """
    help_txt.insert("1.0", _HELP)
    help_txt.configure(state="disabled")

    # ---------------- tab_main (sim) ----------------
    frm = ttk.Frame(tab_main, padding=10)
    frm.pack(fill="both", expand=True)

    ttk.Label(frm, text="Сценарий (профиль):").grid(row=0, column=0, sticky="w")
    cmb = ttk.Combobox(frm, textvariable=v_profile,
                       values=[PROFILE_LABELS[k] for k in ["baseline","dos","dos_fdi","partial","net","detect","joint"]],
                       state="readonly", width=52)
    cmb.grid(row=0, column=1, sticky="w")

    ttk.Label(frm, text="Длительность моделирования T, сек:").grid(row=1, column=0, sticky="w")
    ttk.Entry(frm, textvariable=v_T, width=12).grid(row=1, column=1, sticky="w")
    ttk.Label(frm, text="Шаг интегрирования dt, сек:").grid(row=1, column=2, sticky="w")
    ttk.Entry(frm, textvariable=v_dt, width=12).grid(row=1, column=3, sticky="w")

    ttk.Label(frm, text="Период переключения топологий, сек:").grid(row=2, column=0, sticky="w")
    ttk.Entry(frm, textvariable=v_switch, width=12).grid(row=2, column=1, sticky="w")
    ttk.Label(frm, text="Случайное зерно (seed):").grid(row=2, column=2, sticky="w")
    ttk.Entry(frm, textvariable=v_seed, width=12).grid(row=2, column=3, sticky="w")

    ttk.Label(frm, text="Окно joint-связности (joint_window), сек:").grid(row=3, column=0, sticky="w")
    ttk.Entry(frm, textvariable=v_joint, width=12).grid(row=3, column=1, sticky="w")

    # feature checkboxes
    feat_box = ttk.LabelFrame(frm, text="Модули", padding=8)
    feat_box.grid(row=4, column=0, columnspan=4, sticky="we", pady=(10, 0))
    for i, (lab, var) in enumerate([
        ("DoS: блокировка обмена (окна DoS)", v_feat_dos),
        ("FDI: подмена данных (False Data Injection)", v_feat_fdi),
        ("Атака на отдельные каналы (рёбра) / связь с лидером", v_feat_edges),
        ("Сеть: задержки / потери / асинхронность", v_feat_network),
        ("Детектор атак + переключение режимов (6.4)", v_feat_detect),
        ("Наблюдатель подавления FDI (6.1)", v_feat_observer),
        ("Оконная связность и управление (6.5)", v_feat_window),
        ("Пассивная DoS-модель: при DoS управление u=0", v_feat_passive),
    ]):
        ttk.Checkbutton(feat_box, text=lab, variable=var).grid(row=i//2, column=i%2, sticky="w", padx=6, pady=2)

    # scenario load/save
    scen_box = ttk.LabelFrame(frm, text="Сценарий (JSON)", padding=8)
    scen_box.grid(row=5, column=0, columnspan=4, sticky="we", pady=(10, 0))
    lbl_loaded = ttk.Label(scen_box, text="(не загружен)")
    lbl_loaded.grid(row=0, column=0, sticky="w")

    loaded_scenario: Dict[str, object] = {}

    def _apply_loaded_to_ui(scn: Dict[str, object]):
        nonlocal loaded_scenario
        loaded_scenario = scn
        # sim
        sim = scn.get("sim", {}) if isinstance(scn.get("sim", {}), dict) else {}
        prof = str(sim.get("profile", "detect"))
        if prof in PROFILE_LABELS:
            v_profile.set(PROFILE_LABELS[prof])
        if "T" in sim: v_T.set(float(sim["T"]))
        if "dt" in sim: v_dt.set(float(sim["dt"]))
        if "switch_period" in sim: v_switch.set(float(sim["switch_period"]))
        if "seed" in sim: v_seed.set(int(sim["seed"]))
        if "joint_window" in sim: v_joint.set(float(sim["joint_window"]))
        # plot
        plotj = scn.get("plot", {}) if isinstance(scn.get("plot", {}), dict) else {}
        if "plot_mode" in plotj:
            pm = str(plotj["plot_mode"]) 
            if pm in PLOT_LABELS:
                v_plot_mode.set(PLOT_LABELS[pm])
        if "states_mode" in plotj:
            sm = str(plotj["states_mode"]) 
            if sm in STATES_LABELS:
                v_states_mode.set(STATES_LABELS[sm])
        # features
        feat = scn.get("features", {}) if isinstance(scn.get("features", {}), dict) else {}
        if "dos" in feat: v_feat_dos.set(bool(feat["dos"]))
        if "fdi" in feat: v_feat_fdi.set(bool(feat["fdi"]))
        if "edge_attacks" in feat: v_feat_edges.set(bool(feat["edge_attacks"]))
        if "network" in feat: v_feat_network.set(bool(feat["network"]))
        if "detection" in feat: v_feat_detect.set(bool(feat["detection"]))
        if "observer" in feat: v_feat_observer.set(bool(feat["observer"]))
        if "windowed_graph" in feat: v_feat_window.set(bool(feat["windowed_graph"]))
        if "passive_dos_model" in feat: v_feat_passive.set(bool(feat["passive_dos_model"]))
        # network
        netj = scn.get("network", {}) if isinstance(scn.get("network", {}), dict) else {}
        if "base_period" in netj: v_base_period.set(float(netj["base_period"]))
        if "jitter" in netj: v_jitter.set(float(netj["jitter"]))
        if "delay_min" in netj: v_delay_min.set(float(netj["delay_min"]))
        if "delay_max" in netj: v_delay_max.set(float(netj["delay_max"]))
        if "loss_prob" in netj: v_loss_prob.set(float(netj["loss_prob"]))
        if "drop_arrivals_during_dos" in netj: v_drop_dos.set(bool(netj["drop_arrivals_during_dos"]))
        # dos_schedule
        ds = scn.get("dos_schedule", None)
        if isinstance(ds, list) and len(ds) >= 1:
            try:
                def _grp(i):
                    g = []
                    if i < len(ds) and isinstance(ds[i], list):
                        for pair in ds[i]:
                            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                                g.append((float(pair[0]), float(pair[1])))
                    return g
                v_dos_g1.set(_intervals_to_text(_grp(0)))
                v_dos_g2.set(_intervals_to_text(_grp(1)))
                v_dos_g3.set(_intervals_to_text(_grp(2)))
            except Exception:
                pass
        # fdi
        fdij = scn.get("fdi", {}) if isinstance(scn.get("fdi", {}), dict) else {}
        senders = fdij.get("senders", {}) if isinstance(fdij.get("senders", {}), dict) else {}
        sender_rows.clear()
        for k, sp in senders.items():
            if not isinstance(sp, dict):
                continue
            try:
                sid = int(k)
            except Exception:
                continue
            intervals_txt = _format_intervals(sp.get("intervals", [])) if isinstance(sp.get("intervals", []), list) else ""
            dtype = str(sp.get("delta_type", "const"))
            delta_txt = ""
            params_txt = ""
            if dtype == "const":
                d = sp.get("delta", [])
                if isinstance(d, list):
                    delta_txt = ",".join([str(x) for x in d])
            else:
                pj = sp.get("params", {}) if isinstance(sp.get("params", {}), dict) else {}
                params_txt = ",".join([f"{kk}={pj[kk]}" for kk in ["a","b","w1","w2","phi1","phi2"] if kk in pj])
            _add_sender_row(sid, intervals_txt, dtype, delta_txt, params_txt)
        _render_senders()

    def _load_json():
        p = filedialog.askopenfilename(title="Открыть JSON сценарий", filetypes=[("JSON", "*.json"), ("All", "*.*")])
        if not p:
            return
        try:
            scn = load_scenario_file(p)
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось прочитать JSON: {e}")
            return
        lbl_loaded.config(text=os.path.basename(p))
        _apply_loaded_to_ui(scn)

    def _save_json_from_ui():
        p = filedialog.asksaveasfilename(title="Сохранить сценарий JSON", defaultextension=".json", filetypes=[("JSON", "*.json")])
        if not p:
            return
        try:
            args, scn = _build_args_and_scenario()
            # экспортируем через общий экспортёр (единый формат)
            net = make_network_params(args) if not args.perfect_network else NetworkParams(
                base_period=args.dt, jitter=0.0, delay_min=0.0, delay_max=0.0, loss_prob=0.0,
                drop_arrivals_during_dos=False, seed=args.seed)
            # собираем dos_schedule как tuples
            M = 3
            ds = parse_dos_schedule_string(f"{v_dos_g1.get()};{v_dos_g2.get()};{v_dos_g3.get()}", M)
            # fdi_spec
            fdi_spec = scn.get("fdi", {}) if isinstance(scn.get("fdi", {}), dict) else {}
            export_scenario_file(p, args=args, profile=args.profile,
                                 features=scn.get("features", {}),
                                 dos_schedule=ds, fdi_spec=fdi_spec, net=net)
            messagebox.showinfo("Сохранено", f"Сценарий сохранён:\n{p}")
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось сохранить: {e}")

    ttk.Button(scen_box, text="Загрузить JSON…", command=_load_json).grid(row=0, column=1, padx=6)
    ttk.Button(scen_box, text="Сохранить JSON…", command=_save_json_from_ui).grid(row=0, column=2, padx=6)

    # ---------------- tab_att (attacks) ----------------
    frmA = ttk.Frame(tab_att, padding=10)
    frmA.pack(fill="both", expand=True)

    dos_box = ttk.LabelFrame(frmA, text="DoS-атака: интервалы блокировки связи (сек)", padding=8)
    dos_box.pack(fill="x", pady=(0, 10))
    ttk.Label(dos_box, text="Топология 1 (G1):").grid(row=0, column=0, sticky="w")
    ttk.Entry(dos_box, textvariable=v_dos_g1, width=70).grid(row=0, column=1, sticky="we")
    ttk.Label(dos_box, text="Топология 2 (G2):").grid(row=1, column=0, sticky="w")
    ttk.Entry(dos_box, textvariable=v_dos_g2, width=70).grid(row=1, column=1, sticky="we")
    ttk.Label(dos_box, text="Топология 3 (G3):").grid(row=2, column=0, sticky="w")
    ttk.Entry(dos_box, textvariable=v_dos_g3, width=70).grid(row=2, column=1, sticky="we")
    ttk.Label(dos_box, text="Формат: 1-1.7,4-4.6,7.5-8.2  (интервалы разделяй запятыми)").grid(row=3, column=1, sticky="w", pady=(4,0))

    fdi_box = ttk.LabelFrame(frmA, text="FDI: подмена данных отправителей (False Data Injection)", padding=8)
    fdi_box.pack(fill="both", expand=True)

    senders_frame = ttk.Frame(fdi_box)
    senders_frame.pack(fill="both", expand=True)

    def _render_senders():
        for w in senders_frame.winfo_children():
            w.destroy()
        headers = ["Отправитель", "Интервалы (сек)", "Тип", "Δ (для const)", "Параметры (для sin_cos)"]
        for c, h in enumerate(headers):
            ttk.Label(senders_frame, text=h).grid(row=0, column=c, sticky="w", padx=3)
        for r, row in enumerate(sender_rows, start=1):
            ttk.Entry(senders_frame, textvariable=row["sender"], width=6).grid(row=r, column=0, sticky="w")
            ttk.Entry(senders_frame, textvariable=row["intervals"], width=26).grid(row=r, column=1, sticky="we")
            ttk.Combobox(senders_frame, textvariable=row["delta_type"], values=[TYPE_LABELS["const"], TYPE_LABELS["sin_cos"]], state="readonly", width=8).grid(row=r, column=2, sticky="w")
            ttk.Entry(senders_frame, textvariable=row["delta"], width=16).grid(row=r, column=3, sticky="w")
            ttk.Entry(senders_frame, textvariable=row["params"], width=26).grid(row=r, column=4, sticky="we")

        for c in range(5):
            senders_frame.grid_columnconfigure(c, weight=1 if c in (1,4) else 0)

    btns = ttk.Frame(fdi_box)
    btns.pack(fill="x", pady=(6,0))
    def _on_add_sender():
        _add_sender_row(2, "", "const", "0,0")
    def _on_del_sender():
        if sender_rows:
            sender_rows.pop()
            _render_senders()
    ttk.Button(btns, text="Добавить отправителя", command=_on_add_sender).pack(side="left")
    ttk.Button(btns, text="Удалить последнего", command=_on_del_sender).pack(side="left", padx=6)

    _render_senders()

    # ---------------- tab_net (network) ----------------
    frmN = ttk.Frame(tab_net, padding=10)
    frmN.pack(fill="both", expand=True)
    ttk.Checkbutton(frmN, text="Идеальная сеть (без задержек, потерь и асинхронности)", variable=v_perfect_net).grid(row=0, column=0, columnspan=3, sticky="w")
    ttk.Label(frmN, text="Период отправки пакетов (base_period), сек:").grid(row=1, column=0, sticky="w")
    ttk.Entry(frmN, textvariable=v_base_period, width=12).grid(row=1, column=1, sticky="w")
    ttk.Label(frmN, text="Джиттер отправки (jitter), сек:").grid(row=2, column=0, sticky="w")
    ttk.Entry(frmN, textvariable=v_jitter, width=12).grid(row=2, column=1, sticky="w")
    ttk.Label(frmN, text="Задержка min (delay_min), сек:").grid(row=3, column=0, sticky="w")
    ttk.Entry(frmN, textvariable=v_delay_min, width=12).grid(row=3, column=1, sticky="w")
    ttk.Label(frmN, text="Задержка max (delay_max), сек:").grid(row=4, column=0, sticky="w")
    ttk.Entry(frmN, textvariable=v_delay_max, width=12).grid(row=4, column=1, sticky="w")
    ttk.Label(frmN, text="Вероятность потерь (loss_prob):").grid(row=5, column=0, sticky="w")
    ttk.Entry(frmN, textvariable=v_loss_prob, width=12).grid(row=5, column=1, sticky="w")
    ttk.Checkbutton(frmN, text="Выбрасывать пакеты, пришедшие во время DoS", variable=v_drop_dos).grid(row=6, column=0, columnspan=3, sticky="w")

    # Удобство: если выбрана «идеальная сеть» — блокируем параметры задержек/потерь
    net_widgets = []
    for child in frmN.winfo_children():
        # кроме самой галочки идеальной сети
        if isinstance(child, ttk.Checkbutton) and getattr(child, "cget", lambda *_: "")("text").startswith("Идеальная сеть"):
            continue
        net_widgets.append(child)

    def _sync_net_enable(*_):
        state = "disabled" if bool(v_perfect_net.get()) else "normal"
        for w in net_widgets:
            try:
                w.configure(state=state)
            except Exception:
                pass
    try:
        v_perfect_net.trace_add("write", _sync_net_enable)
    except Exception:
        pass
    _sync_net_enable()

    # ---------------- tab_io (plots/output) ----------------
    frmO = ttk.Frame(tab_io, padding=10)
    frmO.pack(fill="both", expand=True)
    ttk.Label(frmO, text="Набор графиков:").grid(row=0, column=0, sticky="w")
    ttk.Combobox(frmO, textvariable=v_plot_mode,
                 values=[PLOT_LABELS[k] for k in ["all","full","classic"]],
                 state="readonly", width=62).grid(row=0, column=1, columnspan=4, sticky="w")
    ttk.Label(frmO, text="Состояния на графике:").grid(row=1, column=0, sticky="w", pady=(8,0))
    ttk.Combobox(frmO, textvariable=v_states_mode,
                 values=[STATES_LABELS[k] for k in ["both","first","second"]],
                 state="readonly", width=62).grid(row=1, column=1, columnspan=4, sticky="w", pady=(8,0))
    ttk.Checkbutton(frmO, text="Монитор Ляпунова–Красовского (LKF)", variable=v_monitor_lkf).grid(row=2, column=0, sticky="w", pady=(10,0))
    ttk.Checkbutton(frmO, text="Печатать отчёт по joint-связности", variable=v_report_joint).grid(row=2, column=1, sticky="w", pady=(10,0))
    ttk.Checkbutton(frmO, text="Не показывать окно графиков (no_show)", variable=v_no_show).grid(row=2, column=2, sticky="w", pady=(10,0))
    ttk.Label(frmO, text="Сохранить графики в PNG (путь):").grid(row=3, column=0, sticky="w", pady=(10,0))
    ttk.Entry(frmO, textvariable=v_save_fig, width=60).grid(row=3, column=1, columnspan=3, sticky="we", pady=(10,0))
    def _browse_save_fig():
        p = filedialog.asksaveasfilename(title="Сохранить график", defaultextension=".png", filetypes=[("PNG", "*.png"), ("All", "*.*")])
        if p:
            v_save_fig.set(p)
    ttk.Button(frmO, text="Выбрать…", command=_browse_save_fig).grid(row=3, column=4, sticky="w", padx=4, pady=(10,0))

    # поле save_fig находится на строке 3 (рядом с кнопкой «Выбрать…»)

    # ---------------- build args/scenario ----------------
    def _build_args_and_scenario() -> Tuple[argparse.Namespace, Dict[str, object]]:
        args = make_default_args()
        args.profile = PROFILE_FROM_LABEL.get(str(v_profile.get()).strip(), "detect")
        args.plot_mode = PLOT_FROM_LABEL.get(str(v_plot_mode.get()).strip(), "all")
        args.states_mode = STATES_FROM_LABEL.get(str(v_states_mode.get()).strip(), "both")
        args.T = float(v_T.get())
        args.dt = float(v_dt.get())
        args.switch_period = float(v_switch.get())
        args.seed = int(v_seed.get())
        args.joint_window = float(v_joint.get())

        args.perfect_network = bool(v_perfect_net.get())
        args.base_period = float(v_base_period.get())
        args.jitter = float(v_jitter.get())
        args.delay_min = float(v_delay_min.get())
        args.delay_max = float(v_delay_max.get())
        args.loss_prob = float(v_loss_prob.get())
        args.drop_arrivals_during_dos = bool(v_drop_dos.get())

        args.monitor_lkf = bool(v_monitor_lkf.get())
        args.report_joint = bool(v_report_joint.get())
        args.no_show = bool(v_no_show.get())
        args.save_fig = str(v_save_fig.get()).strip()

        # scenario dict
        scenario: Dict[str, object] = {
            "meta": {"name": "gui_session", "generated_by": "GUI"},
            "sim": {
                "profile": args.profile,
                "T": args.T,
                "dt": args.dt,
                "switch_period": args.switch_period,
                "seed": args.seed,
                "joint_window": args.joint_window,
            },
            "plot": {"plot_mode": args.plot_mode, "states_mode": args.states_mode},
            "features": {
                "dos": bool(v_feat_dos.get()),
                "fdi": bool(v_feat_fdi.get()),
                "edge_attacks": bool(v_feat_edges.get()),
                "network": bool(v_feat_network.get()) and (not args.perfect_network),
                "detection": bool(v_feat_detect.get()),
                "observer": bool(v_feat_observer.get()),
                "windowed_graph": bool(v_feat_window.get()),
                "passive_dos_model": bool(v_feat_passive.get()),
            },
            "network": {
                "base_period": args.base_period,
                "jitter": args.jitter,
                "delay_min": args.delay_min,
                "delay_max": args.delay_max,
                "loss_prob": args.loss_prob,
                "drop_arrivals_during_dos": bool(args.drop_arrivals_during_dos),
                "seed": int(args.seed),
            },
        }

        # DoS schedule
        ds_txt = f"{v_dos_g1.get()};{v_dos_g2.get()};{v_dos_g3.get()}"
        ds = parse_dos_schedule_string(ds_txt, 3)
        scenario["dos_schedule"] = [[[float(a), float(b)] for (a, b) in grp] for grp in ds]

        # FDI spec
        senders: Dict[str, object] = {}
        for row in sender_rows:
            sid = int(row["sender"].get())
            intervals = _parse_intervals_csv(str(row["intervals"].get()))
            dtype_lbl = str(row["delta_type"].get()).strip() or TYPE_LABELS["const"]
            dtype = TYPE_FROM_LABEL.get(dtype_lbl, dtype_lbl) or "const"
            spec: Dict[str, object] = {"intervals": intervals, "delta_type": dtype}
            if dtype == "const":
                d = []
                raw = str(row["delta"].get()).strip()
                if raw:
                    try:
                        d = [float(x.strip()) for x in raw.split(",") if x.strip()]
                    except Exception:
                        d = []
                spec["delta"] = d if d else [0.0, 0.0]
            else:
                spec["params"] = _parse_kv_params(str(row["params"].get()))
            senders[str(sid)] = spec
        scenario["fdi"] = {"senders": senders}

        # синхронизируем args тем, что в scenario (на всякий)
        apply_scenario_overrides(args, scenario)
        return args, scenario

    # ---------------- run button ----------------
    btnbar = ttk.Frame(root, padding=10)
    btnbar.pack(fill="x")

    def _run():
        txt.delete("1.0", "end")
        # redirect stdout/stderr into log tab
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _TextWriter(), _TextWriter()
        try:
            args, scn = _build_args_and_scenario()
            fig = run_simulation_return_fig(args, scn)
            # save
            if getattr(args, "save_fig", ""):
                try:
                    fig.savefig(args.save_fig, dpi=180, bbox_inches="tight")
                    print(f"Рисунок сохранён: {args.save_fig}")
                except Exception as e:
                    print(f"Не удалось сохранить рисунок: {e}")
            # show
            if not bool(getattr(args, "no_show", False)):
                try:
                    plt.show(block=False)
                except Exception:
                    plt.show()
            nb.select(tab_log)
        except Exception as e:
            try:
                messagebox.showerror("Ошибка", str(e))
            except Exception:
                pass
            print(f"Ошибка: {e}")
            nb.select(tab_log)
        finally:
            sys.stdout, sys.stderr = old_out, old_err

    ttk.Button(btnbar, text="Запустить моделирование", command=_run).pack(side="left")
    ttk.Button(btnbar, text="Выход", command=root.destroy).pack(side="right")

    # старт
    nb.select(tab_main)
    root.mainloop()


def main() -> None:
    args = parse_args()

    # Если запущено без параметров (или явно --gui) — открываем единое окно настроек.
    # Это устраняет необходимость в .bat/.cmd и консольных меню.
    try:
        if bool(getattr(args, "gui", False)) or len(sys.argv) == 1:
            launch_gui()
            return
    except Exception:
        # Если GUI недоступен (редко) — просто продолжаем CLI-путём.
        pass

    # --- Scenario support (JSON / wizard) ---
    scenario: Dict[str, object] = {}

    if getattr(args, 'list_scenarios', False):
        files = discover_scenario_files()
        print('Встроенные профили: baseline, dos, dos_fdi, partial, net, detect, joint')
        if files:
            print('Найденные JSON-сценарии:')
            for name, pth in files.items():
                print(f'  - {name}: {pth}')
        else:
            print('JSON-сценарии не найдены (положи файлы рядом со скриптом или в ./scenarios).')
        return


    if getattr(args, 'menu', False):
        files = discover_scenario_files()
        options: List[Tuple[str, str]] = []
        # Профили
        for prof in ['baseline', 'dos', 'dos_fdi', 'partial', 'net', 'detect', 'joint']:
            options.append((f'Профиль: {prof}', prof))
        # JSON-сценарии
        for name, pth in files.items():
            options.append((f'JSON: {name}', pth))
        # Мастер
        options.append(('Мастер: создать новый сценарий (DoS/FDI)', '__WIZARD_NEW__'))
        options.append(('Мастер: редактировать существующий JSON (указать путь)', '__WIZARD_EDIT__'))

        print('\n=== Secure Consensus: единое меню запуска ===')
        print('Выбери базовый сценарий (профиль/JSON) или мастер:')
        for i, (label, _) in enumerate(options, start=1):
            print(f'{i:2d}) {label}')
        try:
            sel = int(input('Номер: ').strip())
        except Exception:
            sel = 0
        if 1 <= sel <= len(options):
            chosen = options[sel - 1][1]
            if chosen == '__WIZARD_NEW__':
                args.wizard = True
            elif chosen == '__WIZARD_EDIT__':
                pth = input('Путь к JSON: ').strip()
                if pth:
                    args.edit_scenario = pth
            elif str(chosen).endswith('.json'):
                args.scenario_file = str(chosen)
            else:
                args.profile = str(chosen)

        # --- Настройки графиков ---
        print('\n--- Графики ---')
        print('plot_mode:  all (все + таймлайн DoS) / full (все 6.1–6.5) / classic (3 панели)')
        args.plot_mode = _ask_str('plot_mode', str(getattr(args, 'plot_mode', 'all'))).strip() or 'all'
        if args.plot_mode not in ('all', 'full', 'classic'):
            args.plot_mode = 'all'
        args.states_mode = _ask_str('states_mode (both/first/second)', str(getattr(args, 'states_mode', 'both'))).strip() or 'both'
        if args.states_mode not in ('both', 'first', 'second'):
            args.states_mode = 'both'
        args.monitor_lkf = _ask_yesno('Включить LKF monitor?', bool(getattr(args, 'monitor_lkf', False)))

        # --- Параметры симуляции ---
        print('\n--- Симуляция ---')
        args.T = _ask_float('T (сек)', float(getattr(args, 'T', 30.0)))
        args.dt = _ask_float('dt (сек)', float(getattr(args, 'dt', 0.002)))
        args.switch_period = _ask_float('switch_period (сек)', float(getattr(args, 'switch_period', 10.0)))
        args.seed = _ask_int('seed', int(getattr(args, 'seed', 7)))
        args.joint_window = _ask_float('joint_window (сек)', float(getattr(args, 'joint_window', 20.0)))

        # --- Модули/фичи ---
        print('\n--- Модули (вкл/выкл) ---')
        dos_on = _ask_yesno('Включить DoS?', not bool(getattr(args, 'no_dos', False)))
        fdi_on = _ask_yesno('Включить FDI?', not bool(getattr(args, 'no_fdi', False)))
        edge_on = _ask_yesno('Включить выборочные атаки на рёбра/leader-links?', not bool(getattr(args, 'no_edge_attacks', False)))
        det_on = _ask_yesno('Включить обнаружение атак (6.4)?', not bool(getattr(args, 'no_detection', False)))
        obs_on = _ask_yesno('Включить наблюдатель подавления FDI (6.1)?', not bool(getattr(args, 'no_observer', False)))
        win_on = _ask_yesno('Включить оконный граф (6.5)?', not bool(getattr(args, 'no_windowed_graph', False)))

        args.no_dos = not dos_on
        args.no_fdi = not fdi_on
        args.no_edge_attacks = not edge_on
        args.no_detection = not det_on
        args.no_observer = not obs_on
        args.no_windowed_graph = not win_on

        # --- Сеть ---
        print('\n--- Сеть ---')
        args.perfect_network = _ask_yesno('Идеальная сеть (без задержек/потерь/асинхронности)?', bool(getattr(args, 'perfect_network', False)))
        if not args.perfect_network:
            args.base_period = _ask_float('base_period (сек)', float(getattr(args, 'base_period', 0.012)))
            args.jitter = _ask_float('jitter (сек)', float(getattr(args, 'jitter', 0.006)))
            args.delay_min = _ask_float('delay_min (сек)', float(getattr(args, 'delay_min', 0.0)))
            args.delay_max = _ask_float('delay_max (сек)', float(getattr(args, 'delay_max', 0.08)))
            args.loss_prob = _ask_float('loss_prob', float(getattr(args, 'loss_prob', 0.08)))
            args.drop_arrivals_during_dos = _ask_yesno('Выбрасывать пакеты, пришедшие во время DoS?', bool(getattr(args, 'drop_arrivals_during_dos', True)))

        # --- Диагностика/вывод ---
        print('\n--- Вывод ---')
        args.report_joint = _ask_yesno('Печатать отчёт joint-связности?', bool(getattr(args, 'report_joint', False)))
        args.no_show = _ask_yesno('Не показывать графики (no-show)?', bool(getattr(args, 'no_show', False)))
        args.save_fig = _ask_str('Сохранить рисунок в файл? (путь или пусто)', str(getattr(args, 'save_fig', ''))).strip()

        # --- Атаки (мастер) ---
        if _ask_yesno('Открыть мастер DoS/FDI перед запуском?', bool(getattr(args, 'wizard', False))):
            # если пользователь выбрал JSON и хочет отредактировать именно его — подскажем через edit_scenario
            if getattr(args, 'scenario_file', '') and str(args.scenario_file).endswith('.json'):
                if _ask_yesno('Редактировать выбранный JSON-сценарий в мастере?', True):
                    args.edit_scenario = str(args.scenario_file)
                else:
                    args.wizard = True
            else:
                args.wizard = True

        print('\n=== Запуск ===\n')
    # 1) интерактивное редактирование существующего JSON
    if getattr(args, "edit_scenario", ""):
        try:
            scenario = load_scenario_file(args.edit_scenario)
        except Exception as e:
            print(f"Не удалось загрузить сценарий '{args.edit_scenario}': {e}")
            return
        scenario = scenario_wizard(args, existing=scenario)
        apply_scenario_overrides(args, scenario)

    # 2) мастер создания сценария с нуля
    elif getattr(args, "wizard", False):
        scenario = scenario_wizard(args, existing=None)
        apply_scenario_overrides(args, scenario)

    # 3) загрузка JSON-сценария из файла
    if getattr(args, 'scenario_file', ''):
        try:
            scenario = load_scenario_file(args.scenario_file)
        except Exception as e:
            print(f"Не удалось загрузить сценарий '{args.scenario_file}': {e}")
            return
        apply_scenario_overrides(args, scenario)

# Example 1 system matrices
    A = np.array([[0.0, -1.0],
                  [2.0,  1.0]])
    B1 = np.array([[1.0, 0.0],
                   [0.0, 2.0]])
    B2 = np.array([[0.0],
                   [1.0]])

    Q = 5.0 * np.eye(2)
    R = 0.1 * np.eye(2)

    # -------------------- profile presets --------------------
    profile = args.profile

    # Defaults per profile
    enable_dos = profile in ("dos", "dos_fdi", "partial", "net", "detect")
    enable_fdi = profile in ("dos_fdi", "partial", "net", "detect")
    enable_edges = profile in ("partial", "net", "detect")
    enable_network = profile in ("net", "detect", "joint")
    enable_detection = profile in ("detect", "joint")
    enable_observer = profile in ("dos_fdi", "partial", "net", "detect", "joint")
    use_windowed_graph = profile == "joint"
    passive_dos_model = profile in ("dos", "dos_fdi", "partial")  # closer to the paper

    # Scenario feature overrides (JSON -> features)
    featj = scenario.get('features', {})
    if isinstance(featj, dict):
        if 'dos' in featj: enable_dos = bool(featj.get('dos'))
        if 'fdi' in featj: enable_fdi = bool(featj.get('fdi'))
        if 'edge_attacks' in featj: enable_edges = bool(featj.get('edge_attacks'))
        if 'network' in featj: enable_network = bool(featj.get('network'))
        if 'detection' in featj: enable_detection = bool(featj.get('detection'))
        if 'observer' in featj: enable_observer = bool(featj.get('observer'))
        if 'windowed_graph' in featj: use_windowed_graph = bool(featj.get('windowed_graph'))
        if 'passive_dos_model' in featj: passive_dos_model = bool(featj.get('passive_dos_model'))

    # Overrides
    if args.no_dos:
        enable_dos = False
    if args.no_fdi:
        enable_fdi = False
    if args.no_edge_attacks:
        enable_edges = False
    if args.no_detection:
        enable_detection = False
    if args.no_observer:
        enable_observer = False
    if args.no_windowed_graph:
        use_windowed_graph = False
    if args.perfect_network:
        enable_network = False

    # Topologies and epsilon selection
    if profile == "joint":
        topologies = build_topologies_joint_disconnected()
        epsilon, lam_inst, lam_joint = choose_epsilon_joint(topologies, span=2, eps_default=0.1)
        print(f"[joint] min λ_min(F_k) по снимкам = {lam_inst:.6g}  (may be 0 for disconnected graphs)")
        print(f"[joint] min λ_min(F_union) по объединениям двух топологий = {lam_joint:.6g}")
    else:
        topologies = build_topologies_connected()
        epsilon = choose_epsilon_instant(topologies, eps_default=0.1)

    P = solve_hinf_are(A, B1, B2, Q, R, epsilon)
    K = (1.0 / epsilon) * np.linalg.inv(R) @ B1.T @ P
    print(f"epsilon (эпсилон) = {epsilon:.6g}")
    print("K (матрица усиления) =\n", K)


    # Schedules / attacks
    M = len(topologies)

    dos_schedule = build_dos_schedule_default() if enable_dos else [[] for _ in range(M)]
    if len(dos_schedule) != M:
        if len(dos_schedule) < M:
            dos_schedule.extend([[] for _ in range(M - len(dos_schedule))])
        dos_schedule = dos_schedule[:M]

    # Scenario override (JSON) -> dos_schedule
    if isinstance(scenario.get("dos_schedule", None), list):
        try:
            ds: List[List[Tuple[float, float]]] = []
            for grp in scenario.get("dos_schedule", []):
                g: List[Tuple[float, float]] = []
                if isinstance(grp, list):
                    for pair in grp:
                        if isinstance(pair, (list, tuple)) and len(pair) == 2:
                            a, b = float(pair[0]), float(pair[1])
                            if b < a:
                                a, b = b, a
                            g.append((a, b))
                ds.append(g)
            if ds:
                if len(ds) < M:
                    ds.extend([[] for _ in range(M - len(ds))])
                dos_schedule = ds[:M]
        except Exception:
            pass

    # Quick override from CLI string
    if getattr(args, "dos_schedule", ""):
        dos_schedule = parse_dos_schedule_string(args.dos_schedule, M)

    edge_attack_schedule = build_edge_attack_demo() if enable_edges else [[] for _ in range(M)]
    if len(edge_attack_schedule) != M:
        if len(edge_attack_schedule) < M:
            edge_attack_schedule.extend([[] for _ in range(M - len(edge_attack_schedule))])
        edge_attack_schedule = edge_attack_schedule[:M]

    fdi_spec: Dict[str, object] = {}
    if enable_fdi:
        fdi_spec = scenario.get("fdi", {}) if isinstance(scenario.get("fdi", {}), dict) else {}
        if not (isinstance(fdi_spec.get("senders", {}), dict) and fdi_spec.get("senders", {})):
            fdi_spec = build_fdi_demo_spec()
        fdi_schedule, delta_func = build_fdi_from_spec(fdi_spec, state_dim=2)
    else:
        fdi_schedule, delta_func = {}, None
        fdi_spec = {}

    # Network (6.3)
    if enable_network:
        net = make_network_params(args)
    else:
        # perfect synchronous by construction
        net = NetworkParams(base_period=args.dt, jitter=0.0, delay_min=0.0, delay_max=0.0, loss_prob=0.0,
                            drop_arrivals_during_dos=False, seed=args.seed)


    # Сводка фич (для экспорта)
    features = {
        "dos": bool(enable_dos),
        "fdi": bool(enable_fdi),
        "edge_attacks": bool(enable_edges),
        "network": bool(enable_network),
        "detection": bool(enable_detection),
        "observer": bool(enable_observer),
        "windowed_graph": bool(use_windowed_graph),
        "passive_dos_model": bool(passive_dos_model)
    }

    if getattr(args, "export_scenario", ""):
        try:
            export_scenario_file(args.export_scenario, args=args, profile=profile,
                                 features=features, dos_schedule=dos_schedule,
                                 fdi_spec=fdi_spec, net=net)
            print(f"Сценарий экспортирован: {args.export_scenario}")
        except Exception as e:
            print(f"Не удалось экспортировать сценарий: {e}")
        if getattr(args, "export_only", False):
            return

    # Observer params (6.1) and detection params (6.4)
    obs = FDIObserverParams(
        L_gain=4.0,
        alpha=1.2,
        gamma=7.0,
        d_max=25.0,
    )

    detect = DetectionParams()  # tune inside the dataclass if needed

    # Optional joint connectivity report
    if args.report_joint:
        joint_connectivity_report(topologies, edge_attack_schedule, args.T, dt_check=args.joint_window, switch_period=args.switch_period)

    res = simulate(
        topologies=topologies,
        dos_schedule=dos_schedule,
        edge_attack_schedule=edge_attack_schedule,
        fdi_schedule=fdi_schedule,
        delta_func=delta_func,
        net=net,
        A=A, B1=B1, B2=B2, K=K,
        obs=obs,
        enable_observer=enable_observer,
        adaptive_reweight=True,
        monitor_lkf=args.monitor_lkf,
        detect=detect,
        enable_detection=enable_detection,
        mode_switching=True,
        K_self=None,
        passive_dos_model=passive_dos_model,
        joint_window=args.joint_window,
        use_windowed_graph=use_windowed_graph,
        T=args.T, dt=args.dt,
        switch_period=args.switch_period,
        seed=args.seed,
    )
    # Plot (все графики в одном окне)
    fig = plot_results(res, dos_schedule, edge_attack_schedule, fdi_schedule,
                      plot_mode=getattr(args, 'plot_mode', 'classic'),
                      topology_names=[t.name for t in topologies],
                      states_mode=getattr(args, 'states_mode', 'both'))

    if args.save_fig:
        try:
            fig.savefig(args.save_fig, dpi=180, bbox_inches="tight")
            print(f"Рисунок сохранён: {args.save_fig}")
        except Exception as e:
            print(f"Не удалось сохранить рисунок: {e}")

    if not args.no_show:
        plt.show()

if __name__ == "__main__":
    main()
