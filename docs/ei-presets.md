# E–I presets

Two-population (E–I) presets for the mean field (RDM) and the spin network, and how they were
chosen. Work of 2026-11-19, branch `ei-presets`; re-placed for the exponential synapses on
2026-12-02, branch `paper-notation-renames`.

**The presets are placed by attractor behaviour along a transition, not by fixed fractions of
the Hopf coupling.** They feed the phase maps, so each one has to show the regime its name
says. Placing them by linear stability alone failed (see "What did not work").

## Model and conventions

- **Neuron:** Schwalger, Deger & Gerstner 2017, Fig. 5. The same neuron for E and I.
  - LIF with exponential escape noise: β = 0.4 /mV (Δ_u = 2.5 mV), θ = 15 mV,
    ν₀ = 0.01 /ms, t_abs = 4 ms, τ_int = 20 ms.
  - Standard reset to rest, u_r = 0 (the reset relaxes at τ_int; there is no separate τ_ref).
  - Exponential synapses, τ_s = 3 ms (E) and 6 ms (I) (Table 1), no delay. Added on branch
    `gif-synapses` after the first presets were placed with delta synapses: fixed points are
    unchanged (z = r there), but the Hopf moved and the cycles changed. The presets and numbers
    below are for the synaptic model unless marked "delta synapses".
- **Weight naming:** `w_XY` means **X onto Y**. `RDMWilsonCowan` and `SpinWilsonCowan` store
  `[[w_EE, w_IE], [w_EI, w_II]]` with rows as targets. Every weight in the scripts carries its
  arrow, e.g. `w_IE=-1200.0,  # I→E`.
- **Units:** weights are in mV·ms and act on rates in 1/ms, so the stationary synaptic input
  is S = Σ w·r + E (z = r at a fixed point). Synapses of unit area on a leaky membrane give
  w = τ_m·C·J.
  - 960 = 20 ms × 160 inputs × 0.3 mV, and 1200 = 20 × 40 × 1.5 mV. These per-synapse values
    were recalled from the paper, not checked against its table.
  - At the presets, the inputs land at 12–18 mV against θ = 15 mV.
- **Runs:**
  - Numerics: `poisson_cloglog`, dt = 0.1 ms, silent start.
  - Times: T_equi = 1000 ms, T_meas = 2000 ms.
  - Spins: N = 20000, E_ratio = 0.8. In the mean field, E_ratio only weights the aggregate.

## The presets

All of them are **Fig. 5 as published** (w(E→E) = w(E→I) = 960, w(I→E) = w(I→I) = −1200
mV·ms, E_exc = E_inh = 24 mV), with only w(E→I) moved.

Along this cut the mean field has two Hopfs, and the fixed point is unique everywhere
(w(E→I) from 0 to 3840):
- **J_H = 913.69 mV·ms**: 19.25 Hz, with r_E = 19.78 Hz and r_I = 18.00 Hz at the crossing.
  The fixed point is unstable **below** J_H. 913.72 / 913.69 / 913.67 at dt = 0.2 / 0.1 /
  0.05: converged. (Delta synapses: 885.98, 19.91 Hz.)
- A second Hopf near **291** (57.9 Hz, r_E = 85.5 Hz), unstable **above**: the fixed point is
  stable again at small w(E→I), which with delta synapses was an unstable focus. Not converged
  in dt: 303.0 / 291.1 / 283.9.

From J_H downwards:
- **Supercritical.** The cycle grows continuously from J_H, its swing as √(J_H − w). The silent
  start and a start 1 % off the fixed point agree from 910 down to 700; above J_H both reach
  the fixed point, so no cycle coexists with it.
- **Wide.** r_E max reaches the 1/t_abs = 250 Hz ceiling only near 705 (dt = 0.1) to 716
  (dt = 0.05), about 0.77·J_H (delta synapses: 0.94·J_H). Every point from 912 down to 700
  passes the resolution rule below, with σ first order in dt and within 0.2–2 % of its dt → 0
  limit at dt = 0.05.
- **No burst preset.** The synaptic filter leaves no unresolved bursts on this range: past the
  ceiling it is the same cycle, still resolved. Nothing between 291 and 700 has been run.

| preset | w(E→I) | /J_H | mean-field state (dt = 0.1) |
|---|---|---|---|
| `fig5.w_EI.async` (= `fig5`) | 960 | 1.051 | stable fixed point, μ = −0.021 /ms, 16.913 Hz both |
| `fig5.w_EI.onset` | 900 | 0.985 | small cycle, r_E 3.4–56 Hz, period 51.6 ms |
| `fig5.w_EI.cycle` | 850 | 0.930 | cycle, r_E 0.5–123 Hz, period 50.6 ms |

The presets are defined in `src/rdme/setups.py` (`EI`), which every script reads them from.

### Mean field against spins

**Delta synapses, with the old presets (onset 875, cycle 865, burst 800); to be rerun.**
Per-population rate r̄ (Hz) and entropy production σ (nats/neuron/s). Mean-field averages run
over whole cycles of r_E; spin averages over the whole 2000 ms.

| preset | MF r̄_E / r̄_I | spin r̄_E / r̄_I | MF σ_E / σ_I | spin σ_E / σ_I | period MF / spins (ms) |
|---|---|---|---|---|---|
| fig5.w_EI.async | 16.913 / 16.913 | 16.959 / 16.941 | −4e−13 (round-off) | 0.191 / 0.150 | n/a |
| fig5.w_EI.onset | 21.855 / 18.722 | 21.859 / 18.727 | 4.77 / 4.38 | 5.11 / 4.62 | 50.0 / 50.0 |
| fig5.w_EI.cycle | 21.957 / 18.737 | 21.933 / 18.712 | 10.24 / 8.58 | 9.60 / 8.08 | 49.8 / 50.0 |
| EI-burst | 23.308 / 18.977 | 23.425 / 18.985 | 52.4 / 34.0 | 53.0 / 34.2 | 47.0 / 23.5* |

\*The Fourier peak of the spin trace is the first harmonic (23.5 ≈ 47.0 / 2). The mean ISI
(1/r̄) is 45.8 ms for E and 53.4 ms for I at onset, against a 50 ms period.

### dt-convergence (`sigma_order.py`, `SYSTEM = "EI"`, mean field, dt = 0.2 / 0.1 / 0.05)

| preset | period order | σ_E order | r_max,E (Hz) | H_rev remainder E / I (finer halving) | verdict |
|---|---|---|---|---|---|
| fig5.w_EI.onset | 0.92 | 0.87 | 55.3 / 56.1 / 56.5 | −0.025 / +0.007 | resolved |
| fig5.w_EI.cycle | 1.03 | 1.01 | 119.6 / 123.3 / 125.3 | −0.025 / +0.059 | resolved |

σ_E at dt = 0.2 / 0.1 / 0.05: 1.609 / 1.652 / 1.675 (onset) and 13.82 / 13.94 / 14.00
(cycle) nats/neuron/s; σ_I 1.400 / 1.437 / 1.457 and 13.61 / 13.76 / 13.83.

With delta synapses (old presets): onset 875 and cycle 865 were resolved with σ_E orders
0.86 and 0.77; burst 800 was unresolved (σ_E order 0.34, r_max,E 428 / 678 / 1021 Hz,
remainders +1.06 / +1.90).

**The resolution rule.** A preset is unresolved if any of these holds:
- the period's observed order is outside [0.5, 3] or its differences change sign;
- for any population, the H_rev remainder at the finer halving, dH_rev − r̄·ln 2, exceeds
  **5 % of r̄·ln 2** (`REM_TOL`).

The 5 % threshold is for the presets. **It will probably be lowered for the paper.**

For calibration, from the E1 reference (delta synapses):
- The resolved E1 points have small negative remainders.
- E1-30-strong has +10.2 against r̄·ln 2 ≈ 33 (about 30 %), and E1-15-strong has +427.
- fig5.w_EI.onset and fig5.w_EI.cycle carry a small positive remainder in I: 0.06 % and 0.45 % of r̄·ln 2
  now (0.4 % and 1.2 % with delta synapses, halving with each halving of dt). A strict sign
  rule would flag them.

## Collapse check (Fig. 5 as published)

With identical neurons and equal weight rows, both populations receive the same input, so the
mean field must collapse onto one population with J = 960 − 1200 = −240 mV·ms (anchor
`fig5_collapsed` of `E1` in `rdme.setups`).
- **Mean field:** r_E = r_I = 16.913 Hz = the single population. σ is round-off (about
  1e−13), 0 cycles, ISI CV 0.3548.
- **Spins (delta synapses; to be rerun):** the single population gives 16.913 Hz with
  σ = 0.0018 nats/s. The E–I network
  gives 16.96 / 16.94 Hz with σ = 0.19 / 0.15 nats/s, about 100× larger. **Not yet
  explained.** A first check would be how it scales with N.

## What did not work

All with delta synapses.

1. **The originally specified family:** w(I→I) = 0, E_exc = E_inh = 24, w(E→I) from 0 to 3840.
   - There is no crossing. I, driven by E_inh alone (≈ 24.5 Hz), silences E (r_E ≈ 0.003 Hz),
     and that state is stable throughout.
   - A saddle and an unstable focus exist only for w(E→I) < 10.1 and vanish in a saddle-node.
   - Same at E_inh = 22, 20 and 18.
2. **E_inh lowered to 15** (w(I→I) = 0): one Hopf at J_H = 448.52 (20.01 Hz), unstable below.
   - Presets at 2·J_H, 0.9·J_H and 0.75·J_H all reached the **same large burst cycle**:
     period ≈ 27 ms, peaks of 1000–6600 Hz.
   - 2·J_H is bistable: the fixed point is stable and holds when started there.
   - No small cycle exists even at 0.99·J_H, which jumps to the burst within about 4 s. This
     looks subcritical; no continuation of the cycle branch has been done.
   - Both oscillating presets were unresolved in dt.
3. **Linear stability as the placement rule.** Fractions of J_H say nothing about which
   attractor a run reaches or how wide the onset regime is. On the Fig. 5 cut, 0.9·J_H and
   0.75·J_H already lie in the unresolved bursts.

## How they were found

Steps 1–4 placed the cut and the first presets with delta synapses (2026-11-19); step 5
re-placed them for the exponential synapses (2026-12-02).

1. **Coarse attractor map** (mean field, GPU batch via `RDMWilsonCowanBatch`; about 10 s per
   126 cells).
   - Grid: E_inh ∈ {0, 4, …, 24} × w(E→I) ∈ {0, 240, …, 1920} × w(I→I) ∈ {0, −1200}.
   - Two starts per cell: silent, and 1 % off the lowest-r_E fixed point.
   - Result: no small cycle anywhere with w(I→I) = 0, and bistable edges along the boundary.
     With w(I→I) = −1200 the transition is single-valued.
2. **Fine cuts along w(E→I)** through the softest spots:
   - w(I→I) = 0, E_inh = 8: bistable over two windows, rejected.
   - w(I→I) = −1200, E_inh = 20: gradual, onset near 990.
   - **w(I→I) = −1200, E_inh = 24 (Fig. 5): gradual, onset near 886, no bistability.**
     Chosen, because it runs through the published point.
3. **J_H by bisection on the leading growth rate**, then r_max, r̄ and the period at dt = 0.2 /
   0.1 / 0.05 for w(E→I) from 884 down to 770. The presets were picked from those.
4. **Bifurcation scan** over the whole cut (`EI_bifurcations.py`, w(E→I) from 0 to 3840, 81 points):
   - One fixed point everywhere.
   - One crossing: a Hopf at 885.970 (19.907 Hz), unstable below.
   - At w(E→I) = 0 the fixed point is an unstable focus (r_E = 112.0 Hz, μ = +0.271 /ms).
     Above J_H it is stable up to 3840 (μ between −0.052 and −0.056 /ms), and the
     r·t_abs = 0.5 cap is never reached.
5. **Re-placement with τ_s = 3 / 6 ms** (mean field, dt = 0.1 unless stated):
   - z is in the linearization: for a tangent in z alone the JVP of `state_map` matches a
     central finite difference to 1e−11, and τ_s → 0 recovers the delta-synapse spectrum.
   - `EI_bifurcations.py`: one fixed point over 0–3840 (μ between −0.011 and −0.034 /ms on
     the stable sides); Hopfs at 291.06 (unstable above) and 913.69 (unstable below). Both
     bisected again at dt = 0.2 and 0.05 (see "The presets").
   - Silent start against 1 % off the fixed point (5 s + 2 s) from 1000 down to 700: the
     same attractor everywhere but within 0.3 % of J_H, where both are still in transient.
   - r_E max, r̄_E, r̄_I, period, σ and H_rev at dt = 0.2 / 0.1 / 0.05 (5 s + 2 s) for 21
     values from 912 down to 700: all pass the resolution rule. Onset and cycle picked from
     those, then confirmed by `sigma_order.py` (1 s + 2 s).
   - The old presets now reach: onset 875 (0.958·J_H) a cycle to 92 Hz, cycle 865 (0.947·J_H)
     to 105 Hz, burst 800 (0.876·J_H) a resolved cycle to 175 Hz, Fig. 5 the fixed point.

## Tooling: `rdme.stability`

Everything about fixed points and their stability lives in `src/rdme/stability.py`, one section
per question. The stationary closed forms and the overlap map F are in `rdme.equations`.

| question | tool | device |
|---|---|---|
| fixed points of one system | `RDMNetwork.fixed_points()`: Newton from a lattice over the physical box [0, dt/t_abs]^M, plus the exact 1-D starts (`reduced_guesses`) for M = 2 with w(I→I) = 0; bracketing over [0, dt/t_abs] for M = 1 (201 points: 1.25 Hz apart at t_abs = 4 ms) | CPU |
| fixed points of a batch | `RDMNetwork.fp_sweep(chunk=...)`: Newton in chunks of 256 rows (`NEWTON_CHUNK`; one chunk of all rows is ~7× slower, since every row waits for the slowest), halved on out-of-memory (`run_chunked`) | GPU |
| leading modes: μ, frequency | `RDMNetwork.leading_modes(m)` / `stability.leading_modes`, ARPACK | CPU |
| growth rate where ARPACK fails | `RDMNetwork.leading_growth(m)` / `stability.leading_growth`, power iteration, one system or a batch | GPU for batches |
| bifurcations along a cut | `scan_cut` (batched fixed points + growth rates) and `find_bifurcations` (Hopf, period-doubling and branch points bisected with ARPACK; saddle-nodes on the count) | GPU, then CPU |
| branch diagram, M = 1 | `branch_scan` | CPU |
| which attractor a run reaches | `classify_attractor` on batched runs | GPU (the runs) |
| full spectrum | `jacobian_eigvals`: the dense oracle, for tests only | CPU |

**Devices** (measured on an RTX 4070 SUPER, E–I state D ≈ 8900):

| operation | CPU | GPU |
|---|---|---|
| single-system JVP (ARPACK steps) | 0.22 ms | 0.44 ms |
| batched JVP, 81 systems | 2.2 ms | 0.43 ms |
| batched Newton, 81 × 36 starts | 78 s | ~1 s (27 × 36: 0.4 s, 0.66 GiB) |

**Timings.** The whole bifurcation scan of the Fig. 5 cut (81 values, the bisection to 0.01) now
takes 49 s, against about 2 h with dense spectra.

- **`leading_modes`** gives the leading eigenvalues of the linearized one-step map,
  matrix-free.
  - Returns μ = ln|λ|/dt (1/ms), ω = arg λ/dt, and a warm start `v`.
  - Checked against the dense spectrum (`tests/test_stability.py`).
  - **k stays small:** below the few isolated leading modes sits a band of about Q
    near-degenerate eigenvalues, and k = 6 already reaches into it.
  - **tol is explicit:** ARPACK's default tolerance (machine precision) caused the stalls.
- **Where ARPACK fails.** Deep on the stable side the leading modes are nearly degenerate in
  modulus (two pairs within about 1e−4 /ms, more just below). ARPACK fails there at any k, ncv
  or tol, and `ArpackNoConvergence` means *unresolved*, not *stable*.
- **`leading_growth`** takes over there.
  - Power iteration; μ is the least-squares slope of the cumulative log norm. The rate
    converges where no eigenvector does. No frequency.
  - Within 2e−5 /ms of ARPACK where ARPACK converges, and within 5e−4 of the dense spectrum at
    a degenerate point.
- **Tried and dropped:**
  - ARPACK on the propagator Jᵖ: slower at every p.
  - Dense fallbacks: replaced by `leading_growth`.
- **The real fix for degenerate spectra** is root-finding on the characteristic equation
  det(I − W·Ĝ(z)) = 0, mode by mode. Not done.

## Scripts

| script | what it does |
|---|---|
| `scripts/standalone.py` | one system (`SYSTEM = "E1"` or `"EI"`) and one preset, mean field against spins: conventions table per population, rate and σ against time, the attractor in (r_E, r_I) with the fixed points, age distributions |
| `scripts/EI_bifurcations.py` | the bifurcations along w(E→I), via `stability.scan_cut` and `find_bifurcations` |
| `scripts/sigma_order.py`, `SYSTEM = "EI"` | dt-order of the oscillating presets; tables and phase profiles in `scripts/figures/sigma_order/EI/` |
| `src/rdme/setups.py`, `E1` | holds `fig5_collapsed` for the collapse check (run it with `scripts/standalone.py`, `SYSTEM = "E1"`) |

## Open

- The spin runs for the synaptic model: the mean field against spins table and the collapse
  check are still the delta-synapse ones.
- Why (delta synapses) the spin σ at Fig. 5 (`fig5`) is about 100× that of the collapsed single population.
- Whether the E_inh = 15 Hopf is subcritical (needs a continuation of the cycle branch).
- The H_rev threshold for the paper (5 % here).
- The characteristic equation, for spectra where the leading modes are degenerate.
- The cut between the second Hopf (~291) and 700: not run.
- `find_bifurcations` bisects on single ARPACK solves, which twice latched onto a wrong
  mode on E1 (2026-12-02); `leading_growth` would be the safer sign test.
