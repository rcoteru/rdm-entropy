# The characteristic equation of the discrete mean-field map

The eigenvalues of the one-step map `RDMNetwork.state_map` at a fixed point, as the roots of an
M × M determinant: the linearization of `RDMNetwork.state_map` whose dense spectrum
`stability.jacobian_eigvals` computes (and that ARPACK and power iteration worked on until they
were removed, 2026-12-11). It is written for the **discrete** update in
`equations.advance` exactly as implemented, so its roots are those eigenvalues, not a continuum
approximation of them. The paper uses it as a solver only (decided 2026-12-11, see
`app_numerics`); it makes no analytic claim.

## 1. The update, as implemented

State at step t, per population a (the index a is dropped where it is not needed): the age
distribution p_t(n), the synaptic term S_t(n), n = 0 … Q−1, and the synaptic current z_t^a.
Constants: the reset term R(n), the threshold θ, the window `blocked(n)` = (n < n_abs), the
membrane coefficient α = α_m = 1 − e^{−dt/τ_m} and the synaptic one α_s = 1 − e^{−dt/τ_s}.
`RDMNetwork.state_map` does, in this order:

    I_t^a     = Σ_b W_ab z_t^b + E^a                                 compute_total_input (OLD z)
    h_t(n)    = S_t(n) + R(n) − θ                                    field (OLD S)
    Φ_t(n)    = φ(h_t(n)), and exactly 0 where blocked(n)            _per_age (mask)
    m_t       = Σ_{n=0}^{Q−1} p_t(n) Φ_t(n)                          compute_firing_rate
    p_{t+1}(0)   = m_t
    p_{t+1}(n)   = p_t(n−1) (1 − Φ_t(n−1)),       1 ≤ n ≤ Q−2        update_age_distribution
    p_{t+1}(Q−1) = 1 − Σ_{n≤Q−2} p_{t+1}(n)                          (absorbing bin, by normalization)
    S_{t+1}(0)   = 0
    S_{t+1}(n)   = 0                       if blocked(n−1), i.e. n ≤ n_abs      update_synaptic_term
                 = α I_t + (1−α) S_t(n−1)  otherwise                            (the clamp)
    z_{t+1}   = (1 − α_s) z_t + α_s m_t / dt                         update_synaptic_current

Timing, which fixes every power of z below:
- the hazard of step t reads S_t, which was built from I_{t−1}. The input I_t first enters
  the field at t+1;
- I_t reads z_t, which took in m_{t−1}. The new rate m_t enters z only at t+1;
- so a spike reaches the hazard after two steps at least: m_t → z_{t+1} → I_{t+1} → S_{t+2}.

## 2. Linearization

At a fixed point (p*, S*, z* = m*/dt; Φ*, I*), write Φ'(n) = dφ/dh at h*(n) on the bins that
are not blocked, and Φ'(n) = 0 on the blocked ones (the mask is constant, so its derivative is 0).
The perturbations obey

    δI_t      = W δz_t
    δΦ_t(n)   = Φ'(n) δS_t(n)
    δm_t      = Σ_n [ Φ*(n) δp_t(n) + p*(n) δΦ_t(n) ]
    δp_{t+1}(0)   = δm_t
    δp_{t+1}(n)   = (1 − Φ*(n−1)) δp_t(n−1) − p*(n−1) δΦ_t(n−1),   1 ≤ n ≤ Q−2
    δp_{t+1}(Q−1) = − Σ_{n≤Q−2} δp_{t+1}(n)
    δS_{t+1}(n)   = 0 for n ≤ n_abs,   α δI_t + (1−α) δS_t(n−1) for n > n_abs
    δz_{t+1}  = (1 − α_s) δz_t + α_s δm_t / dt

## 3. Eigenmodes

Take a mode δx_t = z^t δx with z ≠ 0, and write w = 1/z. Every component of δx is fixed by
the two population-level amplitudes δm^a and δI^a.

**Synaptic term (membrane kernel).** δS is a shift register that starts from 0 at n_abs, so

    δS(n) = σ_n(w) δI,    σ_n = 0 (n ≤ n_abs),    σ_n = w [α + (1−α) σ_{n−1}] (n > n_abs),

i.e. σ_n = α w (1 − ((1−α)w)^{n−n_abs}) / (1 − (1−α)w): the response of S at age n to a unit
input mode, with one step of delay per tap.

**Age distribution.** From the p-recursion, with δp(0) = w δm,

    δp(n) = w [ (1 − Φ*(n−1)) δp(n−1) − p*(n−1) Φ'(n−1) σ_{n−1} δI ],   1 ≤ n ≤ Q−2,
    δp(Q−1) = − Σ_{n≤Q−2} δp(n),

which is linear: δp(n) = A_n(w) δm + B_n(w) δI, with A_0 = w and B_0 = 0. (A_n = w^{n+1} S₀(n), S₀ the
stationary survival, is the free renewal part.)

**Rate.** Putting these into δm gives (1 − a(w)) δm = b(w) δI, with

    a(w) = Σ_{n≤Q−2} (Φ*(n) − Φ*(Q−1)) A_n(w),
    b(w) = Σ_{n≤Q−2} (Φ*(n) − Φ*(Q−1)) B_n(w) + Σ_{n≤Q−1} p*(n) Φ'(n) σ_n(w).

The Φ*(Q−1) terms are the absorbing bin, whose δp is minus the sum of the others.

**Synaptic current.** (1 − (1−α_s) w) δz = α_s w δm / dt, so δz = g_s(w) δm with

    g_s(w) = α_s w / (dt (1 − (1−α_s) w)).

## 4. The determinant

With δI^a = Σ_b W_ab g_s^b δm^b, a mode exists iff D(w) δm = 0 has a non-zero solution, where

    D_ab(w) = (1 − a^a(w)) δ_ab − b^a(w) W_ab g_s^b(w).

This is the form the code evaluates. It is the I − W·Ĝ form up to the factor Π_a (1 − a^a):

    det D = Π_a (1 − a^a) · det(I − W Ĝ),    Ĝ = diag( g_s^b b^b / (1 − a^b) ),

where Ĝ^b(w) is the population's transfer function from input to filtered rate. det(I − W Ĝ)
has poles at the free renewal roots 1 − a^b = 0. If population b receives no input (row b of W
is 0), those roots are true eigenvalues, but in I − W Ĝ they cancel against the poles. D has
no poles inside |w| < 1/|1−α_s| ⊃ the closed unit disk, and it keeps those roots. So the code
uses D.

**Which eigenvalues.** Every non-zero eigenvalue z of the Jacobian of `state_map` is a root of
det D(1/z), and every root is an eigenvalue: the mode is rebuilt from δm by §3. The Jacobian
eigenvalues that are not roots are all 0. They come from the direction that leaves the
normalization plane (the absorbing bin removes it in one step) and from the nilpotent parts of
the shift registers. The edge case z = 1 − α_s (where g_s has its pole) is a root only if
δm = 0 there, which does not happen generically.

**Stability count.** D(0) = I, and det D is analytic on |w| ≤ 1. By the argument principle, the
winding number of det D(e^{iθ}) around 0, for θ from 0 to 2π, is the number of eigenvalues with
|z| > 1. It does not depend on how degenerate the leading modes are. det D is a polynomial-like
function of degree about M·Q in w, so the circle needs several times M·Q points.

## 5. Numerics

- One evaluation is one pass of the σ and δp recursions over n, so O(Q·M) per (system, w).
  The code batches over systems and over w, as a loop over n on (batch, w, M) tensors.
- Φ' comes from forward-mode differentiation of the hazard at h*, the same function
  `jacobian_eigvals` differentiates through `state_map`, so the two linearizations agree to
  round-off.
- Root-finding works in s = ln z = (μ + iω) dt, so w = e^{−s}: the Newton step is
  Δs = −det D / (d det D/ds), and d/ds = −w d/dw. The derivative is forward-mode on the same
  recursion; for M > 1, d det D = det D · tr(D⁻¹ dD).
- The recursions multiply by w(1 − Φ*) per bin, and |w(1 − Φ*)| ≤ 1 on and outside the unit
  circle in z. Deep inside it (|z| ≪ 1) they grow like |z|^{−Q}, so this solver is for the
  modes near the unit circle, which are the only ones the bifurcations need.

## 6. Bifurcations

A crossing at parameter v is a root on |z| = 1:

- Hopf: F(v, ω) = det D(e^{−iω dt}; v) = 0 is two real equations in the two real unknowns
  (v, ω). Newton: ∂F/∂ω analytically (§5); ∂F/∂v by a central difference, re-solving the
  fixed point by Newton from its neighbour at each v ± h.
- branch point (z = +1) or period doubling (z = −1): det D is real there. Newton on v alone.
- saddle-node: the fixed-point count changes; still bisected on the count.

Along a cut the fixed point is tracked by Newton from the previous one (`crossing`).

On a 2-D map (x, y) the bifurcations are curves, traced by pseudo-arclength continuation
(`stability.trace_curve`, `bifurcation_curves`). The fixed point m is an unknown alongside the
parameters, with G(m; x, y) = m − F(m) = 0 among the equations, so a curve passes through a
fold of the fixed points onto the other branch instead of losing it:

- Hopf: G = 0 and det D(e^{−iω dt}) = 0. That is M + 2 equations in (x, y, m, ω).
- fold: G = 0 and det D(1) = 0, which is real. That is M + 1 equations in (x, y, m).

Unknowns are scaled to (x/L_x, y/L_y, m/m_max, ω dt). The x, y and m derivatives are central
differences from one batch of 1 + 2(2 + M) systems, and the ω one is exact. Seeds come from the
grid edges where the cells change (stability for Hopf, fixed-point count for fold), each solved
on its edge with the other coordinate held. A Hopf curve ends at a Bogdanov–Takens point,
where ω → 0 on a fold. Past that point the same equations continue onto the mirror (conjugate)
copy of the curve, so a change of sign of ω also ends it.
