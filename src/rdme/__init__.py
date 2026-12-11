""" Refractory density method for SRM_0 populations, with the hazard as a parameter.

THE MODEL (route B, decided 2026-11-07). A population of SRM_0 neurons whose firing is a
maximum-caliber tilt of a Poisson reference process of rate nu0. Writing x = beta*h with
h(u, t) = S(u, t) + R(u) - theta, c = nu0*dt and ell = logit(c):

    poisson_logit    Phi = sigma(x + ell)            -> rate nu0 e^x      (MaxCal at every dt)
    poisson_cloglog  Phi = 1 - exp(-nu0 e^x dt)      -> rate nu0 e^x      (exact survival)
    bernoulli        Phi = nu0*dt * sigma(x)         -> rate nu0 sigma(x) (route A, legacy)

One model, two kernels for it. `poisson_logit` and `poisson_cloglog` share a rate function
exactly and so are the same continuous-time model under two discretization maps; `bernoulli` is route A,
kept for comparison and for equivalence claims about the time-discrete construction this
project started from, and is not the hazard of a measurement.

Which to use. `poisson_logit` is the model of BINNED DATA: maximum caliber against the reference, at
every bin width, so refining dt refines one variational problem instead of walking across a
family of them. `poisson_cloglog` is the SOLVER for the same continuum: its per-bin error is
single-signed, so it approaches the limit monotonically and can be Richardson-extrapolated,
while `poisson_logit`'s error changes sign at threshold and the extrapolation fails on an attractor
that crosses it. Measurements are quoted as a dt -> 0 limit, by default Richardson from a
coarse pair (dt, dt/2) with `poisson_cloglog`.

Parameters, and what is NOT one. nu0 is a rate UNIT, 1 ms^-1: the reference's rate, against
which the tilt is measured. It is not identifiable on its own -- (nu0, theta) -> (nu0
e^{beta delta}, theta + delta) leaves Phi unchanged for poisson_cloglog exactly -- which is why
it is fixed rather than fitted. t_abs is the absolute refractory period in ms, a PHYSICAL dead
time and an independent parameter: the route-B rate is unbounded and exponential, so t_abs is
the only thing that caps the realised firing rate, at 1/t_abs. dt is the solver step and
nothing else; there is no time quantum, no dt0, and no model parameter that moves when the
step does.

The continuum equations are the transport pair

    d_t q^a + d_u q^a = -lambda(h^a(u,t)) q^a(u,t),      q^a(0,t) = r^a(t),
    d_t S^a + d_u S^a = (I^a(t) - S^a(u,t)) / tau_m^a, S^a(u,t) = 0 for u <= t_abs^a,

the synaptic term reset to 0 at the spike and CLAMPED there through the dead time, integrating
the input only once it ends -- the GIF model's voltage clamp at u_r for t_ref (Schwalger,
Deger & Gerstner 2017, PLoS Comput Biol 13(4): e1005507, Methods: "After each spike the
voltage is reset to the potential u_r, where it is clamped for an absolute refractory period
t_ref"), so S and R both run on the time since the window ended. The rest is the standard
GIF reset, R^a(u) = u_r^a exp(-(u - t_abs^a)/tau_m^a) after the dead time and -infinity during
it (the reset potential relaxing at the membrane rate from the end of the window; the -infinity
is applied as an exact mask, lambda = 0 on u < t_abs^a, not as a field value), the input
I^a(t) = sum_b w^{ab} z^b(t) + E^a with the synaptic current tau_s^b dz^b/dt = -z^b + r^b (an
exponential synapse per source population; no adaptation, no delay), and the closure
r^a(t) = int lambda(h^a(u,t)) q^a(u,t) du. On the reversed path the synaptic current is
recomputed from the reversed spikes, so the reverse field reads its own input I~, built from
the future rates (equations, "The synaptic current").

Scheme. Age and time are advanced together on a single grid, du = dt, so cohorts move along
the characteristics u - t = const exactly and no interpolation or numerical diffusion enters.
Over one bin a cohort's mass is multiplied by 1 - Phi, and the synaptic recursion with
alpha_m = 1 - exp(-dt/tau_m) is the exact solution of the second equation for an input frozen
across the bin; it is skipped on the window's bins, so S = 0 up to and including the first
eligible one (equations.update_synaptic_term). The only errors are the variation of rate and
input within a bin, O(dt) over a fixed physical time -- bounded locally by lambda*dt/2 for
`poisson_cloglog` (hazards.step_error).

Call-site conventions:

  Weights are NOT pre-divided by dt. The input is built from the rate r = m/dt directly, so w
  is passed in physical units. Passing w/dt, out of habit, silently rescales the whole network.

  The natural observable is the rate r (per unit time), not the per-bin overlap m. Both are
  exposed, since m is what the discrete implementation reports and the comparison needs it,
  but only r is meaningful across different dt.

  t_abs must be an integer number of bins: equations.n_abs_bins refuses a dt that does not
  divide it, because a window that rounds moves with the step.

Entropy production is a functional of Phi alone, so it is computed once for every hazard:
epr.epr_from_parts writes the plain Bernoulli entropy rather than the softplus/logit form, which
is an identity of the logistic kernel only, with ln Phi and ln(1 - Phi) taken from each kernel's
exact branches rather than from Phi, which rounds to one at strong drive. sigma is the reported quantity; the forward and
reverse terms H and H_rev each diverge as rate*ln(1/dt) against a counting measure, and are
reported RELATIVE TO THE POISSON REFERENCE, which is finite as dt -> 0 and is the model's own
reference measure under route B. The raw values are kept as a control (increment per halving
-> r ln 2). """

import warnings

# torch internals, not ours (same filters as pytest in pyproject.toml): functorch's jvp
# decompositions use torch.jit.script (deprecated on Python 3.14), and torch.func.linearize's
# constant folding trips an fx warning
warnings.filterwarnings("ignore", "`torch.jit.script` is not supported in Python 3.14", FutureWarning)
warnings.filterwarnings("ignore", "Attempted to insert a get_attr Node", UserWarning)
