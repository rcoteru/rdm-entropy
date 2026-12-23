# rdm-entropy: coding-agent instructions

Code for P1, *Irreversibility in Integrate-and-Fire Neural Populations*: refractory density method (RDM) + mean-field entropy production rate (EPR) for SRM₀ populations, and microscopic spin simulations to check it.

## Principles

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

### 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

### 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

### 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

### 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.

## Layout and tooling

- `src/rdme/`: the model. `mean_field.py` (RDM), `spin_model.py` (microscopic), `epr.py`,
  `hazards.py`, `equations.py`, `stability.py` (fixed points, characteristic equation,
  Hopf/fold curves, attractor classes), `chaos.py` (Lyapunov exponent, peaks), `analysis.py`
  (cycle averages, per-cycle entropy).
- `src/rdme/setups.py`: every parameter set, as `System`s (`E1`, `EI`) with anchors, sweeps,
  maps and marks. Names are dotted paths: anchor `f3det`, sweep `f3det.J`, map `f3.beta.J`,
  zoom `f3.beta.J.hh` (`Map(..., ranges=, label=)`), mark `f3det.J.cycle`. Comments there
  record what each one showed and when: read them before choosing a point.
- `scripts/`: one script per question, all on `rdme.runs.cli`:
  `phase_map` (2-D maps), `sweep` (1-D cuts from one start), `continuation` (cuts up and
  down, each value from the previous state: hysteresis), `standalone` (one point, mean field
  against spins), `conv_dt`, `conv_N`, `conv_tol` (numerical convergence).
  - Subcommands `list`, `run`, `merge`, `plot`; `-h` per subcommand for the options.
  - The settings (defaults updated by the options, `--tile` included) pick the cache by hash:
    `cache/<script>_<system>-<name>-<ic>_<hash>.pt`. Any changed setting means a new run;
    `--task/--ntasks/--device` are not settings.
  - Work is split into units (tiles of cells, or one run each); task i of n does units i,
    i+n, ..., skipping finished ones, and the last to finish merges and runs `post`.
  - Figures go to `scripts/figures/<script>/<tag>/` (gitignored, rebuilt by `plot`).
- Attractor classes, in three steps: `classify_attractor` on the trajectory at run time (stored
  as `"attractor"`), `resolve_settling` for runs still settling, `attractor_class` at plot time
  (cycle, locked, torus, chaotic, async) from the peaks and the second half of lambda.
- Tests: `uv run pytest -q` (slow convergence tests deselected; `-m slow` runs them).
- Heavy runs: torch takes every core, so run them one at a time. Maps and sweeps go to
  the cluster, as described in `scripts/slurm/GUIDE.md` (gitignored, local).
- `docs/` (gitignored): working notes, e.g. `hysteresis.md`, `pending.md`.
