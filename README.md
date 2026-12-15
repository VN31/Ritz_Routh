# Ritz_Routh

Spectral (Ritz) solver for **instantons and quasipotentials of degenerate /
hypoelliptic noise** — systems where the noise does not act on every variable,
e.g. active Ornstein–Uhlenbeck particles (AOUP) and non-Markovian (coloured
noise) reductions. The action is handled in **Routhian** form (the fast/noisy
variable's momentum is kept; the slow variable's is eliminated), which keeps
the stiffness `O(1)` and makes the degenerate-noise limit well posed.

## Method

Nodal values on `N = n+1` Legendre–Gauss–Lobatto points; the action is
evaluated on a refined Gauss grid (`FastGaussQuadrature`). The min-max is
solved by gradient descent–ascent (IMEX descent in the path, Uzawa ascent in
the multiplier) with Anderson acceleration and a frozen Gauss–Newton
preconditioner. The reparametrisation rate `λ(s)` supports both the
on-shell (geometric, `T = ∞`) and real-time parametrisations.

```
core/     spectral.jl (LGL/Gauss, build_ops), reparametrisation.jl (λ_OS / λ_R),
          action.jl (Routhian density + metric 𝒢, action), gradients.jl
          (complex-step), anderson.jl, precond.jl (Gauss–Newton), gda.jl (loop)
models/   aoup_harmonic.jl  — AOUP in a harmonic trap, the exact test bench
runs/     run_fig1_aoup.jl  — harmonic AOUP figure (joint + marginal + P_st)
```

A system is a named tuple `(; dx, dη, r, τ, γ, marginal, fminus, fplus, xa, xb,
ηa, ηb)`. `solve(ops, sys, par)` returns the path, the action `S`, the physical
action and convergence diagnostics.

## Exact anchor

Harmonic AOUP, `r = τ = 1`, joint transition `(−1,0) → (1,0)`:
`S = 4.0` exactly (`S = zᵀ Σ⁻¹ z` at the target). The solver recovers
`4.0000009` (first-order flow, default `gtol = 1e-5`).

## Use

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'   # first time
julia runs/run_fig1_aoup.jl
```

## Scope of this public copy

This repository ships the **harmonic AOUP** model and its figure only — the
exact, self-validating benchmark. The quartic AOUP, Model A (active field),
Müller–Brown and Toner–Tu models, and their figure scripts, are part of the
in-progress paper and are not included here.
