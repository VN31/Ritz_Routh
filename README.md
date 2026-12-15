# Ritz_Routh

A spectral (Ritz) solver for instantons (the most probable transition paths
between two end points, or two fixed states of the system, typically fixed
points in different basins of attraction) and the associated quasipotentials,
based on the direct optimisation of the Freidlin–Wentzell action, aimed at rare
events driven by **degenerate (hypoelliptic) diffusion**, i.e. systems where the noise
forces only part of the phase space, such as active Ornstein–Uhlenbeck
particles and coloured-noise reductions. There the Freidlin–Wentzell
Lagrangian is singular and the Hamiltonian is not convex along the unforced
degrees of freedom, so the action is treated in **Routhian** form: the momentum
conjugate to the noisy variable is kept, the one conjugate to the deterministic
variable is eliminated. This keeps the problem well posed and the stiffness
`O(1)` in the degenerate limit.

The path is represented on a Legendre–Gauss–Lobatto spectral basis, the action
is evaluated by Gauss quadrature, and the min-max is solved by a preconditioned
gradient descent–ascent flow (Anderson-accelerated, with a frozen Gauss–Newton
preconditioner), in either the on-shell (geometric) or real-time
parametrisation.

## Layout

```
core/     spectral.jl, reparametrisation.jl (λ_OS / λ_R), action.jl
          (Routhian density + metric), gradients.jl, anderson.jl, precond.jl, gda.jl
models/   aoup_harmonic.jl  (AOUP in a harmonic trap, the exact test bench)
runs/     run_fig1_aoup.jl
```

A system is a named tuple `(; dx, dη, r, τ, γ, marginal, fminus, fplus, xa, xb,
ηa, ηb)`; `solve(ops, sys, par)` returns the path, the action and convergence
diagnostics.

## Usage

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'   # first time only
julia runs/run_fig1_aoup.jl
```

For the harmonic AOUP everything is known in closed form, so each solve reports
its gap to the exact action, the natural first check that the method is
working.

This public copy ships the harmonic-AOUP benchmark only; the other models and
figures belong to an in-progress paper.
