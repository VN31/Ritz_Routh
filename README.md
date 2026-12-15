# Ritz_Routh

A spectral (Ritz) solver for instantons and their associated quasipotentials in
systems with **degenerate diffusion**. This corresponds to systems where the
noise forces only part of the phase space, such as problems with inertia,
coloured noise, and spatially or scale-dependent forcing.

There, the Freidlin–Wentzell Lagrangian is singular and classical direct
minimisation is not tractable. Here, the action is handled in **Routhian** form.
Starting from the Freidlin–Wentzell Hamiltonian, the momenta conjugate to the
noisy variables are eliminated by a Legendre transform, recovering a partial
Lagrangian form, while the momenta conjugate to the remaining variables are
kept. The latter then act as Lagrange multipliers enforcing the deterministic
dynamics, and the instanton is recovered by jointly minimising over the physical
state and maximising over the remaining momenta.

Finally, we add the squared norm of the constraint residual to the action, where
it formally stands as an extra, ghost diffusion along the deterministic degrees
of freedom. Known as the augmentation (augmented Lagrangian) method in
constrained optimisation, it prevents the min-max iteration from oscillating,
while its extremisers coincide exactly with those of the original problem.

Path parametrisation and action evaluation follow the approach of Kikuchi,
Singh, Cates & Adhikari (*PRR* **2**, 033208 (2020)), and the min-max problem is
solved by a preconditioned gradient descent–ascent flow, in either the on-shell
(geometric) or real-time parametrisation.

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

## Examples

A few examples are provided in the repository (with more to come), including:

1. An active particle in a one-dimensional harmonic potential. This problem is
   analytically solvable, so each numerical solve reports its gap to the exact
   action and path.
2. TBA.

## Usage

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'   # first time only
julia runs/run_fig1_aoup.jl
```
