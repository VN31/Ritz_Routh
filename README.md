# Ritz_Routh: A Spectral, Routhian-based, solver for instantons

The solver computes instantons and quasipotentials in systems with
**degenerate diffusion**, ie where the noise forces only part of the degree of freedom.
This corresponds in particular to problems with inertia, coloured noise, and spatially or scale-dependent forcing.

There, the Freidlin–Wentzell Lagrangian is singular and classical direct
minimisation is not tractable. Here, the action is thus handled in **Routhian** form.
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

The method spans degenerate-noise problems from exactly solvable benchmarks to
active field theories. The repository ships the first example below, with the
others added as the accompanying paper is released:

* `run_fig1_aoup.jl` : an active Ornstein–Uhlenbeck particle in a harmonic trap.
  Everything is known in closed form, so each solve reports its gap to the exact
  action and path (included).
* quartic AOUP : the same active particle in a quartic potential. Evolution of
  the escape action as a function of the noise correlation time (coming).
* Müller–Brown : inertial (underdamped) escape in the Müller–Brown potential
  (coming).
* Model A : nucleation in a phase-field model, driven by time-correlated noise
  (coming).
* Toner–Tu : reversal of a polar flock through a limit cycle on the separatrix
  (coming).

## Usage

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'   # first time only
julia runs/run_fig1_aoup.jl
```
