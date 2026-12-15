# core/reparametrisation.jl — the local rate λ(s) = ds/dt of the path.
#
# Two choices, selected by the model/run (par.realtime):
#
#  • λ_OS (ON-SHELL, default): eliminate time à la Maupertuis,
#        λ_OS = sqrt(W/G),   W = |f⁺|²_b⁺ + ρ|f⁻|² − 2p·f⁻,   G = |η'|²_b⁺ + ρ|x'|².
#    Free duration (the transition time, infinite between fixed points, drops out);
#    the action becomes geometric, reparametrisation invariant. This is the paper's
#    mode for anything connecting fixed points.
#
#  • λ_R (REAL-TIME): FIX the rate, λ_R = 2/T (interval [-1,1] ↦ [0,T]), i.e. keep
#    physical time. Useful when the path winds (inertia: Müller–Brown) and the
#    arc-length description is no longer smooth — then truncate to a finite horizon
#    T at an exponentially small error. No clip, no √: λ ≡ constant.
#
# The TWO pathologies of λ_OS (off solution) and their SMOOTH guards (complex-step
# needs analyticity: no hard max/abs):
#   1) W<0 (the −2p·f⁻ term is free while p rises) -> smooth positive part W₊;
#      without it λ_OS is imaginary and blows up (the ρ=0 ablation of the paper).
#   2) λ_OS→0 at fixed points (infinite time), →∞ where the path stalls -> smooth
#      floor/ceiling [λmin,λmax]. The floor bounds the horizon T=∫ds/λ ≤ 2/λmin;
#      that is the knob to watch (resolution starvation if too high — see runs).
# q=6: clip invisible at a factor 2 from the edge (relative bias 2⁻ᵠ/q ≈ 0.26%).

# clipped on-shell rate
function λ_OS(W, G, par)
    Wp = 0.5 * (W + sqrt(W^2 + par.δW^2))              # smooth positive part
    λ0 = sqrt(Wp / (G + par.δG))
    λf = (λ0^par.q + par.λmin^par.q)^(1 / par.q)        # smooth floor
    (λf^(-par.q) + par.λmax^(-par.q))^(-1 / par.q)      # smooth ceiling
end

# fixed real-time rate (horizon T): λ ≡ 2/T
λ_R(par) = 2 / par.T

# selector: par.realtime=true -> λ_R, else λ_OS (default)
reparam(W, G, par) = get(par, :realtime, false) ? λ_R(par) : λ_OS(W, G, par)
