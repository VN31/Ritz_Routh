# core/core.jl — core entry point: includes the pieces in dependency order.
using LinearAlgebra, Printf, Statistics

include("spectral.jl")            # LGL, Gauss, barycentric, build_ops
include("reparametrisation.jl")   # rate λ(s) = λ_OS (on-shell) or λ_R (real time)
include("action.jl")              # Routhian density (+ metric 𝒢), action, par_default
include("gradients.jl")           # generic complex-step gradient
include("anderson.jl")            # Anderson acceleration (Tikhonov + cap)
include("precond.jl")             # frozen Gauss–Newton blocks, LU
include("gda.jl")                 # the loop: IMEX descent / Uzawa ascent
