# Activate this repository's own environment. Each run/ script includes it:
#   include(joinpath(@__DIR__, "..", "env.jl"))
# First use on a new machine: `julia --project=. -e 'using Pkg; Pkg.instantiate()'`
import Pkg
Pkg.activate(normpath(joinpath(@__DIR__)); io = devnull)
