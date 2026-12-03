# Particle positions in [0, 1) as .npy, shape (nt, J).

using JLD2
using NPZ
using AggDiff            # JLD2 needs the stored types
import SciMLBase         # for the (stripped) ODESolution

path = joinpath(Base.@__DIR__, "..", "runs", "cluster-coarsening-paper", "run_3_good")
infile = joinpath(path, "particles_coalescence.jld2")
outfile = joinpath(path, "particles_positions.npy")

println("Loading particles from ", infile, "...")

sol = jldopen(infile, "r") do f
    f["sol"]
end

X = permutedims(reduce(hcat, sol.u))    # (nt, J)
X = mod.(X, 1.0)

println("Saving array of size ", size(X), " to ", outfile, "...")
npzwrite(outfile, X)

println("Done!")
