# # An OPAL-style learning-rate reply
#
# [OPAL](https://arxiv.org/abs/2610.33826) keeps a coding agent in the training
# loop. The agent reads a short text summary and may change the updater.
# EasyHybrid writes that summary and applies one reply: a learning rate for
# each top-level parameter branch. Parameter values still move only through
# `Optimisers.update!`. Moments stored by Adam stay in place, because the
# reply calls `Optimisers.adjust!`.
#
# The summary is plain text, so it can be pasted into the agent's window.
# This page does not call the Python `opal` package and does not archive
# gradients.
#
# ## A small hybrid model
#
# One network predicts basal respiration `rb`. `Q10` is a global parameter.
# The parameter tree therefore has two branches, `ps` and `Q10`. A model with
# several networks uses the network names (`RUE`, `Rb`) instead of `ps`.

using EasyHybrid
using DataFrames
using Random

function RbQ10(; ta, Q10, rb, tref = 15.0f0)
    reco = rb .* Q10 .^ (0.1f0 .* (ta .- tref))
    return (; reco, Q10, rb)
end

parameters = (
    rb = (3.0f0, 0.0f0, 13.0f0),
    Q10 = (2.0f0, 1.0f0, 4.0f0),
)
model = constructHybridModel(
    [:sw_pot],
    [:ta],
    [:reco],
    RbQ10,
    parameters,
    [:rb],
    [:Q10];
    hidden_layers = [8],
    activation = tanh,
)

Random.seed!(11)
n = 256
ta = Float32.(10 .+ 15 .* rand(n))
sw = Float32.(rand(n) .* 400)
rb = 1.5f0 .+ 2.0f0 .* sw ./ 400
reco = rb .* (2.0f0 .^ (0.1f0 .* (ta .- 15)))
reco = reco .+ 0.05f0 .* randn(Float32, n)
df = DataFrame(; ta, sw_pot = sw, reco)

# ## The reply file
#
# Write `optimizer_reply.txt` in the output folder before `train`, or replace
# it while training is running. `train` reads it again after every epoch and
# uses those rates on the following epoch. Writing the same rate again does
# not reset Adam's moments.
#
# Each line is `branch learning_rate`. A colon after the branch name is also
# accepted. Blank lines and lines starting with `#` are ignored. A missing
# file leaves the rates unchanged.

outdir = mktempdir()
reply = joinpath(outdir, "optimizer_reply.txt")
write(
    reply, """
    # slow the network, leave Q10 faster
    ps 1.0e-4
    Q10 0.01
    """
)

# ## Train
#
# `optimizer_summary = true` is ignored on the `Optimization.jl` path, which
# includes LBFGS. Pass an `Optimisers.jl` rule such as `Adam`.

out = train(
    model, df;
    nepochs = 4,
    batchsize = 64,
    opt = Adam(0.01),
    optimizer_summary = true,
    output_folder = outdir,
    plotting = false,
    show_progress = false,
    save_training = false,
)
println("best_epoch ", out.best_epoch)

# ## What the agent reads
#
# `summary.txt` starts with the reply format, then one block per epoch:
# aggregated losses, the mean minibatch gradient norm of each branch, the
# weight norm at the end of the epoch, and the rates applied for the next
# epoch. Branch names in that block are the names the reply file must use.

summary = read(joinpath(outdir, "summary.txt"), String)
println(summary)
