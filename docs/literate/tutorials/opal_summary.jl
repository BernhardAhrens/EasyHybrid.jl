# # An OPAL-style optimizer reply
#
# [OPAL](https://arxiv.org/abs/2610.33826) keeps a coding agent in the training
# loop. The agent reads a short text summary and may replace the updater.
# EasyHybrid writes that summary. The reply can name any rule exported by
# Optimisers.jl. Parameter values still move only through `Optimisers.update!`.
#
# The same rule, or a new learning rate, is applied with `Optimisers.adjust!`,
# so moments stay. A different rule is built with `Optimisers.setup`, so
# moments start again. [`train_or_tune`](@ref) is the outer loop: a round
# calls [`tune`](@ref) when the reply sets `opt` or a model field, and
# [`train`](@ref) otherwise. `tune` keeps the learned parameters unless the
# model itself changes.
#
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

# ## Train, then tune
#
# `summary.txt` starts with the optimizer this round is using and with every
# Optimisers rule, written so a reply can repeat it. After each epoch the
# reply is read again.
#
# A branch line is `<branch> <learning_rate>`, `<branch> <field>=<value>`,
# or `<branch> <Rule>(...)`. `opt <Rule>(...)` replaces the whole optimizer.
# `train_or_tune` sees that `opt` line and calls `tune` for the next round.
# `prepare` runs before each round, which is where an agent would write the
# reply. Here the second round switches to `RMSProp` and gives `Q10` its own
# `Descent` rule.

outdir = mktempdir()
reply = joinpath(outdir, "optimizer_reply.txt")

function write_reply(round, _)
    round == 2 || return nothing
    write(
        reply, """
        opt RMSProp(eta=0.01)
        Q10 Descent(eta=0.01)
        """
    )
    return nothing
end

out = train_or_tune(
    model, df;
    rounds = 2,
    prepare = write_reply,
    nepochs = 2,
    batchsize = 64,
    opt = Adam(0.01),
    output_folder = outdir,
    plotting = false,
    show_progress = false,
    save_training = false,
)
println("best_epoch ", out.best_epoch)

# `summary.txt` is the text the agent reads. The setup line is the optimizer
# of this round. The last epoch names `Descent` for `Q10`.

summary = read(joinpath(outdir, "summary.txt"), String)
println(summary)
