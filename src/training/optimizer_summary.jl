"""
    tree_norm(x) -> Float64

Euclidean norm of every numeric leaf in a parameter or gradient tree.
`nothing` leaves contribute nothing.
"""
function tree_norm(x::AbstractArray)
    return sqrt(_host_float(sum(abs2, x)))
end

function tree_norm(x::NamedTuple)
    s = 0.0
    for k in propertynames(x)
        s += abs2(tree_norm(getproperty(x, k)))
    end
    return sqrt(s)
end

function tree_norm(x::Tuple)
    s = 0.0
    for v in x
        s += abs2(tree_norm(v))
    end
    return sqrt(s)
end

tree_norm(::Nothing) = 0.0
tree_norm(x::Number) = abs(Float64(x))

_host_float(x::Number) = Float64(x)
_host_float(x::AbstractArray) = Float64(only(Array(x)))

"""
    branch_norms(tree) -> NamedTuple

L2 norm of each top-level branch of a parameter or gradient tree.
Keys match the branches [`apply_learning_rates!`](@ref) accepts.
"""
function branch_norms(tree)
    names = Tuple(propertynames(tree))
    values = ntuple(i -> tree_norm(getproperty(tree, names[i])), length(names))
    return NamedTuple{names}(values)
end

function _add_branch_norms(sums, grads)
    norms = branch_norms(grads)
    return sums === nothing ? norms : map(+, sums, norms)
end

function _mean_branch_norms(sums, n::Int)
    n == 0 && return (;)
    return map(s -> s / n, sums)
end

"""
    format_epoch_summary(
        epoch, nepochs, l_train, l_val, grad_norm, weight_norm, agg; rates = (;),
    ) -> String

Plain-text block for one epoch. Losses are the aggregated value of each entry.
`grad_norm` is the mean minibatch gradient norm. `weight_norm` is the parameter
norm at the end of the epoch. `rates`, when non-empty, lists learning rates
applied to the following epoch.
"""
function format_epoch_summary(
        epoch::Integer, nepochs::Integer, l_train, l_val,
        grad_norm::NamedTuple, weight_norm::NamedTuple, agg::Function;
        rates::NamedTuple = (;),
    )
    lines = String[
        "Epoch $epoch of $nepochs.",
        "Train " * _format_losses(l_train, agg) * ". Validation " *
            _format_losses(l_val, agg) * ".",
        "Gradient norm: " * _format_pairs(grad_norm) * ".",
        "Weight norm: " * _format_pairs(weight_norm) * ".",
    ]
    if !isempty(rates)
        push!(lines, "Learning rates for the next epoch: " * _format_pairs(rates) * ".")
    end
    return join(lines, "\n")
end

function _format_losses(losses, agg::Function)
    aggname = Symbol(agg)
    parts = String[]
    for k in propertynames(losses)
        entry = getproperty(losses, k)
        value = entry isa NamedTuple ? getproperty(entry, aggname) : entry
        push!(parts, string(k) * " " * _format_number(value))
    end
    return join(parts, ", ")
end

function _format_pairs(nt::NamedTuple)
    isempty(nt) && return "none"
    parts = String[]
    for k in propertynames(nt)
        push!(parts, string(k) * " " * _format_number(getproperty(nt, k)))
    end
    return join(parts, ", ")
end

_format_number(x) = @sprintf("%.4g", Float64(x))

"""
    read_learning_rates(path) -> NamedTuple

Read learning rates from a text file. Each line is `branch learning_rate`
(a colon after the branch name is also accepted). Blank lines and lines
starting with `#` are ignored. A missing file returns an empty `NamedTuple`.
"""
function read_learning_rates(path::AbstractString)
    isfile(path) || return (;)
    pairs = Pair{Symbol, Float64}[]
    seen = Set{Symbol}()
    for (lineno, raw) in enumerate(eachline(path))
        line = strip(raw)
        (isempty(line) || startswith(line, "#")) && continue
        parts = split(replace(line, ":" => " "))
        if length(parts) != 2
            throw(
                ArgumentError(
                    "line $lineno of $path: expected `branch learning_rate`, got `$raw`",
                )
            )
        end
        name = Symbol(parts[1])
        if name in seen
            throw(ArgumentError("line $lineno of $path: duplicate branch `$name`"))
        end
        eta = tryparse(Float64, parts[2])
        if eta === nothing
            throw(
                ArgumentError(
                    "line $lineno of $path: cannot parse learning rate `$(parts[2])`",
                )
            )
        end
        push!(seen, name)
        push!(pairs, name => eta)
    end
    return isempty(pairs) ? (;) : NamedTuple(pairs)
end

"""
    apply_learning_rates!(opt_state, rates::NamedTuple) -> opt_state

Set the learning rate of each named top-level branch with `Optimisers.adjust!`.
Moments stored in the optimizer state are left in place. A branch that is not
in `opt_state` is skipped with a warning.
"""
function apply_learning_rates!(opt_state, rates::NamedTuple)
    for k in propertynames(rates)
        if hasproperty(opt_state, k)
            Optimisers.adjust!(getproperty(opt_state, k), getproperty(rates, k))
        else
            @warn "optimizer reply names an unknown branch; ignored" branch = k
        end
    end
    return opt_state
end

function summary_path(paths::TrainingPaths)
    return joinpath(paths.base_dir, "summary$(paths.suffix).txt")
end

function reply_path(paths::TrainingPaths)
    return joinpath(paths.base_dir, "optimizer_reply$(paths.suffix).txt")
end

function open_optimizer_summary(paths::TrainingPaths)
    reply = reply_path(paths)
    open(summary_path(paths), "w") do io
        println(io, "Learning rates for the next epoch are read from $(basename(reply)).")
        println(
            io,
            "One line per branch: `<branch> <learning_rate>`. `#` starts a comment.",
        )
    end
    return nothing
end

function record_epoch_summary!(
        train_state, paths, epoch, nepochs, snapshot, grad_norm, ps, cfg,
    )
    cfg.optimizer_summary || return nothing
    rates = read_learning_rates(reply_path(paths))
    text = format_epoch_summary(
        epoch, nepochs, snapshot.l_train, snapshot.l_val,
        grad_norm, branch_norms(ps), cfg.agg; rates,
    )
    open(summary_path(paths), "a") do io
        println(io)
        println(io, text)
    end
    apply_learning_rates!(train_state.optimizer_state, rates)
    return nothing
end
