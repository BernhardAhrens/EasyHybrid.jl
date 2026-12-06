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
Keys match the branches an optimizer reply can name.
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
        epoch, nepochs, l_train, l_val, grad_norm, weight_norm, agg;
        rates = (;), optimizer = "", reply = "", setup = "",
    ) -> String

Plain-text block for one epoch. Losses are the aggregated value of each entry.
`grad_norm` is the mean minibatch gradient norm. `weight_norm` is the parameter
norm at the end of the epoch. `optimizer` is the rule that produced this epoch.
`rates`, `reply`, and `setup`, when non-empty, were read for the following epoch.
"""
function format_epoch_summary(
        epoch::Integer, nepochs::Integer, l_train, l_val,
        grad_norm::NamedTuple, weight_norm::NamedTuple, agg::Function;
        rates::NamedTuple = (;),
        optimizer::AbstractString = "",
        reply::AbstractString = "",
        setup::AbstractString = "",
    )
    lines = String[
        "Epoch $epoch of $nepochs.",
        "Train " * _format_losses(l_train, agg) * ". Validation " *
            _format_losses(l_val, agg) * ".",
        "Gradient norm: " * _format_pairs(grad_norm) * ".",
        "Weight norm: " * _format_pairs(weight_norm) * ".",
    ]
    if !isempty(optimizer)
        push!(lines, "Optimizer: " * optimizer * ".")
    end
    if !isempty(rates)
        push!(lines, "Learning rates for the next epoch: " * _format_pairs(rates) * ".")
    end
    if !isempty(reply)
        push!(lines, "Optimizer for the next epoch: " * reply * ".")
    end
    if !isempty(setup)
        push!(lines, "Setup reply: " * setup * ".")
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

# Reply lines are data. Only Optimisers constructors, numbers, bools, tuples,
# and vectors are built. Names are looked up in this table, never evaluated.
const _SETUP_KEYS = (
    :opt, :nepochs, :batchsize, :hidden_layers,
    :input_batchnorm, :scale_nn_outputs,
)
const _MODEL_KEYS = (:hidden_layers, :input_batchnorm, :scale_nn_outputs)
const _RULE_ALIASES = (
    :ADAM => :Adam,
    :NADAM => :NAdam,
    :ADAMW => :AdamW,
    :RADAM => :RAdam,
    :OADAM => :OAdam,
    :ADAGrad => :AdaGrad,
    :ADADelta => :AdaDelta,
)

struct RateReply
    eta::Float64
end

struct RuleReply
    rule::Optimisers.AbstractRule
end

struct FieldReply
    fields::NamedTuple
end

struct OptimizerReply
    branches::NamedTuple
    setup::NamedTuple
end

function _rule_names()
    found = Symbol[]
    for n in names(Optimisers)
        isdefined(Optimisers, n) || continue
        v = getproperty(Optimisers, n)
        if v isa Type && v <: Optimisers.AbstractRule && v !== Optimisers.AbstractRule
            push!(found, n)
        end
    end
    return sort(found)
end

const _RULE_CONSTRUCTORS = let
    ctors = Dict{Symbol, Any}()
    for n in _rule_names()
        ctors[n] = getproperty(Optimisers, n)
    end
    for (old, new) in _RULE_ALIASES
        isdefined(Optimisers, old) || continue
        ctors[old] = getproperty(Optimisers, old)
        new in keys(ctors) || delete!(ctors, old)
    end
    ctors
end

function _default_rule(name::Symbol)
    ctor = getproperty(Optimisers, name)
    if name === :AccumGrad
        return ctor(1)
    elseif name === :OptimiserChain
        return ctor(Optimisers.ClipNorm(), Optimisers.Adam())
    elseif name === :MixedPrecision
        return ctor(Optimisers.Adam())
    else
        return ctor()
    end
end

"""
    optimizer_catalogue() -> String

One call per Optimisers rule, in a form an optimizer reply can contain.
"""
function optimizer_catalogue()
    return join((_rule_source(_default_rule(name)) for name in _rule_names()), "\n")
end

function _rule_source(rule::Optimisers.OptimiserChain)
    inner = join((_rule_source(opt) for opt in rule.opts), ", ")
    return "OptimiserChain($inner)"
end

function _rule_source(rule::Optimisers.MixedPrecision)
    inner = _rule_source(rule.rule)
    number_type = typeof(rule).parameters[1]
    if number_type === Float32
        return "MixedPrecision($inner)"
    else
        return "MixedPrecision($(nameof(number_type)), $inner)"
    end
end

_rule_source(rule::Optimisers.AccumGrad) = "AccumGrad($(rule.n))"

function _rule_source(rule::Optimisers.ClipNorm)
    omega = _source_literal(rule.omega)
    norm_p = _source_literal(rule.p)
    throw_on = _source_literal(rule.throw)
    return "ClipNorm($omega, $norm_p, throw=$throw_on)"
end

function _rule_source(rule::Optimisers.AbstractRule)
    parts = String[]
    for field in fieldnames(typeof(rule))
        value = _source_literal(getfield(rule, field))
        push!(parts, string(field) * "=" * value)
    end
    return string(nameof(typeof(rule))) * "(" * join(parts, ", ") * ")"
end

_source_literal(x::Bool) = x ? "true" : "false"
_source_literal(x::AbstractFloat) = sprint(show, x)
_source_literal(x::Integer) = string(x)

function _source_literal(x::Tuple)
    return "(" * join((_source_literal(v) for v in x), ", ") * ")"
end

_source_literal(x) = sprint(show, x)

function _show_opt(opt::Optimisers.AbstractRule)
    return _rule_source(opt)
end

function _show_opt(opt::NamedTuple)
    parts = String[]
    for k in propertynames(opt)
        push!(parts, string(k) * "=" * _show_opt(getproperty(opt, k)))
    end
    return "(" * join(parts, ", ") * ")"
end

_show_opt(opt) = sprint(show, opt)

function _show_train_setup(cfg::TrainConfig)
    opt = _show_opt(cfg.opt)
    return "opt = " * opt * ", nepochs = $(cfg.nepochs), batchsize = $(cfg.batchsize)"
end

function describe_optimizer(opt_state)
    parts = String[]
    for k in propertynames(opt_state)
        push!(parts, string(k) * " " * _describe_branch(getproperty(opt_state, k)))
    end
    return join(parts, "; ")
end

function _describe_branch(state)
    shown = unique(map(_rule_source, _rules_of(state)))
    isempty(shown) && return "none"
    length(shown) == 1 && return shown[1]
    return "mixed(" * join(shown, ", ") * ")"
end

function _rules_of(state)
    rules = Optimisers.AbstractRule[]
    _push_rules!(rules, state)
    return rules
end

function _push_rules!(rules, x::Optimisers.Leaf)
    push!(rules, x.rule)
    return nothing
end

_push_rules!(rules, ::Nothing) = nothing

function _push_rules!(rules, x::NamedTuple)
    for v in values(x)
        _push_rules!(rules, v)
    end
    return nothing
end

function _push_rules!(rules, x::Tuple)
    for v in x
        _push_rules!(rules, v)
    end
    return nothing
end

_push_rules!(rules, x) = nothing

function _uniform_rule(state)
    rules = _rules_of(state)
    isempty(rules) && return nothing
    first_rule = first(rules)
    same = all(rule -> typeof(rule) == typeof(first_rule), rules)
    return same ? first_rule : nothing
end

"""
    read_optimizer_reply(path) -> OptimizerReply

Read an optimizer reply. A missing file is an empty reply.

A branch line is `<branch> <learning_rate>`, `<branch> <field>=<value> ...`,
or `<branch> <Rule>(...)`. A setup line is `opt <Rule>`, `nepochs <int>`,
`batchsize <int>`, `hidden_layers [ints]`, `input_batchnorm <bool>`, or
`scale_nn_outputs <bool>`. `#` starts a comment.
"""
function read_optimizer_reply(path::AbstractString)
    isfile(path) || return OptimizerReply((;), (;))
    branches = Pair{Symbol, Any}[]
    setup = Pair{Symbol, Any}[]
    seen_branches = Set{Symbol}()
    seen_setup = Set{Symbol}()
    for (lineno, raw) in enumerate(eachline(path))
        line = strip(raw)
        (isempty(line) || startswith(line, "#")) && continue
        name, spec = _split_reply_line(line, path, lineno)
        if name in _SETUP_KEYS
            if name in seen_setup
                throw(ArgumentError("line $lineno of $path: duplicate setup `$name`"))
            end
            push!(seen_setup, name)
            push!(setup, name => _setup_value(name, spec, path, lineno))
        else
            if name in seen_branches
                throw(ArgumentError("line $lineno of $path: duplicate branch `$name`"))
            end
            push!(seen_branches, name)
            push!(branches, name => _parse_branch_spec(spec, path, lineno))
        end
    end
    branch_nt = isempty(branches) ? (;) : NamedTuple(branches)
    setup_nt = isempty(setup) ? (;) : NamedTuple(setup)
    return OptimizerReply(branch_nt, setup_nt)
end

function _split_reply_line(line, path, lineno)
    matched = match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", line)
    if matched !== nothing && Symbol(matched.captures[1]) in _SETUP_KEYS
        return Symbol(matched.captures[1]), strip(matched.captures[2])
    end
    matched = match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.+)$", line)
    if matched === nothing
        matched = match(r"^([A-Za-z_][A-Za-z0-9_]*)\s+(.+)$", line)
    end
    if matched === nothing
        throw(
            ArgumentError(
                "line $lineno of $path: expected `branch <rate or rule>`, got `$line`",
            )
        )
    end
    return Symbol(matched.captures[1]), strip(matched.captures[2])
end

function _setup_value(name::Symbol, spec, path, lineno)
    value = _eval_value(_parse_expr(spec, path, lineno), path, lineno)
    if name === :opt
        _check_opt(value, path, lineno)
        return value
    elseif name === :nepochs || name === :batchsize
        value isa Integer || throw(
            ArgumentError("line $lineno of $path: `$name` must be an integer"),
        )
        return Int(value)
    elseif name === :hidden_layers
        return _int_vector(value, path, lineno)
    elseif name === :input_batchnorm || name === :scale_nn_outputs
        value isa Bool || throw(
            ArgumentError("line $lineno of $path: `$name` must be true or false"),
        )
        return value
    else
        throw(ArgumentError("line $lineno of $path: unknown setup `$name`"))
    end
end

function _check_opt(value, path, lineno)
    if value isa Optimisers.AbstractRule
        return nothing
    elseif value isa NamedTuple
        for k in propertynames(value)
            getproperty(value, k) isa Optimisers.AbstractRule || throw(
                ArgumentError(
                    "line $lineno of $path: opt branch `$k` is not an Optimisers rule",
                )
            )
        end
        return nothing
    else
        throw(
            ArgumentError(
                "line $lineno of $path: opt must be a rule or a named tuple of rules",
            )
        )
    end
end

function _int_vector(value, path, lineno)
    vals = value isa AbstractVector ? value : Any[]
    if !(value isa AbstractVector) || isempty(vals) || any(v -> !(v isa Integer), vals)
        throw(
            ArgumentError(
                "line $lineno of $path: hidden_layers must be a vector of integers",
            )
        )
    end
    return Int[v for v in vals]
end

function _parse_branch_spec(spec, path, lineno)
    if occursin(r"^[A-Za-z_][A-Za-z0-9_]*\s*=", strip(spec))
        return FieldReply(_keyword_tuple(spec, path, lineno))
    end
    value = _eval_value(_parse_expr(spec, path, lineno), path, lineno)
    if value isa Real
        return RateReply(Float64(value))
    elseif value isa Optimisers.AbstractRule
        return RuleReply(value)
    else
        throw(
            ArgumentError(
                "line $lineno of $path: expected a learning rate or a rule, got `$spec`",
            )
        )
    end
end

function _keyword_tuple(spec, path, lineno)
    pairs = Pair{Symbol, Any}[]
    for part in _top_level_parts(spec)
        ex = _parse_expr(part, path, lineno)
        ok = ex isa Expr && ex.head === :(=) && ex.args[1] isa Symbol
        ok || throw(
            ArgumentError("line $lineno of $path: expected field=value, got `$part`"),
        )
        push!(pairs, ex.args[1] => _eval_value(ex.args[2], path, lineno))
    end
    isempty(pairs) && throw(
        ArgumentError("line $lineno of $path: expected field=value"),
    )
    return NamedTuple(pairs)
end

function _top_level_parts(text)
    parts = String[]
    depth = 0
    start = firstindex(text)
    i = start
    while i <= lastindex(text)
        c = text[i]
        if c == '(' || c == '[' || c == '{'
            depth += 1
        elseif c == ')' || c == ']' || c == '}'
            depth -= 1
        elseif isspace(c) && depth == 0
            piece = strip(text[start:prevind(text, i)])
            isempty(piece) || push!(parts, piece)
            start = nextind(text, i)
        end
        i = nextind(text, i)
    end
    piece = strip(text[start:end])
    isempty(piece) || push!(parts, piece)
    return parts
end

function _parse_expr(text, path, lineno)
    ex = try
        Meta.parse(text)
    catch err
        err isa Meta.ParseError || rethrow()
        throw(ArgumentError("line $lineno of $path: cannot parse `$text`"))
    end
    broken = ex === nothing || (ex isa Expr && ex.head in (:error, :incomplete))
    broken && throw(ArgumentError("line $lineno of $path: cannot parse `$text`"))
    return ex
end

function _eval_value(ex, path, lineno)
    if ex isa Real || ex isa Bool
        return ex
    elseif ex isa Symbol
        return _symbol_value(ex, path, lineno)
    elseif ex isa Expr && ex.head === :tuple
        return _eval_tuple(ex, path, lineno)
    elseif ex isa Expr && ex.head === :vect
        return Any[_eval_value(arg, path, lineno) for arg in ex.args]
    elseif ex isa Expr && ex.head === :call
        return _eval_call(ex, path, lineno)
    else
        throw(
            ArgumentError(
                "line $lineno of $path: cannot use this expression in a reply",
            )
        )
    end
end

function _symbol_value(name::Symbol, path, lineno)
    name === :Float16 && return Float16
    name === :Float32 && return Float32
    name === :Float64 && return Float64
    throw(
        ArgumentError(
            "line $lineno of $path: `$name` is not allowed in an optimizer reply",
        )
    )
end

function _eval_tuple(ex, path, lineno)
    named = !isempty(ex.args) && all(arg -> arg isa Expr && arg.head === :(=), ex.args)
    if named
        pairs = Pair{Symbol, Any}[]
        for arg in ex.args
            arg.args[1] isa Symbol || throw(
                ArgumentError(
                    "line $lineno of $path: cannot use this expression in a reply",
                )
            )
            push!(pairs, arg.args[1] => _eval_value(arg.args[2], path, lineno))
        end
        return NamedTuple(pairs)
    end
    return Tuple(_eval_value(arg, path, lineno) for arg in ex.args)
end

function _eval_call(ex, path, lineno)
    fname = ex.args[1]
    fname isa Symbol || throw(
        ArgumentError(
            "line $lineno of $path: cannot use this expression in a reply",
        )
    )
    args = Any[]
    kwargs = Pair{Symbol, Any}[]
    for arg in ex.args[2:end]
        if arg isa Expr && arg.head === :parameters
            for param in arg.args
                _push_kw!(kwargs, param, path, lineno)
            end
        elseif arg isa Expr && (arg.head === :kw || arg.head === :(=))
            _push_kw!(kwargs, arg, path, lineno)
        else
            push!(args, _eval_value(arg, path, lineno))
        end
    end
    if fname === :Float16 || fname === :Float32 || fname === :Float64
        length(args) == 1 && isempty(kwargs) || throw(
            ArgumentError("line $lineno of $path: `$fname` takes one number"),
        )
        return getfield(Base, fname)(only(args))
    end
    ctor = get(_RULE_CONSTRUCTORS, fname, nothing)
    if ctor === nothing
        throw(
            ArgumentError(
                "line $lineno of $path: `$fname` is not an Optimisers rule",
            )
        )
    end
    result = try
        isempty(kwargs) ? ctor(args...) : ctor(args...; kwargs...)
    catch err
        detail = sprint(showerror, err)
        throw(
            ArgumentError(
                "line $lineno of $path: `$fname` could not be constructed ($detail)",
            )
        )
    end
    return result
end

function _push_kw!(kwargs, ex, path, lineno)
    ok = ex isa Expr && (ex.head === :kw || ex.head === :(=)) && ex.args[1] isa Symbol
    ok || throw(
        ArgumentError(
            "line $lineno of $path: cannot use this expression in a reply",
        )
    )
    push!(kwargs, ex.args[1] => _eval_value(ex.args[2], path, lineno))
    return nothing
end

function _rates_of(reply::OptimizerReply)
    pairs = Pair{Symbol, Float64}[]
    for k in propertynames(reply.branches)
        spec = getproperty(reply.branches, k)
        spec isa RateReply && push!(pairs, k => spec.eta)
    end
    return isempty(pairs) ? (;) : NamedTuple(pairs)
end

function _branch_reply_text(reply::OptimizerReply)
    parts = String[]
    for k in propertynames(reply.branches)
        spec = getproperty(reply.branches, k)
        spec isa RateReply && continue
        push!(parts, string(k) * " " * _spec_text(spec))
    end
    return join(parts, "; ")
end

_spec_text(spec::RuleReply) = _rule_source(spec.rule)

function _spec_text(spec::FieldReply)
    parts = String[]
    for k in propertynames(spec.fields)
        push!(parts, string(k) * "=" * sprint(show, getproperty(spec.fields, k)))
    end
    return join(parts, " ")
end

function _setup_text(reply::OptimizerReply)
    isempty(reply.setup) && return ""
    parts = String[]
    for k in propertynames(reply.setup)
        push!(parts, string(k) * " " * _show_opt(getproperty(reply.setup, k)))
    end
    return join(parts, "; ")
end

"""
    apply_optimizer_reply!(train_state, ps, reply) -> train_state

Apply an [`OptimizerReply`](@ref). A learning rate or the same rule uses
`Optimisers.adjust!` and keeps moments. A different rule uses `Optimisers.setup`
and starts moments again. Return the train state to keep using.
"""
function apply_optimizer_reply!(train_state, ps, reply::OptimizerReply)
    opt_state = _apply_to_state(train_state.optimizer_state, ps, reply)
    opt_state === train_state.optimizer_state && return train_state
    return _with_optimizer_state(train_state, opt_state)
end

function _apply_to_state(opt_state, ps, reply::OptimizerReply)
    if haskey(reply.setup, :opt)
        opt_state = _apply_opt(opt_state, ps, reply.setup.opt, reply.branches)
    end
    for k in propertynames(reply.branches)
        if hasproperty(opt_state, k)
            spec = getproperty(reply.branches, k)
            opt_state = _apply_spec(opt_state, ps, k, spec)
        else
            @warn "optimizer reply names an unknown branch; ignored" branch = k
        end
    end
    return opt_state
end

function _apply_opt(opt_state, ps, rule::Optimisers.AbstractRule, branches)
    for k in propertynames(opt_state)
        k in propertynames(branches) && continue
        opt_state = _apply_rule(opt_state, ps, k, rule)
    end
    return opt_state
end

function _apply_opt(opt_state, ps, rules::NamedTuple, branches)
    for k in propertynames(rules)
        k in propertynames(branches) && continue
        if hasproperty(opt_state, k)
            opt_state = _apply_rule(opt_state, ps, k, getproperty(rules, k))
        else
            @warn "optimizer reply names an unknown branch; ignored" branch = k
        end
    end
    return opt_state
end

function _apply_spec(opt_state, ps, k, spec::RateReply)
    Optimisers.adjust!(getproperty(opt_state, k), spec.eta)
    return opt_state
end

function _apply_spec(opt_state, ps, k, spec::FieldReply)
    state = getproperty(opt_state, k)
    rule = _uniform_rule(state)
    for field in propertynames(spec.fields)
        if rule === nothing || !_has_field(rule, field)
            throw(
                ArgumentError(
                    "optimizer reply sets `$field`, which is not a field of this rule",
                )
            )
        end
    end
    try
        Optimisers.adjust!(state; spec.fields...)
    catch err
        err isa ArgumentError || rethrow()
        throw(ArgumentError("optimizer reply: " * err.msg))
    end
    return opt_state
end

function _apply_spec(opt_state, ps, k, spec::RuleReply)
    return _apply_rule(opt_state, ps, k, spec.rule)
end

function _apply_rule(opt_state, ps, k, rule)
    state = getproperty(opt_state, k)
    current = _uniform_rule(state)
    if current !== nothing && typeof(current) == typeof(rule)
        Optimisers.adjust!(state, rule)
        return opt_state
    end
    new_state = try
        Optimisers.setup(rule, getproperty(ps, k))
    catch err
        detail = sprint(showerror, err)
        msg = "optimizer reply could not be applied; branch left unchanged"
        @warn msg branch = k error = detail
        return opt_state
    end
    if current !== nothing
        @warn "optimizer reply replaced the rule; moments start again" branch = k rule =
            _rule_source(rule)
    end
    return _set_branch(opt_state, k, new_state)
end

function _has_field(rule, name::Symbol)
    name in fieldnames(typeof(rule)) && return true
    if rule isa Optimisers.OptimiserChain
        return any(opt -> _has_field(opt, name), rule.opts)
    elseif rule isa Optimisers.MixedPrecision
        return _has_field(rule.rule, name)
    else
        return false
    end
end

function _set_branch(opt_state::NamedTuple, k::Symbol, value)
    names = propertynames(opt_state)
    vals = ntuple(length(names)) do i
        return names[i] === k ? value : getproperty(opt_state, names[i])
    end
    return NamedTuple{names}(vals)
end

function _with_optimizer_state(train_state, opt_state)
    return Lux.Training.TrainState(
        train_state.cache,
        train_state.objective_function,
        train_state.allocator_cache,
        train_state.model,
        train_state.parameters,
        train_state.states,
        train_state.optimizer,
        opt_state,
        train_state.step,
    )
end

function summary_path(paths::TrainingPaths)
    return joinpath(paths.base_dir, "summary$(paths.suffix).txt")
end

function reply_path(paths::TrainingPaths)
    return joinpath(paths.base_dir, "optimizer_reply$(paths.suffix).txt")
end

function open_optimizer_summary(paths::TrainingPaths, cfg::TrainConfig)
    reply = reply_path(paths)
    open(summary_path(paths), "w") do io
        println(io, "Setup: " * _show_train_setup(cfg) * ".")
        println(
            io,
            "After each epoch the next optimizer is read from $(basename(reply)).",
        )
        println(io, "A `#` starts a comment. Branch lines and setup lines:")
        println(io, "  <branch> <learning_rate>     same rule, moments kept")
        println(io, "  <branch> <field>=<value>     same rule, moments kept")
        println(io, "  <branch> <Rule>(...)         a new rule starts moments again")
        println(io, "  opt <Rule>(...)              every branch, or the next tune")
        println(io, "  opt (<branch>=<Rule>(...), ...)")
        println(io, "  nepochs <int>    batchsize <int>")
        println(io, "  hidden_layers [ints]")
        println(io, "  input_batchnorm <bool>    scale_nn_outputs <bool>")
        println(io, "train_or_tune calls tune when opt or a model field is set.")
        println(io, "Rules from Optimisers.jl:")
        println(io, optimizer_catalogue())
    end
    return nothing
end

function record_epoch_summary!(
        train_state, paths, epoch, nepochs, snapshot, grad_norm, ps, cfg,
    )
    cfg.optimizer_summary || return train_state
    reply = read_optimizer_reply(reply_path(paths))
    text = format_epoch_summary(
        epoch, nepochs, snapshot.l_train, snapshot.l_val,
        grad_norm, branch_norms(ps), cfg.agg;
        rates = _rates_of(reply),
        optimizer = describe_optimizer(train_state.optimizer_state),
        reply = _branch_reply_text(reply),
        setup = _setup_text(reply),
    )
    open(summary_path(paths), "a") do io
        println(io)
        println(io, text)
    end
    return apply_optimizer_reply!(train_state, ps, reply)
end
