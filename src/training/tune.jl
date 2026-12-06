export ModelSpec, tune, train_or_tune, best_hyperparams

struct ModelSpec
    hyper_model::NamedTuple
    hyper_train::NamedTuple
end

ModelSpec(; hyper_model = NamedTuple(), hyper_train = NamedTuple()) = ModelSpec(hyper_model, hyper_train)

@generated function to_namedtuple(x)
    T = x   # a type
    names = fieldnames(T)
    types = fieldtypes(T)
    vals = [:(getfield(x, $i)) for i in 1:length(names)]
    return :(NamedTuple{$names, Tuple{$(types...)}}(($(vals...),)))
end

"""
    tune(hybrid_model, data, mspec::ModelSpec; kwargs...)
    tune(hybrid_model, data; kwargs...)
    tune(hybrid_model, data, train_cfg::TrainConfig; data_cfg::DataConfig = DataConfig(), kwargs...)

Construct a new hybrid model from `hybrid_model` plus hyperparameters, then call [`train`](@ref).

Returns a [`TrainResults`](@ref) (or `nothing` if data preparation fails, as in `train`).
"""
function tune(hybrid_model, data, mspec::ModelSpec; kwargs...)
    kwargs_model = merge(Base.structdiff(to_namedtuple(hybrid_model), NamedTuple{(:config,)}), hybrid_model.config, (; kwargs...), mspec.hyper_model)
    hm = constructHybridModel(; kwargs_model...)

    kwargs_train = merge((; kwargs...), mspec.hyper_train, (; target_names = hm.targets))
    train_cfg, data_cfg = EasyHybrid.kwargs_to_configs((), kwargs_train)
    return train(hm, data; train_cfg, data_cfg)
end

function tune(hybrid_model, data; kwargs...)
    kwargs_model = merge(Base.structdiff(to_namedtuple(hybrid_model), NamedTuple{(:config,)}), hybrid_model.config, (; kwargs...))
    hm = constructHybridModel(; kwargs_model...)

    kwargs_train = merge((; kwargs...), (; target_names = hm.targets))
    train_cfg, data_cfg = EasyHybrid.kwargs_to_configs((), kwargs_train)
    return train(hm, data; train_cfg, data_cfg)
end

function tune(hybrid_model, data, train_cfg::TrainConfig; data_cfg::DataConfig = DataConfig(), kwargs...)
    kwargs_model = merge(Base.structdiff(to_namedtuple(hybrid_model), NamedTuple{(:config,)}), hybrid_model.config, to_namedtuple(train_cfg), to_namedtuple(data_cfg), (; kwargs...))
    hm = constructHybridModel(; kwargs_model...)

    kwargs_train = merge(to_namedtuple(train_cfg), to_namedtuple(data_cfg), (; kwargs...), (; target_names = hm.targets))
    train_cfg_new, data_cfg_new = EasyHybrid.kwargs_to_configs((), kwargs_train)

    return train(hm, data; train_cfg = train_cfg_new, data_cfg = data_cfg_new)
end

function best_hyperparams(ho::Hyperoptimizer)
    return NamedTuple{Tuple(ho.params)}(ho.minimizer)
end

"""
    train_or_tune(model, data; rounds = 1, prepare = nothing, kwargs...)

Run `rounds` of training. Before each round, read `optimizer_reply.txt`.

When that reply sets `opt` or a model field (`hidden_layers`,
`input_batchnorm`, `scale_nn_outputs`), the round calls [`tune`](@ref) and
trains with the new setup. Learned parameters are carried with `train_from`
unless a model field changed. Otherwise the round calls [`train`](@ref).

`optimizer_summary` is turned on. The summary lists the optimizer used for
the round and every rule exported by Optimisers.jl. `prepare(round, previous)`
runs before the reply is read. `previous` is `nothing` on the first round
and the previous [`TrainResults`](@ref) after that.

`opt` accepts any Optimisers rule, including `OptimiserChain` and
`MixedPrecision`, or a named tuple of rules keyed by parameter branch.
"""
function train_or_tune(model, data; rounds::Integer = 1, prepare = nothing, kwargs...)
    rounds > 0 || throw(
        ArgumentError("rounds must be positive, got $rounds"),
    )
    kw = NamedTuple(kwargs)
    out = nothing
    for round in 1:rounds
        if prepare !== nothing
            prepare(round, out)
        end
        setup = _reply_for_kwargs(kw).setup
        round_kw = merge(kw, setup)
        if out !== nothing && !_model_reply(setup)
            round_kw = merge(round_kw, (; train_from = out))
        end
        round_kw = merge(round_kw, (; optimizer_summary = true))
        out = if _calls_tune(setup)
            tune(model, data; round_kw...)
        else
            train(model, data; round_kw...)
        end
    end
    return out
end

_calls_tune(setup) = haskey(setup, :opt) || _model_reply(setup)

_model_reply(setup) = any(key -> haskey(setup, key), _MODEL_KEYS)

function _reply_for_kwargs(kw)
    cfg, _, _ = kwargs_to_configs((), kw)
    return read_optimizer_reply(reply_path(resolve_paths(cfg)))
end
