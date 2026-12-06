function collect_dim_data(x::T, y, cfg) where {T}
    x_col = if x[1] isa NamedTuple
        NamedTuple([name => Array(v) for (name, v) in pairs(x[1])])
    else
        Array(x[1])
    end
    forcing_nt = NamedTuple([k => Array(v) for (k, v) in pairs(x[2])])
    targets_nt = NamedTuple([k => Array(v) for (k, v) in pairs(y[1])])
    masks_nt = NamedTuple([k => Array(v) for (k, v) in pairs(y[2])])
    return ((x_col, forcing_nt), (targets_nt, masks_nt)) |> cfg.gdev
end

function run_epoch!(loader, model, ps, st, train_state, cfg::TrainConfig)
    loss_fn = build_loss_fn(model, cfg)
    accumulate = cfg.train_loss_mode == :accumulated
    acc = 0.0
    weight = 0.0
    for (x, y) in loader
        (x_col, y_col) = collect_dim_data(x, y, cfg)
        if isemptybatch(y_col[2])
            continue
        end
        _, loss, _, train_state = Lux.Training.single_train_step!(
            cfg.autodiff_backend,
            loss_fn,
            (x_col, y_col),
            train_state;
            return_gradients = cfg.return_gradients
        )
        if accumulate
            w = _valid_count(y_col[2])
            acc += _as_float(loss) * w
            weight += w
        end
    end

    ps = train_state.parameters
    st = train_state.states
    train_loss = accumulate ? (weight == 0 ? NaN : acc / weight) : nothing

    return ps, st, train_state, train_loss
end

_as_float(x::Number) = Float64(x)
_as_float(x) = Float64(only(Array(x)))

"Number of valid entries of the first target. Weights the accumulated training loss."
_valid_count(mask) = _as_float(sum(first(mask)))

"""
    accumulated_train_losses(mean_loss, targets, loss_types, agg)

NamedTuple recorded as `l_train` when `train_loss_mode == :accumulated`.

`mean_loss` is the count-weighted mean of the minibatch training losses. It is
stored under `loss_types[1]`. With one target, aggregating a single term
returns that term, so the target entry and the aggregate entry are both
`mean_loss`. With several targets the step only returns the aggregate, so the
per-target entries are `NaN`.
"""
function accumulated_train_losses(mean_loss, targets, loss_types, agg)
    name = _loss_name(first(loss_types))
    agg_name = Symbol(agg)
    n = length(targets)
    values = n == 1 ? (mean_loss, mean_loss) : (ntuple(_ -> NaN, n)..., mean_loss)
    entries = NamedTuple{(targets..., agg_name)}(values)
    return NamedTuple{(name,)}((entries,))
end

function isemptybatch(mask)
    return all(x -> all(x .== 0), mask)
end

# TODO: move out to losses.jl?
# The `LoggingLoss` is built once here rather than inside the returned closure.
# The `TrainConfig` fields it reads are untyped, so constructing it per call would
# make the `compute_loss` invocation uninferable; Enzyme then falls back to its
# generic runtime dispatch, which annotates every argument and dies on the model
# with "Lux Layers only support `EnzymeCore.Const` annotation". Hoisting it also
# avoids rebuilding the spec on every minibatch.
function build_loss_fn(model, cfg::TrainConfig)
    logging = LoggingLoss(
        train_mode = true,
        loss_types = cfg.loss_types,
        training_loss = cfg.training_loss,
        extra_loss = cfg.extra_loss,
        agg = cfg.agg
    )
    return (model, ps, st, (x, y)) -> compute_loss(model, ps, st, (x, y), logging)
end

function evaluate_epoch(
        model, x_train, forcings_train, y_train, mask_train,
        x_val, forcings_val, y_val, mask_val, ps, st, epoch::Int,
        init::EpochSnapshot, cfg::TrainConfig;
        train_loss = nothing,
    )
    ps_cpu = ps |> cfg.cdev
    st_cpu = st |> cfg.cdev
    if cfg.train_loss_mode == :accumulated
        train_loss === nothing && throw(
            ArgumentError(
                "train_loss_mode=:accumulated needs the mean minibatch training loss",
            )
        )
        l_train = accumulated_train_losses(train_loss, model.targets, cfg.loss_types, cfg.agg)
        ŷ_train = nothing
    else
        l_train, _, ŷ_train = evaluate_acc(
            model, x_train, forcings_train, y_train, mask_train,
            ps_cpu, st_cpu, cfg.loss_types, cfg.training_loss, cfg.extra_loss, cfg.agg
        )
    end
    l_val, _, ŷ_val = evaluate_acc(
        model, x_val, forcings_val, y_val, mask_val,
        ps_cpu, st_cpu, cfg.loss_types, cfg.training_loss, cfg.extra_loss, cfg.agg
    )

    return EpochSnapshot(l_train, l_val, ŷ_train, ŷ_val, epoch)
end
