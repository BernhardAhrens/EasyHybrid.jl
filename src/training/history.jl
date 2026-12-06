struct TrainingHistory
    snapshots::Vector{EpochSnapshot}
end

TrainingHistory(init::EpochSnapshot) = TrainingHistory([init])

train_losses(history::TrainingHistory) = [s.l_train for s in history.snapshots]
val_losses(history::TrainingHistory) = [s.l_val   for s in history.snapshots]
predictions(history::TrainingHistory) = [s.ŷ_train for s in history.snapshots]
get_epochs(history::TrainingHistory) = [s.epoch for s in history.snapshots]

function get_loss_value_t(history::TrainingHistory, loss_type::Symbol, agg::Symbol)
    return [get_loss_value(s.l_train, loss_type, agg) for s in history.snapshots]
end

function get_loss_value_v(history::TrainingHistory, loss_type::Symbol, agg::Symbol)
    return [get_loss_value(s.l_val, loss_type, agg) for s in history.snapshots]
end

function get_prediction_values(history::TrainingHistory, target_name::Symbol, dataset_split::Symbol = :train)
    ŷ_now = last(history.snapshots)
    ŷ = if dataset_split == :train
        ŷ_now.ŷ_train
    elseif dataset_split == :validation
        ŷ_now.ŷ_val
    else
        throw(ArgumentError("Invalid dataset_split specified. Use :train or :validation."))
    end
    _require_predictions(ŷ, dataset_split)
    return getfield(ŷ, target_name)
end
function get_monitor_values(history::TrainingHistory, monitor_names::Vector{Symbol}, dataset_split::Symbol = :train)
    ŷs = if dataset_split == :train
        [s.ŷ_train for s in history.snapshots]
    elseif dataset_split == :validation
        [s.ŷ_val for s in history.snapshots]
    else
        throw(ArgumentError("Invalid dataset_split specified. Use :train or :validation."))
    end
    for ŷ in ŷs
        _require_predictions(ŷ, dataset_split)
    end
    return [get_monitor_values(ŷ, monitor_names) for ŷ in ŷs]
end

function _require_predictions(ŷ, dataset_split)
    ŷ === nothing && throw(
        ArgumentError(
            "No $dataset_split predictions were stored for this epoch. With train_loss_mode=:accumulated the training forward is skipped, so training predictions are only computed for the model returned by train.",
        )
    )
    return nothing
end

function collect_monitor_history(history_vec::Vector, monitor_names::Vector{Symbol})
    return (;
        (m => _collect_monitor_field(history_vec, m) for m in monitor_names)...,
    )
end

function _collect_monitor_field(history_vec::Vector, name::Symbol)
    entries = [getfield(snap, name) for snap in history_vec]
    first_entry = first(entries)

    if haskey(first_entry, :scalar)
        # scalar case: collect into a single vector
        return (; :scalar => [e.scalar for e in entries])

    elseif haskey(first_entry, :quantile)
        # quantile case: collect each quantile level into its own vector
        qlabels = keys(first_entry.quantile)
        return (;
            :quantile => (;
                (q => [e.quantile[q] for e in entries] for q in qlabels)...,
            ),
        )
    else
        error("Unknown monitor entry format for field $name")
    end
end

export get_loss_value_t, get_loss_value_v
export collect_monitor_history
export get_epochs
export get_monitor_values
export get_prediction_values
