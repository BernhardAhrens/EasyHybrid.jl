using EasyHybrid
using DataFrames

@testset "optimizer summary" begin
    absolute_dir = mktempdir()
    @test EasyHybrid.get_output_path(; folder_to_save = absolute_dir) == absolute_dir
    tree = (ps = (w = Float32[3, 4], b = Float32[0]), Q10 = Float32[2])
    norms = EasyHybrid.branch_norms(tree)
    @test norms.ps ≈ 5
    @test norms.Q10 ≈ 2
    @test EasyHybrid.tree_norm(nothing) == 0
    @test EasyHybrid.branch_norms((;)) == (;)

    summed = EasyHybrid._add_branch_norms(nothing, tree)
    summed = EasyHybrid._add_branch_norms(summed, tree)
    averaged = EasyHybrid._mean_branch_norms(summed, 2)
    @test averaged.ps ≈ 5
    @test averaged.Q10 ≈ 2
    @test EasyHybrid._mean_branch_norms(nothing, 0) == (;)

    losses = (mse = (reco = 0.184, sum = 0.184), r2 = (reco = 0.81, sum = 0.81))
    text = EasyHybrid.format_epoch_summary(
        40, 200, losses, losses, (ps = 1.2, Q10 = 0.04), (ps = 18.6, Q10 = 0.51), sum,
    )
    @test occursin("Epoch 40 of 200.", text)
    @test occursin("Train mse 0.184, r2 0.81.", text)
    @test occursin("Validation mse 0.184, r2 0.81.", text)
    @test occursin("Gradient norm: ps 1.2, Q10 0.04.", text)
    @test occursin("Weight norm: ps 18.6, Q10 0.51.", text)
    @test !occursin("Learning rates", text)

    rated = EasyHybrid.format_epoch_summary(
        40, 200, losses, losses, (ps = 1.2, Q10 = 0.04), (ps = 18.6, Q10 = 0.51), sum;
        rates = (ps = 1.0e-4, Q10 = 1.0e-2),
    )
    @test occursin("Learning rates for the next epoch: ps 0.0001, Q10 0.01.", rated)

    dir = mktempdir()
    reply = joinpath(dir, "optimizer_reply.txt")
    write(
        reply, """
        # keep the network small
        ps: 1.0e-4

        Q10 1.0e-2
        """
    )
    rates = EasyHybrid.read_learning_rates(reply)
    @test rates.ps == 1.0e-4
    @test rates.Q10 == 1.0e-2
    @test EasyHybrid.read_learning_rates(joinpath(dir, "missing.txt")) == (;)

    write(reply, "ps 1.0\nps 2.0\n")
    @test_throws ArgumentError EasyHybrid.read_learning_rates(reply)
    write(reply, "only_one_token\n")
    @test_throws ArgumentError EasyHybrid.read_learning_rates(reply)
    write(reply, "ps not_a_number\n")
    @test_throws ArgumentError EasyHybrid.read_learning_rates(reply)

    ps = (ps = (w = Float32[1, 2],), Q10 = Float32[0.3])
    opt_state = Optimisers.setup(Adam(0.01), ps)
    q10_state = deepcopy(opt_state.Q10.state)
    write(reply, "ps 1.0e-4\nQ10 1.0e-2\n")
    EasyHybrid.apply_learning_rates!(opt_state, EasyHybrid.read_learning_rates(reply))
    @test opt_state.ps.w.rule.eta == 1.0e-4
    @test opt_state.Q10.rule.eta == 1.0e-2
    @test opt_state.Q10.state == q10_state

    @test_logs (:warn, "optimizer reply names an unknown branch; ignored") begin
        EasyHybrid.apply_learning_rates!(opt_state, (no_such_branch = 0.1,))
    end
    @test opt_state.ps.w.rule.eta == 1.0e-4

    catalogue = EasyHybrid.optimizer_catalogue()
    for name in EasyHybrid._rule_names()
        @test occursin(string(name), catalogue)
    end
    for line in split(catalogue, '\n')
        write(reply, "branch " * line * "\n")
        parsed = EasyHybrid.read_optimizer_reply(reply)
        @test parsed.branches.branch isa EasyHybrid.RuleReply
        @test parsed.branches.branch.rule isa Optimisers.AbstractRule
    end

    write(
        reply, """
        opt (ps=AdamW(eta=1e-4, lambda=0.01, couple=false), Q10=Descent(eta=0.01))
        ps eta=1e-4 beta=(0.9, 0.99)
        """
    )
    parsed = EasyHybrid.read_optimizer_reply(reply)
    @test parsed.setup.opt.ps isa Optimisers.AdamW
    @test parsed.setup.opt.ps.couple == false
    @test parsed.setup.opt.Q10 isa Optimisers.Descent
    @test parsed.branches.ps isa EasyHybrid.FieldReply
    @test parsed.branches.ps.fields.beta == (0.9, 0.99)

    write(reply, "opt OptimiserChain(ClipNorm(1.0), Adam(eta=1e-3))\n")
    parsed = EasyHybrid.read_optimizer_reply(reply)
    @test parsed.setup.opt isa Optimisers.OptimiserChain

    write(reply, "ps println(1)\n")
    @test_throws ArgumentError EasyHybrid.read_optimizer_reply(reply)
    write(reply, "ps Adam(eta=run(1))\n")
    @test_throws ArgumentError EasyHybrid.read_optimizer_reply(reply)
    write(reply, "opt RMSProp(eta=0.01)\nopt Adam()\n")
    @test_throws ArgumentError EasyHybrid.read_optimizer_reply(reply)

    opt_state = Optimisers.setup(Adam(0.01), ps)
    q10_state = deepcopy(opt_state.Q10.state)
    write(reply, "Q10 Adam(eta=1e-3)\n")
    same = EasyHybrid.read_optimizer_reply(reply)
    updated = EasyHybrid._apply_to_state(opt_state, ps, same)
    @test updated === opt_state
    @test opt_state.Q10.rule.eta == 1.0e-3
    @test opt_state.Q10.state == q10_state

    write(reply, "ps eta=1e-4 beta=(0.9, 0.99)\n")
    EasyHybrid._apply_to_state(opt_state, ps, EasyHybrid.read_optimizer_reply(reply))
    @test opt_state.ps.w.rule.eta == 1.0e-4
    @test opt_state.ps.w.rule.beta == (0.9, 0.99)
    @test opt_state.Q10.state == q10_state

    write(reply, "Q10 Descent(eta=0.01)\n")
    replaced = Ref{Any}()
    @test_logs (:warn, "optimizer reply replaced the rule; moments start again") begin
        replaced[] = EasyHybrid._apply_to_state(
            opt_state, ps, EasyHybrid.read_optimizer_reply(reply),
        )
    end
    @test replaced[].Q10.rule isa Optimisers.Descent
    @test replaced[].Q10.rule.eta == 0.01
    @test replaced[].ps.w.rule.eta == 1.0e-4

    write(reply, "Q10 Muon()\n")
    kept = Ref{Any}()
    @test_logs (:warn, "optimizer reply could not be applied; branch left unchanged") begin
        kept[] = EasyHybrid._apply_to_state(
            replaced[], ps, EasyHybrid.read_optimizer_reply(reply),
        )
    end
    @test kept[].Q10.rule isa Optimisers.Descent

    write(reply, "ps not_a_field=1\n")
    @test_throws ArgumentError EasyHybrid._apply_to_state(
        kept[], ps, EasyHybrid.read_optimizer_reply(reply),
    )
    fresh = Optimisers.setup(Adam(0.01), ps)
    write(reply, "opt RMSProp(eta=0.01)\nQ10 Descent(eta=0.01)\n")
    both = EasyHybrid.read_optimizer_reply(reply)
    first_state = EasyHybrid._apply_to_state(fresh, ps, both)
    second_state = EasyHybrid._apply_to_state(first_state, ps, both)
    @test second_state === first_state
    @test first_state.ps.w.rule isa Optimisers.RMSProp
    @test first_state.Q10.rule isa Optimisers.Descent

    @test EasyHybrid._calls_tune((; opt = Adam()))
    @test EasyHybrid._calls_tune((; hidden_layers = [2]))
    @test !EasyHybrid._calls_tune((; nepochs = 2))
    @test EasyHybrid._model_reply((; hidden_layers = [2]))
    @test !EasyHybrid._model_reply((; opt = Adam()))
end

@testset "optimizer summary during train" begin
    function RbQ10(; ta, Q10, rb, tref = 15.0f0)
        reco = rb .* Q10 .^ (0.1f0 .* (ta .- tref))
        return (; reco, Q10, rb)
    end
    parameters = (rb = (3.0f0, 0.0f0, 13.0f0), Q10 = (2.0f0, 1.0f0, 4.0f0))
    model = constructHybridModel(
        [:sw_pot, :dsw_pot], [:ta], [:reco], RbQ10, parameters, [:rb], [:Q10];
        hidden_layers = [4],
    )
    n = 48
    ta = Float32.(15 .+ randn(n))
    sw = Float32.(abs.(20 .+ 5 .* randn(n)))
    df = DataFrame(;
        ta = ta,
        sw_pot = sw,
        dsw_pot = Float32.(vcat(0, diff(sw))),
        reco = Float32.(2 .+ 0.1 .* randn(n)),
    )

    dir = mktempdir()
    write(joinpath(dir, "optimizer_reply_reactive.txt"), "ps 1.0e-4\nQ10 1.0e-2\n")
    out = train(
        model, df;
        nepochs = 2,
        batchsize = 16,
        plotting = false,
        show_progress = false,
        save_training = false,
        optimizer_summary = true,
        output_folder = dir,
        model_name = "reactive",
    )
    @test !isnothing(out)

    summary = read(joinpath(dir, "summary_reactive.txt"), String)
    @test occursin("optimizer_reply_reactive.txt", summary)
    @test occursin("Epoch 1 of 2.", summary)
    @test occursin("Epoch 2 of 2.", summary)
    @test occursin("Gradient norm:", summary)
    @test occursin("ps", summary)
    @test occursin("Q10", summary)
    @test occursin("Learning rates for the next epoch: ps 0.0001, Q10 0.01.", summary)
    @test occursin("Setup: opt =", summary)
    @test occursin("Rules from Optimisers.jl:", summary)
    @test occursin("Muon(", summary)
end

@testset "optimizer reply replaces the rule" begin
    function RbQ10(; ta, Q10, rb, tref = 15.0f0)
        reco = rb .* Q10 .^ (0.1f0 .* (ta .- tref))
        return (; reco, Q10, rb)
    end
    parameters = (rb = (3.0f0, 0.0f0, 13.0f0), Q10 = (2.0f0, 1.0f0, 4.0f0))
    model = constructHybridModel(
        [:sw_pot], [:ta], [:reco], RbQ10, parameters, [:rb], [:Q10];
        hidden_layers = [4],
    )
    n = 32
    ta = Float32.(15 .+ randn(n))
    sw = Float32.(abs.(20 .+ 5 .* randn(n)))
    df = DataFrame(; ta, sw_pot = sw, reco = Float32.(2 .+ 0.1 .* randn(n)))

    dir = mktempdir()
    write(joinpath(dir, "optimizer_reply.txt"), "Q10 Descent(eta=0.01)\n")
    train(
        model, df;
        nepochs = 2,
        batchsize = 16,
        plotting = false,
        show_progress = false,
        save_training = false,
        optimizer_summary = true,
        output_folder = dir,
    )
    summary = read(joinpath(dir, "summary.txt"), String)
    @test occursin("Optimizer for the next epoch: Q10 Descent(eta=0.01).", summary)
    @test occursin("Q10 Descent(eta=0.01).", summary)

    replied = Ref(false)
    function write_reply(round, _)
        round == 2 || return nothing
        write(
            joinpath(dir, "optimizer_reply.txt"),
            "opt RMSProp(eta=0.01)\nhidden_layers [2]\n",
        )
        replied[] = true
        return nothing
    end
    out = train_or_tune(
        model, df;
        rounds = 2,
        prepare = write_reply,
        nepochs = 1,
        batchsize = 16,
        opt = Adam(0.01),
        plotting = false,
        show_progress = false,
        save_training = false,
        output_folder = dir,
    )
    @test replied[]
    @test !isnothing(out)
    tuned = read(joinpath(dir, "summary.txt"), String)
    @test occursin(
        "Setup: opt = RMSProp(eta=0.01, rho=0.9, epsilon=1.0e-8, centred=false), nepochs",
        tuned,
    )
    @test occursin("Setup reply: opt RMSProp", tuned)
    lengths = Int[]
    function collect_lengths(x)
        if x isa AbstractArray
            push!(lengths, length(x))
        elseif x isa NamedTuple
            for value in values(x)
                collect_lengths(value)
            end
        end
        return nothing
    end
    collect_lengths(out.ps)
    @test 2 in lengths
    @test !(4 in lengths)
end
