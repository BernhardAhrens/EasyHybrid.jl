using EasyHybrid
using DataFrames

@testset "optimizer summary" begin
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
end
