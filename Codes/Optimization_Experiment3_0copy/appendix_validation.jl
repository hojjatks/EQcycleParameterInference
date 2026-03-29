using NPZ
using JLD2, TOML
using Plots
using Distributions, LinearAlgebra, Statistics, Random
using CalibrateEmulateSample
using CalibrateEmulateSample.Utilities
using CalibrateEmulateSample.ParameterDistributions
using CalibrateEmulateSample.Emulators
using CalibrateEmulateSample.MarkovChainMonteCarlo
using CalibrateEmulateSample.DataContainers
using CalibrateEmulateSample.EnsembleKalmanProcesses
using CalibrateEmulateSample.EnsembleKalmanProcesses.TOMLInterface

# The goal of this code is to load the emulators and validate their performance on the training set

# The emulators are saved in "./output_structuremat_in_95_perc_out/"
# The emulators are named:
# emulator_1:2:15.jld2, emulator_1:2:17.jld2,emulator_1:2:21.jld2,emulator_1:2:23.jld2
# loading the emulators:
emulator_9 = load("./output_structuremat_in_95_perc_out/emulator_1:2:9.jld2", "emulator")
emulator_11 = load("./output_structuremat_in_95_perc_out/emulator_1:2:11.jld2", "emulator")
emulator_13 = load("./output_structuremat_in_95_perc_out/emulator_1:2:13.jld2", "emulator")
emulator_15 = load("./output_structuremat_in_95_perc_out/emulator_1:2:15.jld2", "emulator")
emulator_17 = load("./output_structuremat_in_95_perc_out/emulator_1:2:17.jld2", "emulator")
emulator_19 = load("./output_structuremat_in_95_perc_out/emulator_1:2:19.jld2", "emulator")
emulator_21 = load("./output_structuremat_in_95_perc_out/emulator_1:2:21.jld2", "emulator")
emulator_23 = load("./output_structuremat_in_95_perc_out/emulator_1:2:23.jld2", "emulator")  
 
# The emulators are loaded now.
# Given calibration setup in files:

exp_data_filename = "outputExperiment3/5500Experiment3.jld2"
@load exp_data_filename y Γ

# get the eki object
# Requires Julia <v1.12, EKI v2.1.0, JLD2 v0.5.11
eki_filename = "outputExperiment3/eki.jld2"
@load eki_filename eki


u_true=[5e5 ,5e5*1.05 ,5e5*1.2 ,5e5 ,5e5,
0.1,0.75,0.666666,0.666666,0.1,
8e-3*1,8e-3*1.5,8e-3*1.1,8e-3*1.8,8e-3*1,
7.5e3,7.5e3]

# get the training data
skip = 2
N_iterations_max = length(get_u(eki))
train_iterations = 1:skip:N_iterations_max - 2
@info "Excluding these iterations from test set: $(train_iterations)"

test_iterations = setdiff(1:N_iterations_max-1, train_iterations)
test_pairs = get_training_points(eki, test_iterations)

nan_cols = findall( sum(isnan.(get_outputs(test_pairs)),dims=1)[:] .> 0)
not_nan_cols = setdiff(collect(1:size(get_outputs(test_pairs),2)), nan_cols)
test_pairs = PairedDataContainer(get_inputs(test_pairs)[:,not_nan_cols],get_outputs(test_pairs)[:,not_nan_cols])


# while test iterations are fixed, each model is trained on different training data for example model 15 is trained on 1:2:15 and so on, to find the training error I need to write a loop
# I loop over the number of emulators
emulator_list = [emulator_9, emulator_11, emulator_13, emulator_15, emulator_17, emulator_19, emulator_21, emulator_23]
emulator_names = ["emulator_9","emulator_11","emulator_13","emulator_15", "emulator_17", "emulator_19", "emulator_21", "emulator_23"]
train_iterations_list = [1:2:9, 1:2:11, 1:2:13, 1:2:15, 1:2:17, 1:2:19, 1:2:21, 1:2:23]


# we want to scale the observational noise with the covariance matrix 
C = get_obs_noise_cov(eki)
svdC = svd(C)
invsqrtC = svdC.U * Diagonal(1 ./ sqrt.(svdC.S)) * svdC.Vt
 



train_errors = Float64[]
test_errors = Float64[]
weighted_train_errors = Float64[]
weighted_test_errors = Float64[]
num_train_points = Int[]

for (i, emulator) in enumerate(emulator_list)
    # get the training iterations for this emulator
    train_iter = train_iterations_list[i]
    @info "Evaluating training error for $(emulator_names[i]) trained on iterations $(train_iter)"
    train_pairs_emul = get_training_points(eki, train_iter)
    
    nan_cols = findall( sum(isnan.(get_outputs(train_pairs_emul)),dims=1)[:] .> 0)
    not_nan_cols = setdiff(collect(1:size(get_outputs(train_pairs_emul),2)), nan_cols)
    train_pairs_emul = PairedDataContainer(get_inputs(train_pairs_emul)[:,not_nan_cols],get_outputs(train_pairs_emul)[:,not_nan_cols])
    # count number of training points
    @info "Number of training points for $(emulator_names[i]): $(size(get_inputs(train_pairs_emul), 2))"
    push!(num_train_points, size(get_inputs(train_pairs_emul), 2))
    # for each emulator predic the test data:
    # using the emulator
    y_mean_test, y_var_test = Emulators.predict(emulator, get_inputs(test_pairs), transform_to_real = true)
    println("ML MSE (test set): ")
    error_test_scaled = mean((get_outputs(test_pairs) - y_mean_test) .^ 2)
    err = (get_outputs(test_pairs) - y_mean_test)
    werr = invsqrtC * err
    weighted_error_test = mean(sum(werr .^ 2, dims=1))
    push!(weighted_test_errors, weighted_error_test)
    # print both errors:
    @info "For $(emulator_names[i]), Test MSE: $(error_test_scaled), Weighted Test MSE: $(weighted_error_test)"

    println(mean((get_outputs(test_pairs) - y_mean_test) .^ 2))
    println(weighted_error_test)
    # store the test error
    push!(test_errors, mean((get_outputs(test_pairs) - y_mean_test) .^ 2))
    # for each emulator predic the train data:
    y_mean_train, y_var_train = Emulators.predict(emulator, get_inputs(train_pairs_emul), transform_to_real = true)
    println("ML MSE (train set): ")
    println(mean((get_outputs(train_pairs_emul) - y_mean_train) .^ 2))
    # store the train error
    # find the weighted train error
    err_train = (get_outputs(train_pairs_emul) - y_mean_train)
    werr_train = invsqrtC * err_train
    @info "Size of werr_train is: $(size(werr_train))"
    weighted_error_train = mean(sum(werr_train .^ 2, dims=1))
    push!(weighted_train_errors, weighted_error_train)
    @info "For $(emulator_names[i]), Train MSE: $(mean((get_outputs(train_pairs_emul) - y_mean_train) .^ 2)), Weighted Train MSE: $(weighted_error_train)"
    push!(train_errors, mean((get_outputs(train_pairs_emul) - y_mean_train) .^ 2))
end
# saving train_errors, test_errors, weighted_train_errors,weighted_error_test, num_train_points in npz file
npzwrite("./output_structuremat_in_95_perc_out/validation_errors.npz", Dict("train_errors" => train_errors, "test_errors" => test_errors, "weighted_train_errors" => weighted_train_errors, "weighted_test_errors" => weighted_test_errors, "num_train_points" => num_train_points))
@info "Validation errors saved to ./output_structuremat_in_95_perc_out/validation_errors.npz"


# for the picked emulator (emulator_21) we find the output for the u_true and save the prediction and observed y,
y_mean_true, y_cov = Emulators.predict(emulator_21, reshape(u_true, :, 1), transform_to_real = true)
y_cov_new = [similar(yc) for yc in y_cov] # create a new container
encoder_schedule = get_encoder_schedule(emulator_21)

for (yc_new, yc) in zip(y_cov_new, y_cov)
    yc_new .= Matrix(decode_with_schedule(encoder_schedule, Matrix(encode_with_schedule(encoder_schedule, yc, "out"))-I, "out"))
end
# saving the predictions and observed values
# find the weighted error for u_true
err_true = (y - y_mean_true)
werr_true = invsqrtC * err_true
weighted_error_true = sum(werr_true .^ 2)
@info "For true parameters, Prediction MSE: $(mean((y - y_mean_true) .^ 2)), Weighted Prediction MSE: $(weighted_error_true)"
# saving the results and the weighted error

npzwrite("./output_structuremat_in_95_perc_out/true_prediction_emulator_21.npz", Dict("y_mean_true" => y_mean_true, "y_var_true" => y_cov_new[1], "y_observed" => y, "weighted_error_true" => weighted_error_true)) 