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
using NPZ
rng = Random.MersenneTwister(60732)
# To do:
# 1- change the vertical line to be the true parameters.
# 2- in the evaluation you have the u_true and y_true, you can plot the prediction of the emulater and compare it with the true data
# Given calibration setup in files:
exp_data_filename = "outputExperiment3/5500Experiment3.jld2"
@load exp_data_filename y Γ

# get the eki object
# Requires Julia <v1.12, EKI v2.1.0, JLD2 v0.5.11
eki_filename = "outputExperiment3/eki.jld2"
@load eki_filename eki

# get the priors
priors_filename = "priors_experiment3_0.toml"
param_dict = TOML.parsefile(priors_filename)
names = ["a_bar1", "a_bar2", "a_bar3", "a_bar4", "a_bar5", "x_1", "x_2", "x_3", "x_4", "x_5", "drs1", "drs2", "drs3", "drs4", "drs5", "l1", "l2"]
prior_vec = [get_parameter_distribution(param_dict, n) for n in names]
prior = combine_distributions(prior_vec)

# loading and plotting the output
p=plot(y,label="y (observation using u_true)")
u_true=[5e5 ,5e5*1.05 ,5e5*1.2 ,5e5 ,5e5,
0.1,0.75,0.666666,0.666666,0.1,
8e-3*1,8e-3*1.5,8e-3*1.1,8e-3*1.8,8e-3*1,
7.5e3,7.5e3]

# get the training data
N_train = 3 # trains on data 1:skip:skip*N_train
skip = 1   # 2 this works well
ROM_input_flag=true
start= 1    # 
N_iterations_max = length(get_u(eki))
train_iterations = start:skip:min(start+skip*N_train, N_iterations_max - 2)
train_pairs = get_training_points(eki, train_iterations)

test_iterations = train_iterations[end]+1:N_iterations_max-1
test_pairs = get_training_points(eki, test_iterations)

# prune NaNs (mainly in first few iterations)
nan_cols = findall( sum(isnan.(get_outputs(train_pairs)),dims=1)[:] .> 0)
not_nan_cols = setdiff(collect(1:size(get_outputs(train_pairs),2)), nan_cols)
train_pairs = PairedDataContainer(get_inputs(train_pairs)[:,not_nan_cols],get_outputs(train_pairs)[:,not_nan_cols])

nan_cols = findall( sum(isnan.(get_outputs(test_pairs)),dims=1)[:] .> 0)
not_nan_cols = setdiff(collect(1:size(get_outputs(test_pairs),2)), nan_cols)
test_pairs = PairedDataContainer(get_inputs(test_pairs)[:,not_nan_cols],get_outputs(test_pairs)[:,not_nan_cols])

                                   
# Create the ML tool (GP first)
gppackage = GPJL()
mlt = GaussianProcess(gppackage, noise_learn = false)

# data processing & dim reduction
retain_var = 0.95 # decorrelate, and reduce, retaining X fraction of variance
if ROM_input_flag==true
    encoder_schedule = [(decorrelate_sample_cov(retain_var=retain_var), "in") ,(decorrelate_structure_mat(retain_var=retain_var), "out")]
else
    encoder_schedule = [(decorrelate_structure_mat(), "in") ,(decorrelate_structure_mat(retain_var=retain_var), "out")]
# encoder_schedule = [(decorrelate_structure_mat(retain_var=retain_var), "in") ,(decorrelate_structure_mat(retain_var=retain_var), "out")] % second method
end
# Build the emulator
emulator = Emulator(mlt, train_pairs; encoder_schedule = deepcopy(encoder_schedule), encoder_kwargs = (; obs_noise_cov = Γ, prior_cov = cov(prior)), verbose=true)
# some bounds on the hyperparameters [works for GPJL()] 
n_hparams=length(get_params(mlt)[1])
# low = repeat([log(1e-5)], n_hparams) # in log space
# high = repeat([log(1e5)], n_hparams)

optimize_hyperparameters!(emulator) 

emulator_filename = "outputExperiment3/emulator_start$(start)_Ntrain$(N_train)_ROMflag$(ROM_input_flag)skip$(skip).jld2"

@save emulator_filename emulator
println("Emulator saved to $emulator_filename")



# # Validation on test data:

y_mean, y_var = Emulators.predict(emulator, reshape(u_true, :, 1), transform_to_real = true)
y_mean_test, y_var_test = Emulators.predict(emulator, get_inputs(test_pairs), transform_to_real = true)
y_mean_train, y_var_train = Emulators.predict(emulator, get_inputs(train_pairs), transform_to_real = true)



 
println("ML MSE (truth): ")
println(mean((y - vec(y_mean)) .^ 2))

println("ML MSE (train set): ")
println(mean((get_outputs(train_pairs) - y_mean_train) .^ 2))

println("ML MSE (test set): ")
println(mean((get_outputs(test_pairs) - y_mean_test) .^ 2))


# plot more validation


μ = y_mean            # 80-vector
Σ = y_var[1]          # 80×80 covariance matrix
σ = sqrt.(diag(Σ))            # std dev (length 80)
x = 1:length(μ)

println("size μ = ", size(μ))
println("size Σ = ", size(Σ))
println("size diag = ", size(diag(Σ)))
println("size σ = ", size(σ))
println("length x = ", length(x))

plot!(x, μ, ribbon=σ, fillalpha=0.2, label="μ±1σ",title = "start at $(start) with N_train $N_train with skip $(skip)_ROMflag$(ROM_input_flag)")

savefig(p, joinpath(@__DIR__, "emulate_sample_with_start_at_$(start)_Ntrain$(N_train)skip$(skip)_ROMflag$(ROM_input_flag).png"))



# Then perform the sampling - here use pCN for 17d problem

chain_length = 200_000

init_sample = get_u_mean(eki, maximum(train_iterations))# start at the mean of the last training iteration

mcmc = MCMCWrapper(pCNMHSampling(), y, prior, emulator; init_params = init_sample)
@info "Finding reasonable stepsize..."
new_step = optimize_stepsize(mcmc; rng = rng, init_stepsize = 0.1, N = 2000, discard_initial = 0)
@info "Begin MCMC - with step size $(new_step)"
chain = MarkovChainMonteCarlo.sample(mcmc, chain_length; rng = rng, stepsize = new_step, discard_initial = 2_000)

# We can print summary statistics of the MCMC chain
display(chain)

posterior = MarkovChainMonteCarlo.get_posterior(mcmc, chain)

# Back to constrained coordinates
constrained_posterior =
      Emulators.transform_unconstrained_to_constrained(prior, MarkovChainMonteCarlo.get_distribution(posterior))
constrained_eki_optimal = transform_unconstrained_to_constrained(prior, init_sample)

p = plot(prior, fill = :lightgray)
plot!(posterior, fill = :darkblue, alpha = 0.5)
for (i,sp) in enumerate(p.subplots)
    # vline!(sp, [constrained_eki_optimal[i]], lc="red", ls=:dash, lw=4) # eki at final iteration
    vline!(sp, [u_true[i]], lc="black", lw=4) # true parameter value
end
savefig(p, joinpath(@__DIR__, "posterior_marginals_start$(start)skip$(skip)Ntrain$(N_train)_ROMflag$(ROM_input_flag).png"))

# saving samples

posterior_samples = get_distribution(posterior)

constrained_posterior_samples = Emulators.transform_unconstrained_to_constrained(
   posterior,         # could be `prior` too here, (just used to get the constraints)
   posterior_samples, # the samples to be constrained
)

names = collect(keys(constrained_posterior_samples))

npzwrite(
    "posterior_samples_emulator_start$(start)_Ntrain$(N_train)_ROMflag$(ROM_input_flag)skip$(skip).npz",
    Dict(
        String(name) => vec(Array(constrained_posterior_samples[name]))   # vec: make it 1D
        for name in names
    )
)
