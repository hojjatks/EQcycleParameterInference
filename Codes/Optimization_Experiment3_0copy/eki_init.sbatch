#!/bin/bash

#SBATCH --time=00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=1G
#SBATCH -J "EKI_Init"

module load julia

# Generate data sample before initialization
# echo "Generating data sample..."
# julia --project generate_data.jl "$out_dir" "$data_path" "$rng_seed"
# wait $!

# Initialize ensemble from priors and data
echo "Initializing ensemble from priors and data..."
julia --project initialize_EKP.jl "$out_dir" "$data_path" "$eki_path" "$toml_path" "$N_ensemble" "$rng_seed2"
wait $!

echo "EKI Initialization Completed."
