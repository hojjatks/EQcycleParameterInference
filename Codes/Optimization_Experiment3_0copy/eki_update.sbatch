#!/bin/bash

#SBATCH --time=5:00       # Walltime
#SBATCH --nodes=1          # Number of nodes
#SBATCH --ntasks=1         # One task per update job
#SBATCH --mem-per-cpu=1G   # Memory per CPU core
#SBATCH -J "EKI_Update"    # Job name
#SBATCH --output=outputExperiment3/eki_update_%j.out  # Output log file (%j = Job ID)
#SBATCH --error=outputExperiment3/eki_update_%j.err   # Error log file

module load julia

# Variables passed from `submit_eki.sbatch`
out_dir=$out_dir
eki_path=$eki_path
it=$it  # Current iteration

echo "Updating EKI for iteration $it..."

# Run the Julia update script
julia --project update_EKP.jl "$out_dir" "$eki_path" "$it"

echo "EKI update completed for iteration $it."
