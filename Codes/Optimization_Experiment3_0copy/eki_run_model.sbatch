#!/bin/bash

#SBATCH --time=8:30:00      # Walltime
#SBATCH --nodes=1           # Number of nodes
#SBATCH --ntasks=1          # One task per job array element
#SBATCH --mem-per-cpu=32G    # Memory per CPU core
#SBATCH -J "EKI_Forward"    # Job name
#SBATCH --output=outputExperiment3/eki_run_%A_%a.out  # Output log (%A = Job ID, %a = Array index)
#SBATCH --error=outputExperiment3/eki_run_%A_%a.err   # Error log

#module load julia
sleep $(( SLURM_ARRAY_TASK_ID % 60 ))

source /central/groups/astuart/hkaveh/soft/miniconda3/etc/profile.d/conda.sh
conda activate paleo
# Variables passed from `submit_eki.sbatch`
out_dir=$out_dir
data_path=$data_path
it=$it

# Get the ensemble member index from SLURM job array
j=${SLURM_ARRAY_TASK_ID}

echo "Running ensemble member $j for iteration $it..."

# Run the Julia script for this ensemble member


 
new_dir="SimModel_${it}_${j}"
mkdir -p $new_dir
cp run_computer_model.py $new_dir/
cp Experiment3.py $new_dir/
cp ../cte.py $new_dir/
cp ForwardMap.py $new_dir/ # Here for experiment 3 I wrote a new Forward map that takes into account the l1 and l2
cp ../GenPaleo3.py $new_dir/
 
 
# Run the Python script with computed indices
cd $new_dir


python run_computer_model.py "$out_dir" "$data_path" "$it" "$j"

echo "Completed: Ensemble member $j for iteration $it."
