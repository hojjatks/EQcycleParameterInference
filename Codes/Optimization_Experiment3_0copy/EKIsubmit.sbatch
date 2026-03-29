#!/bin/bash

#SBATCH --time=00:02:00    # Walltime
#SBATCH --nodes=1         # Number of nodes
#SBATCH --ntasks=1        # Number of tasks (per job array element)
#SBATCH --mem-per-cpu=6G  # Memory per CPU core
#SBATCH -J "EKI_Run"      # Job name
#SBATCH --mail-user=hkaveh@caltech.edu   # email address
#SBATCH --mail-type=BEGIN
#SBATCH --mail-type=END
#SBATCH --mail-type=FAIL
# Define paths and parameters ONCE
out_dir="outputExperiment3"
data_path="5500Experiment3.jld2"
eki_path="eki.jld2"
toml_path="priors_experiment3_0.toml"
N_ensemble=90
N_iterations=35
rng_seed=235487
rng_seed2=87653
module load julia
eval "$(conda shell.bash hook)"  # Initialize Conda
conda activate paleo
# Submit initialization job and pass variables using --export
id_init_ens=$(sbatch --parsable --export=out_dir=$out_dir,data_path=$data_path,eki_path=$eki_path,toml_path=$toml_path,N_ensemble=$N_ensemble,rng_seed=$rng_seed,rng_seed2=$rng_seed2 eki_init.sbatch)

# Submit ensemble runs after initialization completes
for i in $(seq 1 $N_iterations); do
    it=$(($i - 1))

    id_ens_array=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$id_init_ens --array=1-$N_ensemble --export=out_dir=$out_dir,data_path=$data_path,it=$it eki_run_model.sbatch)
    id_ek_upd=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$id_ens_array --export=out_dir=$out_dir,eki_path=$eki_path,it=$it eki_update.sbatch)
    
    id_init_ens=$id_ek_upd  # Update dependency for next iteration
done