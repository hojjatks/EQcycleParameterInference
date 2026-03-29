import sys
import toml
import h5py
import numpy as np
import os
from Experiment3 import parameter_to_data_map
def path_to_ensemble_member(load_path, iteration, member, pad_zeros=3):
    """
    Constructs the path to a specific ensemble member's directory.
    """
    
    load_dir = os.path.join(load_path, f"iteration_{str(iteration).zfill(pad_zeros)}")
    subdir_name = f"member_{str(member).zfill(pad_zeros)}"
    return os.path.join(load_dir, subdir_name) # typical output of this function:   load_path/iteration_XXX/member_YYY


def load_rng(data_path):
    # This function loads the random number generator (rng_model) from a JLD2 (HDF5) file.
    """
    Loads the rng_model from a JLD2 file (equivalent of Julia's `@load`).
    """
    with h5py.File(data_path, "r") as f:
        rng_model = f["rng_model"][()] if "rng_model" in f else None
    return rng_model

def get_parameter_values(param_file, names):
    """
    Extracts the 'value' field from a TOML file for specified keys.

    Args:
        param_file (str): Path to the TOML file containing parameter data.
        names (list): A list of keys whose 'value' fields should be extracted.

    Returns:
        list: A list of values corresponding to the keys in `names`, in order.
    """
    if not os.path.exists(param_file):
        print(f"Warning: {param_file} does not exist.")
        return []

    try:
        param_data = toml.load(param_file)
        return [param_data[n]["value"] for n in names if n in param_data]
    except Exception as e:
        print(f"Error loading parameters from {param_file}: {e}")
        return []
# def parameter_to_data_map(drs):
#     """
#     Model function: Computes a 2D output based on drs.
#     """
#     return np.array([np.abs(drs*1000 - 0.009) + 2.3935085910454252, np.abs(drs*1000 - 0.009)  + 7.02289773594174])

def main():
    # Read command-line arguments
    output_dir = sys.argv[1]  # Output directory
    data_path = os.path.join(f"../{output_dir}", sys.argv[2])  # Path to data (truth.jld2)
    iteration = int(sys.argv[3])  # Iteration number
    member = int(sys.argv[4])  # Ensemble member index

    # Get parameter file path for this member
    # member_path = path_to_ensemble_member(f"../{output_dir}", iteration, member)
    # param_file = os.path.join(member_path, "parameters.toml")
    # # Read the parameter `drs` from the TOML file
    # param_dict = toml.load(param_file)
    # drs = param_dict.get("drs", {}).get("value", None)
    
    # get parameters
    member_path = path_to_ensemble_member(f"../{output_dir}", iteration, member)
    param_dict = os.path.join(member_path, "parameters.toml")
    names = ["a_bar1","a_bar2","a_bar3","a_bar4", "a_bar5","x_1","x_2","x_3","x_4","x_5","drs1","drs2","drs3","drs4","drs5","l1","l2"]
    params = get_parameter_values(param_dict, names)
    print(params)
    # Load rng_model (for consistency with Julia's implementation)
    rng_model = load_rng(data_path) # you can use this for consistency in generating initial conditions in your simulaitons
 
    # Compute model output (2D vector)
    print(member_path)
    model_output,Toofine_or_Noevent = parameter_to_data_map(params,member_path)
    
    # Save model_output in JLD2 format (using HDF5)
    if Toofine_or_Noevent==False:
        output_path = os.path.join(member_path, "output.jld2")
        with h5py.File(output_path, "w") as f:
            f.create_dataset("model_output", data=model_output)

        print(f"✅ Saved model output to {output_path}")

if __name__ == "__main__":
    main()
