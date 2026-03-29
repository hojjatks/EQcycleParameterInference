import numpy as np
from Experiment3 import parameter_to_data_map
import sys
import os
import h5py

u_topush = np.load("u_topush.npy") # loading the samples to pushforward. These samples are generated in PlotParameters_with_emulator.ipynb



if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(1)

    index = int(sys.argv[1])  # Convert command-line argument to integer

params = u_topush[:,index] # taking the index^th sample to pushforward
member_path=""
model_output,Toofine_or_Noevent = parameter_to_data_map(params,member_path)
    # Save model_output in JLD2 format (using HDF5)
if Toofine_or_Noevent==False:
    np.save("output.npy", model_output)
    print(f"✅ Saved model output")