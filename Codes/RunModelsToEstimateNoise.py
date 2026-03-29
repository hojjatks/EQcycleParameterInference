# This function is written to take index as input and run the true model over some time and save it.
import sys
import numpy as np
sys.path.append('/central/groups/astuart/hkaveh/QDYN/qdyn-read-only/src')  # For pyqdyn
from pyqdyn import qdyn
from ForwardMap import forwardmap
import matplotlib.pyplot as plt
import os

# Import custom modules
from cte import omega_known, T_filter, L, Mixing_up_two_close_events, v_thresh, slip_thresh, N_x_obs
import cte

def G1(u, index):

    # Run the forward model
    p = forwardmap(u, omega_known, speceified_seed=False)

    v = p.ox["v"]
    theta = p.ox["theta"]
    tau = p.ox["tau"]
    slip = p.ox["slip"]
    t = p.ox["t"]
    a = p.mesh_dict["A"]
    b = p.mesh_dict["B"]
    dc = p.mesh_dict["DC"]
    sigma = p.mesh_dict["SIGMA"]
    x_ox = p.ox["x"].unique()

    # Saving the output of the simulation in a numpy file
    np.savez('/resnick/groups/astuart/hkaveh/Data/Syntheticpaleoseismic/2DSim_MainSimulation_Tf'+str(cte.T_final)+"omega_unknown"+str(u)+'TrueModelParameters_EstimateNoise_highres'+str(index)+".npz",v=v,theta=theta,tau=tau,slip=slip,t=t,a=a,b=b,dc=dc,sigma=sigma,x_ox=x_ox)

    return

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python RunModelsToEstimateNoise.py <index>")
        sys.exit(1)

    index = int(sys.argv[1])  # Convert command-line argument to integer

    # Define input parameters
    u = np.array([cte.a_VS1sigma, cte.a_VW1sigma, cte.a_VS2sigma, cte.a_VW2sigma, cte.a_VS3sigma,
                  cte.b_VS1sigma, cte.b_VW1sigma, cte.b_VS2sigma, cte.b_VW2sigma, cte.b_VS3sigma,
                  cte.drs_VS1, cte.drs_VW1, cte.drs_VS2, cte.drs_VW2, cte.drs_VS3])

    # Run function with retrieved index
    G1(u, index)
    print(f"Running model with index {index} and parameters {u}...")
 