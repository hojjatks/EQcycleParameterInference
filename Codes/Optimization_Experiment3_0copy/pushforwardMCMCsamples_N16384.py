import numpy as np
from Experiment3 import parameter_to_data_map
import sys
import os
import h5py
from ForwardMap import forwardmap,findRes
from cte import omega_known,L,x_obs,x_obs_slip,slip_thresh,T_filter, v_thresh,std_dating_noise,Time_slip_paleo,s_thresh_prime,std_slipmeasurment_noise
import multiprocessing
sys.path.append('/central/groups/astuart/hkaveh/QDYN/qdyn-read-only/src')  # For pyqdyn
from pyqdyn import qdyn
from GenPaleo3 import GenPaleo
from pandas import read_csv 

u_topush = np.load("u_topush.npy") # loading the samples to pushforward. These samples are generated in PlotParameters_with_emulator.ipynb
terminate_simulation_after_n_hours = 99



if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(1)

    index = int(sys.argv[1])  # Convert command-line argument to integer

params = u_topush[:,index] # taking the index^th sample to pushforward
u=np.array([params[0],params[1],params[2],params[3],params[4],params[5]*params[0], params[1]/params[6], params[2]*params[7],params[3]/params[8],params[4]*params[9],params[10],params[11],params[12],params[13],params[14],params[15],params[16]])   # in \R^17)

SimTime = terminate_simulation_after_n_hours*3600 # seconds

# helper:
def run_forwardmap(omega_input, omega_known, return_dict):
    p = forwardmap(omega_input, omega_known, speceified_seed=False)
    return_dict["v"] = p.ox["v"]
    return_dict["slip"] = p.ox["slip"]
    return_dict["t"] = p.ox["t"]
    return_dict["Nx"] = int(p.ox["x"].unique().shape[0])

# a code to check the resolution
asigma1=u[0]
asigma2=u[1]
asigma3=u[2]
asigma4=u[3]
asigma5=u[4]
b_VS1sigma=u[5]             # the value of b at the first VS patch
b_VW1sigma=u[6]             # the value of b at the first VW patch
b_VS2sigma=u[7]             # the value of b at the second VS patch
b_VW2sigma=u[8]             # the value of b at the second VW patch
b_VS3sigma=u[9]             # the value of b at the third VS patch
drs1=u[10]                  # uniform everywhere
drs2=u[11]                  # uniform everywhere
drs3=u[12]                  # uniform everywhere
drs4=u[13]                  # uniform everywhere
drs5=u[14]                  # uniform everywhere
l1=u[15]
l2=u[16]
omega_input=[asigma1,asigma2,asigma3,asigma4,asigma5,b_VS1sigma,b_VW1sigma,b_VS2sigma,b_VW2sigma,b_VS3sigma,drs1,drs2,drs3,drs4,drs5,l1,l2] # I used an assumed b for VS for patches at the boundary
N=findRes(omega_input,omega_known)


# we want to simulate only the parameters that lead to the resolution=2^14 in this code
if N==2**14:
# %%Run the code
    manager = multiprocessing.Manager()
    return_dict = manager.dict()
    process = multiprocessing.Process(target=run_forwardmap, args=(omega_input, omega_known, return_dict))
    process.start()
    process.join(timeout=SimTime)  # 12 hours in seconds
    if process.is_alive():
        print("⚠️ forwardmap exceeded SimTime. Terminating...")
        print("The output of this simulation is ran over a time smaller than T_final")
        process.terminate()
        process.join()
        quants_ox = ("t", "x", "y", "z", "v", "theta", "tau", "tau_dot", "slip", "sigma")
        data_ox = read_csv('output_ox', header=None, names=quants_ox, delim_whitespace=True, comment="#")
        
        t=data_ox["t"]
        v=data_ox["v"]
        x=data_ox["x"]
        slip=data_ox["slip"]
        x_ox=x.unique() 
        Nx=int(x_ox.shape[0]) # number of elements
    else:
        v = return_dict["v"]
        slip = return_dict["slip"]
        t = return_dict["t"]
        Nx = return_dict["Nx"]

    v=np.array(v)
    slip=np.array(slip)
    t=np.array(t)
    z=np.linspace(-L/2/1e3,L/2/1e3,Nx)
    output_level=3
    z_obs_timing=x_obs
    z_obs_slip=x_obs_slip
    s_thresh=slip_thresh

    y=GenPaleo(Nx,t,v,slip,T_filter,z,z_obs_timing,z_obs_slip, v_thresh,s_thresh,std_dating_noise,Time_slip_paleo,s_thresh_prime,std_slipmeasurment_noise,output_level,random_seed=None)
    np.save("output.npy", y)
    print(f"✅ Saved model output")
#%%
else:
    print("N is not 2^14, so we dont simulate it")


