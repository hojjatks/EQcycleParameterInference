# import libraries
# import cte from upper directory
import multiprocessing
import time
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from cte import omega_known, T_filter,L,Mixing_up_two_close_events
import cte
import numpy as np
sys.path.append('/central/groups/astuart/hkaveh/QDYN/qdyn-read-only/src')  # For pyqdyn
from pyqdyn import qdyn
from ForwardMap import forwardmap,findRes
from GenPaleo3 import GenPaleo, PlotPaleo
import matplotlib.pyplot as plt
from pandas import read_csv 
from cte import terminate_simulation_after_n_hours
from cte import x_obs, x_obs_slip, v_thresh, slip_thresh, std_dating_noise, Time_slip_paleo, s_thresh_prime, std_slipmeasurment_noise
SimTime=terminate_simulation_after_n_hours*3600 # seconds
 
#%%
def run_forwardmap(omega_input, omega_known, return_dict):
    p = forwardmap(omega_input, omega_known, speceified_seed=False)
    return_dict["v"] = p.ox["v"]
    return_dict["slip"] = p.ox["slip"]
    return_dict["t"] = p.ox["t"]
    return_dict["Nx"] = int(p.ox["x"].unique().shape[0])
#%%
def G1(u):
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
    # Run the foward model
    print(omega_input)
    N=findRes(omega_input,omega_known)  # finding the number of elements required to resolve the system
    Toofine=False
    if N>2**13:                         # if the number of elements is too large, we dont run the simulation
        Toofine=True
        v=slip=t=0
        Nx=0
        print("We don't simulate this model because the number of elements is too large")
    else:
         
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
            # saving the output of the simulation in a numpy file in the directory
            # np.savez('/central/groups/astuart/hkaveh/Data/Syntheticpaleoseismic/2DSim_MainSimulation_Tf'+str(cte.T_final)+"omega_unknown"+str(omega_input)+'Experiment1.npz',v=v,theta=theta,tau=tau,slip=slip,t=t,a=a,b=b,dc=dc,sigma=sigma,x_ox=x_ox)

    return np.array(v),np.array(slip),np.array(t),Nx,Toofine
#%%
# def H(Nx,t,v,slip,T_filter,L,v_thresh,slip_thresh,N_x_obs,x_obs,std_dating_noise,seed=None,Plot_Paleo=True):
#     Indicater_filtered_coseismicslip,filtered_T1,mean_intereventtime_for_each_trench,Burstiness_for_each_trench=GenPaleo(Nx,t,v,slip,T_filter,L,v_thresh,slip_thresh,N_x_obs,x_obs,std_dating_noise,seed,plotoutput=False)
#     if Plot_Paleo:
#         PlotPaleo(Indicater_filtered_coseismicslip,filtered_T1,L,'',x_obs)
#     y=np.vstack((mean_intereventtime_for_each_trench/100,Burstiness_for_each_trench)) # the interevent time is per 100 years
#     return y


#%%
def parameter_to_data_map(params,member_path):
    # names = ["a_bar","drs", "x_1","b_bar_2","b_bar_3","b_bar_4","x_2"]
    # names = ["a_bar","drs", "x1","x2","x3","x4","x5"]
    # names = ["x1","x2","x3","x4","x5"]
    # names = ["x2","x3","x4"]
    # names = ["x_2","x_3","x_4","drs","a_bar","x_1","x_5"]
    print("params",params)
    u=np.array([params[0],params[1],params[2],params[3],params[4],params[5]*params[0], params[1]/params[6], params[2]*params[7],params[3]/params[8],params[4]*params[9],params[10],params[11],params[12],params[13],params[14],params[15],params[16]])   # in \R^15)
    # u=[abar1, abar2, abar3, abar4, abar5, bbar1=abar1*x1 (params[0]*params[5]), bbar2= abar2/x2 (params[1]/params[6])], bbar3=abar3*x3 (params[2]*params[7]), bbar4=abar4/x4 (params[3]/params[8]), bbar5=abar5*x5 (params[4]*params[9]), l1, l2]
    # asigma1=u[0]
    # asigma2=u[1]
    # asigma3=u[2]
    # asigma4=u[3]
    # asigma5=u[4]
    # b_VS1sigma=u[5]             # the value of b at the first VS patch
    # b_VW1sigma=u[6]             # the value of b at the first VW patch
    # b_VS2sigma=u[7]             # the value of b at the second VS patch
    # b_VW2sigma=u[8]             # the value of b at the second VW patch
    # b_VS3sigma=u[9]             # the value of b at the third VS patch
    # drs1=u[10]                  # uniform everywhere
    # drs2=u[11]                  # uniform everywhere
    # drs3=u[12]                  # uniform everywhere
    # drs4=u[13]                  # uniform everywhere
    # drs5=u[14]                  # uniform everywhere
    # l1= u[15]
    # l2= u[16]

    v,slip,t,Nx,Toofine=G1(u) # run the forward model
    z=np.linspace(-L/2/1e3,L/2/1e3,Nx)
    output_level=3
    z_obs_timing=x_obs
    z_obs_slip=x_obs_slip
    s_thresh=slip_thresh
    if Toofine==False: 
        y=GenPaleo(Nx,t,v,slip,T_filter,z,z_obs_timing,z_obs_slip, v_thresh,s_thresh,std_dating_noise,Time_slip_paleo,s_thresh_prime,std_slipmeasurment_noise,output_level,random_seed=None)
        Toofine_or_Noevent=Toofine 
    else:
        Toofine_or_Noevent=Toofine
        y=0
    return y,Toofine_or_Noevent
#%%
