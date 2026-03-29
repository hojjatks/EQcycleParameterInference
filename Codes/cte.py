# This code is written to specify some constants.

import numpy as np
# General constants
t_yr = 365.25*24*3600 # s

drs_VS1=8e-3*1
drs_VW1=8e-3*1.5
drs_VS2=8e-3*1.1
drs_VW2=8e-3*1.8
drs_VS3=8e-3*1
 
a_VS1=0.01*1
a_VW1=0.01*1.05
a_VS2=0.01*1.2
a_VW2=0.01*1
a_VS3=0.01*1

b_VS1=0.001
b_VW1=0.014
b_VS2=0.008
b_VW2=0.015
b_VS3=0.001
sigma=50e6 # Pa


a_VS1sigma=a_VS1*sigma
a_VW1sigma=a_VW1*sigma
a_VS2sigma=a_VS2*sigma
a_VW2sigma=a_VW2*sigma
a_VS3sigma=a_VS3*sigma

b_VS1sigma=b_VS1*sigma
# b_VS1sigma_assumed=b_VS1_assumed*sigma
b_VW1sigma=b_VW1*sigma
b_VS2sigma=b_VS2*sigma
b_VW2sigma=b_VW2*sigma
b_VS3sigma=b_VS3*sigma
# b_VS3sigma_assumed=b_VS3_assumed*sigma


omega_true=[a_VS1sigma,a_VW1sigma,a_VS2sigma,a_VW2sigma,a_VS3sigma,b_VS1sigma,b_VW1sigma,b_VS2sigma,b_VW2sigma,b_VS3sigma,drs_VS1,drs_VW1,drs_VS2,drs_VW2,drs_VS3]





# omega_known: # known parameters: t_yr, Nxout, Ntout, T_final, L, L_VS1,L_VW1,L_VS2,L_VW2,L_VS3, BC, W_out, vpl, mu, sigma_normalized,v_ss,mu_ss,v0

# Geometry ----VS1----|----VW1----|----VS2----|----VW2----|----VS3----

L_VS1=  40e3 # m
L_VW1=  72.5e3 # m
L_VS2=  15e3 # m
L_VW2=  72.5e3 # m
L_VS3=  40e3 # m
L= L_VS1+L_VW1+L_VS2+L_VW2+L_VS3 # m
# Loading and BC
BC=1     #   Boundary conditions when MESHDIM=1:
         # 0 = Periodic fault: the fault is infinitely long, but slip is spatially periodic with period L, loaded by steady displacement at distance W from the fault.
         # 1 = Finite fault: the fault is infinitely long, but only a segment of length L is explicitly governed by a friction law. The remainder of the fault has steady slip at a rate V_PL
W_out= 50e3  # Out-of-plane seismogenic width of the fault (m), only if MESHDIM=1 and FINITE=0,  
vpl= 50e-3 # Plate velocity (m/yr)
mu= 3e10 # Shear modulus (Pa)
cs=3.3*1000 # Shear wave velocity (m/s)
poisson_ratio=0.25
sigma_normalized= 10e6 
# frictional
v_ss= 1e-6 # Reference velocity [m/s]
mu_ss= 0.6 # Reference friction coeff

# Simulation constants
 
T_final=5500#10500
Ntout=400
Nxout=4
terminate_simulation_after_n_hours=8#7#5#6
# initial condition
v0=1e-6 # m/s
std_init_theta0=1 # standard deviation for the lognormal distribution for the initial condition of theta0
std_init_v0=v0  # standard deviation for the lognormal distribution for the initial condition of v0
omega_known=[t_yr, Nxout, Ntout, T_final, L, L_VS1,L_VW1,L_VS2,L_VW2,L_VS3, BC, W_out, vpl, mu, sigma_normalized,v_ss,mu_ss,v0, cs,std_init_theta0,poisson_ratio,std_init_v0]
# noise
std_dating_noise=10 # standard deviation for the noise in the dating data (in year)

# postprocess
Longintereventtime=1e4 # if there is not event in the simulation we assume the interevent time is Longintereventtime years
v_thresh=1e-3
slip_thresh=0.8 #m (Coseismic Slip threshold)
T_filter=500  #yr (removing T_filter years from the data before finding the paleoseismic events)
Time_slip_paleo = 5000 # yr (number of years to record paleoseismic data)
s_thresh_prime = 0.8
std_slipmeasurment_noise = 0.4 
Mixing_up_two_close_events=std_dating_noise #  year 
N_x_obs=20 # number of observation points
N_x_obs_slip= 20 # number of observation points for slip
x_obs=np.linspace(-L/2/1e3+L_VS1/1e3-1,L/2/1e3-L_VS3/1e3+1,N_x_obs)
x_obs_slip=np.linspace(-L/2/1e3+L_VS1/1e3-1,L/2/1e3-L_VS3/1e3+1,N_x_obs_slip)