# If you want to learn parameters using this model you need to modify this function.
# also, if you want to solve the probelem iteratively you need to make the computations as low as possible in this code
import sys
from pyqdyn import qdyn
import numpy as np
import matplotlib.pyplot as plt
sys.path.append('/central/groups/astuart/hkaveh/QDYN/qdyn-read-only/src')  # For pyqdyn



def findRes(omega_unknown,omega_known):
    a_VS1sigma=omega_unknown[0]
    a_VW1sigma=omega_unknown[1]
    a_VS2sigma=omega_unknown[2]
    a_VW2sigma=omega_unknown[3]
    a_VS3sigma=omega_unknown[4]
    
    b_VS1sigma=omega_unknown[5]
    b_VW1sigma=omega_unknown[6]
    b_VS2sigma=omega_unknown[7]
    b_VW2sigma=omega_unknown[8]
    b_VS3sigma=omega_unknown[9]
    
    drs_VS1=omega_unknown[10]
    drs_VW1=omega_unknown[11]
    drs_VS2=omega_unknown[12]
    drs_VW2=omega_unknown[13]
    drs_VS3=omega_unknown[14]
    # no need to load the l1 and l2 in here.
    
    # known parameters:
    # omega_known=[t_yr, Nxout, Ntout, T_final, L, L_VS1,L_VW1,L_VS2,L_VW2,L_VS3, BC, W_out, vpl, mu, sigma_normalized,v_ss,mu_ss,v0, cs,std_initi_theta0,poisson_ratio]

    t_yr=omega_known[0]
    Nxout=omega_known[1]
    Ntout=omega_known[2]
    T_final=omega_known[3]
    L=omega_known[4]
    L_VS1=omega_known[5]
    L_VW1=omega_known[6]
    L_VS2=omega_known[7]
    L_VW2=omega_known[8]
    L_VS3=omega_known[9]
    BC=omega_known[10]
    W_out=omega_known[11]
    vpl=omega_known[12]
    mu=omega_known[13]
    sigma_normalized=omega_known[14] # this is something that I take constant for all simulations, becasue the governing equations are functions of a*sigma and not a and sigma seperately. So here a*sigma_normal=a_input*sigma_input or a=a_input*sigma_input/sigma_normal
    v_ss=omega_known[15]
    mu_ss=omega_known[16]
    v0=omega_known[17]
    cs=omega_known[18]
    std_init_theta0=omega_known[19]
    poissons_ratio=omega_known[20]
    std_init_v0=omega_known[21]
    
    p = qdyn()
    resolution = 15              # Mesh resolution / process zone width
    set_dict = p.set_dict
    set_dict["MESHDIM"] = 1        # Simulation dimensionality (1D fault in 2D medium)
    #   Boundary conditions when MESHDIM=1:
    # 0 = Periodic fault: the fault is infinitely long, but slip is spatially periodic with period L, loaded by steady displacement at distance W from the fault.
    set_dict["FINITE"] = BC         # Periodic fault
    set_dict["W"] = W_out  # Out-of-plane seismogenic width of the fault (m), only if MESHDIM=1 and FINITE=0,
    set_dict["TMAX"] = T_final*t_yr     # Maximum simulation time [s]
    set_dict["NTOUT"] = Ntout        # Save output every N steps
    set_dict["NXOUT"] = Nxout          # Snapshot resolution (every N elements)
    set_dict["L"] = L
    set_dict["V_PL"] = vpl/t_yr  # Plate velocity
    set_dict["VS"] = cs          # Shear wave speed
    #set_dict["MU"] = mu/(1-poissons_ratio)          # Shear modulus/(1-poison ratio) for in plane problem
    set_dict["MU"] = mu
    set_dict["SIGMA"] = sigma_normalized       # Effective normal stress [Pa]    
    
    # Setting some (default) RSF parameter values: these parameters will be overwritten later.
    # set_dict["SET_DICT_RSF"]["A"] = a_VS1sigma/sigma_normalized          # Direct effect (IMPORTANT: will not be overwritten later)
    # set_dict["SET_DICT_RSF"]["B"] = b_VS1sigma/sigma_normalized          # Evolution effect (IMPORTANT: will be overwritten later)
    # set_dict["SET_DICT_RSF"]["DC"] = drs_VS1                             # Characteristic slip distance
    set_dict["SET_DICT_RSF"]["V_SS"] = v_ss         # Reference velocity [m/s]
    set_dict["SET_DICT_RSF"]["MU_SS"] = mu_ss         # Reference friction coeff [m/s]
    
    # set_dict["SET_DICT_RSF"]["TH_0"] = set_dict["SET_DICT_RSF"]["DC"] / set_dict["V_PL"]    # Initial state [s] (will be overwritten later)
    
    set_dict["SET_DICT_RSF"]["V_0"] = v0 
     # Compute relevant length scales:
     # Process zone width [m]
    drs_vector=np.array([drs_VS1,drs_VW1,drs_VS2,drs_VW2,drs_VS3])
    bsigma_vector=np.array([b_VS1sigma,b_VW1sigma,b_VS2sigma,b_VW2sigma,b_VS3sigma])
    asigma_vector=np.array([a_VS1sigma,a_VW1sigma,a_VS2sigma,a_VW2sigma,a_VS3sigma])
    # h_ra=np.min((2*set_dict["MU"]*drs_vector*bsigma_vector)/(np.pi*(bsigma_vector-asigma_vector)**2))
    # find the indexes that have asigma<bsigma
    VWs=np.where(asigma_vector<bsigma_vector)
    if VWs[0].size==0:
        N=16
    else:
        h_ra=np.min((2*set_dict["MU"]*drs_vector[VWs]*bsigma_vector[VWs])/(np.pi*(bsigma_vector[VWs]-asigma_vector[VWs])**2)) # this is the minimum of h_ra for those indexes that asigma<bsigma
        print("asigma_vector is:", asigma_vector)
        print("bsigma_vector is:", bsigma_vector)
        print("the indexes are:", VWs)
        
        # find minimum of drs/bsigma for those indexes
        # check if we dont have any asigma<bsigma then we chose Lb=L/5
        
        if VWs[0].size==0:
            Lb=L/5
        else:
            Lb = set_dict["MU"] * np.min(drs_vector[VWs]/bsigma_vector[VWs])
        print("Lb is:", Lb)
        print("h_ra is:", h_ra)
        
        set_dict["ACC"] = 1e-7         # Solver accuracy
        set_dict["SOLVER"] = 2         # Solver type (Runge-Kutta)
        N = int(np.power(2, np.ceil(np.log2(resolution * L / h_ra))))
        print("resolution is "+ str(resolution))
        print("(log2(resolution * L / h_ra) is "+str(np.log2(resolution * L / h_ra)))
    if N<16:
        N=16
    print("N is "+str(N))
    return N
    
    
    
    
def forwardmap(omega_unknown,omega_known,speceified_seed=False):
    # unknown parameters:
    # omega_true=[a_VS1sigma,a_VW1sigma,a_VS2sigma,a_VW2sigma,a_VS3sigma,b_VS1sigma,b_VW1sigma,b_VS2sigma,b_VW2sigma,b_VS3sigma,drs_VS1,drs_VW1,drs_VS2,drs_VW2,drs_VS3]
    if speceified_seed==True:
        np.random.seed(0) # The randomness goes to the initial condition
    a_VS1sigma=omega_unknown[0]
    a_VW1sigma=omega_unknown[1]
    a_VS2sigma=omega_unknown[2]
    a_VW2sigma=omega_unknown[3]
    a_VS3sigma=omega_unknown[4]
    
    b_VS1sigma=omega_unknown[5]
    b_VW1sigma=omega_unknown[6]
    b_VS2sigma=omega_unknown[7]
    b_VW2sigma=omega_unknown[8]
    b_VS3sigma=omega_unknown[9]
    
    drs_VS1=omega_unknown[10]
    drs_VW1=omega_unknown[11]
    drs_VS2=omega_unknown[12]
    drs_VW2=omega_unknown[13]
    drs_VS3=omega_unknown[14]
    l1=omega_unknown[15] # length parameter to learn the location where the VS segment starts
    l2=omega_unknown[16] # length parameter to learn the location where the VS segment stops.
     
    # known parameters:
    # omega_known=[t_yr, Nxout, Ntout, T_final, L, L_VS1,L_VW1,L_VS2,L_VW2,L_VS3, BC, W_out, vpl, mu, sigma_normalized,v_ss,mu_ss,v0, cs,std_initi_theta0,poisson_ratio]

    t_yr=omega_known[0]
    Nxout=omega_known[1]
    Ntout=omega_known[2]
    T_final=omega_known[3]
    L=omega_known[4]
    L_VS1=omega_known[5]
    L_VW1=omega_known[6]
    L_VS2=omega_known[7]
    L_VW2=omega_known[8]
    L_VS3=omega_known[9]
    BC=omega_known[10]
    W_out=omega_known[11]
    vpl=omega_known[12]
    mu=omega_known[13]
    sigma_normalized=omega_known[14] # this is something that I take constant for all simulations, becasue the governing equations are functions of a*sigma and not a and sigma seperately. So here a*sigma_normal=a_input*sigma_input or a=a_input*sigma_input/sigma_normal
    v_ss=omega_known[15]
    mu_ss=omega_known[16]
    v0=omega_known[17]
    cs=omega_known[18]
    std_init_theta0=omega_known[19]
    poissons_ratio=omega_known[20]
    std_init_v0=omega_known[21]
     
    p = qdyn()
    resolution = 15 #15              # Mesh resolution / process zone width
    set_dict = p.set_dict
    set_dict["MESHDIM"] = 1        # Simulation dimensionality (1D fault in 2D medium)
    #   Boundary conditions when MESHDIM=1:
    # 0 = Periodic fault: the fault is infinitely long, but slip is spatially periodic with period L, loaded by steady displacement at distance W from the fault.
    set_dict["FINITE"] = BC         # Periodic fault
    set_dict["W"] = W_out  # Out-of-plane seismogenic width of the fault (m), only if MESHDIM=1 and FINITE=0,
    set_dict["TMAX"] = T_final*t_yr     # Maximum simulation time [s]
    set_dict["NTOUT"] = Ntout        # Save output every N steps
    set_dict["NXOUT"] = Nxout          # Snapshot resolution (every N elements)
    set_dict["L"] = L
    set_dict["V_PL"] = vpl/t_yr  # Plate velocity
    set_dict["VS"] = cs          # Shear wave speed
    #set_dict["MU"] = mu/(1-poissons_ratio)          # Shear modulus/(1-poison ratio) for in plane problem
    set_dict["MU"] = mu
    set_dict["SIGMA"] = sigma_normalized       # Effective normal stress [Pa]    
    
    # Setting some (default) RSF parameter values: these parameters will be overwritten later.
    # set_dict["SET_DICT_RSF"]["A"] = a_VS1sigma/sigma_normalized          # Direct effect (IMPORTANT: will not be overwritten later)
    # set_dict["SET_DICT_RSF"]["B"] = b_VS1sigma/sigma_normalized          # Evolution effect (IMPORTANT: will be overwritten later)
    # set_dict["SET_DICT_RSF"]["DC"] = drs_VS1                             # Characteristic slip distance
    set_dict["SET_DICT_RSF"]["V_SS"] = v_ss         # Reference velocity [m/s]
    set_dict["SET_DICT_RSF"]["MU_SS"] = mu_ss         # Reference friction coeff [m/s]
    
    # set_dict["SET_DICT_RSF"]["TH_0"] = set_dict["SET_DICT_RSF"]["DC"] / set_dict["V_PL"]    # Initial state [s] (will be overwritten later)
    
    set_dict["SET_DICT_RSF"]["V_0"] = v0 
     # Compute relevant length scales:
     # Process zone width [m]
    drs_vector=np.array([drs_VS1,drs_VW1,drs_VS2,drs_VW2,drs_VS3])
    bsigma_vector=np.array([b_VS1sigma,b_VW1sigma,b_VS2sigma,b_VW2sigma,b_VS3sigma])
    asigma_vector=np.array([a_VS1sigma,a_VW1sigma,a_VS2sigma,a_VW2sigma,a_VS3sigma])
    # h_ra=np.min((2*set_dict["MU"]*drs_vector*bsigma_vector)/(np.pi*(bsigma_vector-asigma_vector)**2))
    # find the indexes that have asigma<bsigma
    VWs=np.where(asigma_vector<bsigma_vector)
    if VWs[0].size==0:
        N=16
    else:
        h_ra=np.min((2*set_dict["MU"]*drs_vector[VWs]*bsigma_vector[VWs])/(np.pi*(bsigma_vector[VWs]-asigma_vector[VWs])**2)) # this is the minimum of h_ra for those indexes that asigma<bsigma
        print("asigma_vector is:", asigma_vector)
        print("bsigma_vector is:", bsigma_vector)
        print("the indexes are:", VWs)
        
        # find minimum of drs/bsigma for those indexes
        # check if we dont have any asigma<bsigma then we chose Lb=L/5
        
        if VWs[0].size==0:
            Lb=L/5
        else:
            Lb = set_dict["MU"] * np.min(drs_vector[VWs]/bsigma_vector[VWs])
        print("Lb is:", Lb)
        print("h_ra is:", h_ra)
        
        set_dict["ACC"] = 1e-7         # Solver accuracy
        set_dict["SOLVER"] = 2         # Solver type (Runge-Kutta)
        N = int(np.power(2, np.ceil(np.log2(resolution * L / h_ra))))
        print("resolution is " + str(resolution))
        print("(log2(resolution * L / h_ra) is "+str(np.log2(resolution * L / h_ra)))
    if N<16:
        N=16
    print("N is "+str(N))
    
    # Spatial coordinate for mesh
    x = np.linspace(0, L, N, dtype=float)
     # Set mesh size and fault length
    set_dict["N"] = N
    set_dict["L"] = L
     # Set time series output node to the middle of the fault
    set_dict["IC"] = N // 2
    """ Step 2: Set (default) parameter values and generate mesh """
    p.settings(set_dict)
    p.render_mesh()
    a_list=[]
    b_list=[]
    drs_list=[]
    theta_list=[]
    v0_list=[]
    ###                     ----VS1----|----VW1----|----VS2----|----VW2----|----VS3----
    
    for i in range(x.size):
        if x[i]<L_VS1:
            a_list.append(a_VS1sigma/sigma_normalized)
            b_list.append(b_VS1sigma/sigma_normalized) 
            drs_list.append(drs_VS1)
            theta_list.append((drs_VS1/v0)+np.random.lognormal(mean=0, sigma=std_init_theta0))
            v0_list.append(v0+np.random.lognormal(mean=np.log(std_init_v0)))
        elif x[i]<L/2-l1: # location where the VS2 starts
            a_list.append(a_VW1sigma/sigma_normalized)
            b_list.append(b_VW1sigma/sigma_normalized)
            drs_list.append(drs_VW1)
            theta_list.append((drs_VW1/v0)+np.random.lognormal(mean=0, sigma=std_init_theta0))
            v0_list.append(v0+np.random.lognormal(mean=np.log(std_init_v0)))
        elif x[i]<L/2+l2: # location where the VS2 ends
            a_list.append(a_VS2sigma/sigma_normalized)
            b_list.append(b_VS2sigma/sigma_normalized)
            drs_list.append(drs_VS2)
            theta_list.append((drs_VS2/v0)+np.random.lognormal(mean=0, sigma=std_init_theta0))
            v0_list.append(v0+np.random.lognormal(mean=np.log(std_init_v0)))
        elif x[i]<L-L_VS3: # location where the VW2 ends
            a_list.append(a_VW2sigma/sigma_normalized)
            b_list.append(b_VW2sigma/sigma_normalized)
            drs_list.append(drs_VW2)
            theta_list.append((drs_VW2/v0)+np.random.lognormal(mean=0, sigma=std_init_theta0))
            v0_list.append(v0+np.random.lognormal(mean=np.log(std_init_v0)))
        else:
            a_list.append(a_VS3sigma/sigma_normalized)
            b_list.append(b_VS3sigma/sigma_normalized)
            drs_list.append(drs_VS3)
            theta_list.append((drs_VS3/v0)+np.random.lognormal(mean=0, sigma=std_init_theta0))
            v0_list.append(v0+np.random.lognormal(mean=np.log(std_init_v0)))


    p.mesh_dict["A"] = a_list
    p.mesh_dict["B"] = b_list
    p.mesh_dict["DC"]= drs_list
    p.mesh_dict["TH_0"] = theta_list # for the initial conditin we have used v0 plus noise for slip rate and drs/v0 plus a random lognormal distribution for theta0.
    p.mesh_dict["V_0"] = v0_list
    p.write_input()
    p.run()
    p.read_output()
    return p