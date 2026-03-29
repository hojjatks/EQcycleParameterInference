import numpy as np
import cte
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
# this code is written to have a the average interevent time as the function.

def find_event_times(v_z, t_z, v_thresh):
    flag=0
    timestarts, timeends,indexstarts, indexends = [], [], [], []
    for i in range(1, len(v_z) - 1):
        if flag==0 and v_z[i] > v_thresh:
            flag=1
            timestarts.append(t_z[i])
            indexstarts.append(i)
        if flag==1 and v_z[i] < v_thresh:
            flag=0
            timeends.append(t_z[i])
            indexends.append(i) 
    if len(timestarts) == len(timeends)+1: # this condition checks if we have terminated the simulation before an event ends
        timestarts = timestarts[:-1]
        indexstarts = indexstarts[:-1]
    return np.array(timestarts), np.array(timeends), np.array(indexstarts), np.array(indexends)
def GenPaleo(Nx,t,v,slip,T_filter,z,z_obs_timing,z_obs_slip, v_thresh,s_thresh,std_dating_noise,Time_slip_paleo,s_thresh_prime,std_slipmeasurment_noise,output_level,Tmax=None,random_seed=None,plot_output=False):
    """
    Generates synthetic paleoseismic observation vectors from simulation data.

    This function simulates observational data derived from earthquake cycles,
    using slip rate and slip histories at selected spatial points on the fault.
    It computes the following statistical summaries:

    - y^I  : Mean interevent time (in 100 years unit) and coefficient of variation (COV)
    - y^II : Mean interevent time, COV, and Pearson correlation coefficient (PCC) of interevent times
    - y^III: Same as y^II, with added average coseismic slip at slip observation points

    Parameters:
    ----------
    Nx : int
        Number of spatial grid points on the fault.
    t : ndarray
        1D array of time values for the simulation.
    v : ndarray
        1D array of slip rates, same shape as `t`.
    slip : ndarray
        1D array of cumulative slip values, same shape as `t`.
    T_filter : float
        Number of years to ignore at the beginning of the simulation (spin-up period).
    z : ndarray
        1D array of fault positions in kilometers.
    z_obs_timing : list or ndarray
        Positions (in km) where event timing is observed.
    z_obs_slip : list or ndarray
        Positions (in km) where coseismic slip is observed.
    v_thresh : float
        Slip rate threshold for detecting events.
    s_thresh : float
        Slip threshold to register a timing event.
    std_dating_noise : float
        Standard deviation (in years) of observational noise in event times.
    Time_slip_paleo : float
        Number of years from the **end of the simulation** during which slip data is used.
    s_thresh_prime : float
        Slip threshold to register a slip observation.
    std_slipmeasurment_noise : float
        Standard deviation (in meters) of observational noise in slip data.
    output_level : int
        1 returns y^I (mean_dt and COV),
        2 returns y^II (adds PCC),
        3 returns y^III (adds slip measurements).
    Tmax : float, optional
        Maximum simulation time to include (in years). If provided, data with
        `t > Tmax` is discarded before computing statistics. Default is None (no cutoff).

    Returns:
    -------
    y_vector : ndarray
        The selected observation vector based on `output_level`.
    """
    if random_seed is not None:
        np.random.seed(random_seed)
    Nt=int(t.shape[0]/Nx) # number of time steps
    t=t.reshape((Nt,Nx))
    t=t[:,0]
    V_ox=v.reshape((Nt,Nx)) 
    slip=slip.reshape((Nt,Nx))
    # Apply T_filter only if t[-1] is greater than T_filter
    if t[-1] > T_filter*cte.t_yr:
        index=np.argmin(np.abs(t-T_filter*cte.t_yr))
        t=t[index:]
        V_ox=V_ox[index:,:]                         # slip rate with the removed spin up time
        slip=slip[index:,:]                         # slip with the removed spin up time
    # Apply Tmax cutoff (remove data after Tmax)
    if Tmax is not None and t[-1] > Tmax*cte.t_yr:
        idx_max = np.argmin(np.abs(t-Tmax*cte.t_yr))
        t = t[:idx_max]
        V_ox = V_ox[:idx_max, :]
        slip = slip[:idx_max, :]
    Z_obs_timing_idx = np.array([np.argmin(np.abs(z - zi)) for zi in z_obs_timing]) # index of the points in which we want to observe the timing of the events
    Z_obs_slip_idx = np.array([np.argmin(np.abs(z - zi)) for zi in z_obs_slip])     # index of the points in which we want to observe the slip of the events
    mean_dt_list = []
    COV_list = []
    PCC_list = []
    # checking_index=0 # I will comment this later, this to check sth in the plot
    # checking_index_2=0
    for z_idx in Z_obs_timing_idx:
        v_z= V_ox[:, z_idx]  # slip rate at the observation points for timing
        t_z= t
        c_z= slip[:, z_idx]  # slip at the observation points for timing
        T_start, T_end, I_start, I_end = find_event_times(v_z, t_z, v_thresh)

        assert len(T_start) == len(T_end), f"Unmatched event start/end at z={z_idx}"
        I= len(T_start)  # number of events at this location
        if I == 0:
            duration = (t[-1] - t[0]) / cte.t_yr
            mean_dt_list.append(duration)
            COV_list.append(1.0)
            PCC_list.append(0.0)
            continue
        S_z= c_z[I_end] - c_z[I_start]  # coseismic slip at the observation points for timing
        mask_z = S_z > s_thresh
        if np.sum(mask_z) < 2:          # if there are less than two events with coseismic slip greater than the threshold, assume a poisson process statistics
            duration = (t[-1] - t[0]) / cte.t_yr
            mean_dt_list.append(duration)
            COV_list.append(1.0)
            PCC_list.append(0.0)
            continue
        T_obs = T_start[mask_z] + np.random.normal(0, std_dating_noise*cte.t_yr, size=np.sum(mask_z))  # add noise to the event times
        T_obs=np.sort(T_obs) # sort the event times
        delta_t = np.diff(T_obs)  # interevent times

        # plt.figure(figsize=(6, 4))
        # plt.plot(delta_t/cte.t_yr, marker='x')
        # plt.axhline(np.mean(delta_t)/cte.t_yr, color='green', linestyle='--', label='Mean observed interevent time')
        # print(z_idx)
        # plt.title(f'interevent time observations at z in index ={checking_index} km')
        # plt.xlabel('Event index')
        # plt.ylabel('interevent time (m)')
        # plt.legend()
        # plt.grid()
        # plt.show()
        # checking_index+=1
        
        if len(delta_t) < 3: # if we have only two interevent times, PCC not defined for this case, we equate it to 1
            duration = (t[-1] - t[0]) / cte.t_yr
            mean_dt_list.append(duration)
            COV_list.append(1.0)
            PCC_list.append(0.0)
            continue
        mean_dt= np.mean(delta_t) / cte.t_yr  # mean interevent time
        std_dt = np.std(delta_t,ddof=1) / cte.t_yr  # standard deviation of interevent times
        COV    = (std_dt / mean_dt)*(1+(1/(4*len(delta_t))))  # coefficient of variation
        tau    =delta_t[:-1]
        tau_plus= delta_t[1:]
        PCC=np.corrcoef(tau, tau_plus)[0, 1]  # Pearson correlation coefficient
        mean_dt_list.append(mean_dt)
        COV_list.append(COV)
        PCC_list.append(PCC)
    mean_S_obs=[]
    T_end_sim = t[-1]
    T_slip_start = T_end_sim - Time_slip_paleo * cte.t_yr # time in which we start to record paleoseismic data for slip

    for z_idx in Z_obs_slip_idx:
        v_z= V_ox[:, z_idx]
        t_z= t
        c_z= slip[:, z_idx]
        T_start, T_end, I_start, I_end = find_event_times(v_z, t_z, v_thresh)
        assert len(T_start) == len(T_end), f"Unmatched event start/end at z={z_idx}"

        if len(T_start) == 0: # if no event happend at this point spitout zero
            mean_S_obs.append(0.0)
            continue
        
        if T_slip_start > t[0]: # note that t[0] is almost zero
            valid = T_start >= T_slip_start
            if np.sum(valid) == 0:
                mean_S_obs.append(0.0)
                continue
            T_start = T_start[valid]
            T_end = T_end[valid]
            I_start = I_start[valid]
            I_end = I_end[valid]

        S_z= c_z[I_end] - c_z[I_start]  # coseismic slip at the observation points for slip
        mask= S_z > s_thresh_prime
        if np.sum(mask) == 0:
            mean_S_obs.append(0.0)
        else:
            S_obs=S_z[mask]+np.random.normal(0, std_slipmeasurment_noise, size=np.sum(mask))  # add noise to the coseismic slip
            mean_S_obs.append(np.mean(S_obs))  # mean coseismic slip at the observation points for slip
        # plt.figure(figsize=(6, 4))
        # plt.plot(S_obs, marker='x')
        # plt.axhline(np.mean(S_obs), color='green', linestyle='--', label='Mean observed slip')
        # plt.title(f'Slip observations at z={checking_index_2:.2f}')
        # plt.xlabel('Event index')
        # plt.ylabel('Slip (m)')
        # plt.legend()
        # plt.grid()
        # plt.show()
        # checking_index_2+=1

    y_I_vector=np.hstack([np.array(mean_dt_list)/100,
                            np.array(COV_list)])
    
    y_II_vector=np.hstack([np.array(mean_dt_list)/100,
                            np.array(COV_list),
                            np.array(PCC_list)])
    
    y_III_vector=np.hstack([np.array(mean_dt_list)/100,
                            np.array(COV_list),
                            np.array(PCC_list),
                            np.array(mean_S_obs)])
    
    if output_level == 1:
        return y_I_vector
    elif output_level == 2:
        return y_II_vector
    elif output_level == 3:
        return y_III_vector
    else:
        raise ValueError("output_level must be 1, 2, or 3")

#%%
def PlotPaleo(paleo_record,T1_paleo,L,string_save,x_obs):
    
    # x_obs=np.linspace(-L/2/1e3+cte.L_VS1/1e3,L/2/1e3-cte.L_VS3/1e3,cte.N_x_obs)
        # Initialize figure with specific size
    fig = plt.figure(figsize=(3.7, 6))

    # Use serif font and set font size for all text in the figure
    plt.rc('font', family='serif')
    plt.rcParams.update({'font.family': 'serif', 'font.size': 10})

    # Add axis to the figure
    ax = fig.add_subplot(1, 1, 1)

    # plot the coseismic slip for each event

    X, Y = np.meshgrid(x_obs, T1_paleo/cte.t_yr)  # Create a grid for positions and event times
    # Flatten the data for plotting
    X_flat = X.flatten()
    Y_flat = Y.flatten()
    print(paleo_record)
    paleo_masked = np.where(paleo_record == 0, np.nan,paleo_record )

    slip_flat = paleo_masked.T.flatten()  # Transpose to match the time-event grid

    # Remove NaN values for plotting
    valid_indices = ~np.isnan(slip_flat)
    print(valid_indices)

    X_flat = X_flat[valid_indices]
    Y_flat = Y_flat[valid_indices]

    # Create the scatter plot
    scatter = ax.scatter(X_flat, Y_flat, c='black', cmap='viridis', s=1)

    ax.set_xlabel('Position along the strike (km)')
    ax.set_xlim(-1.1*L/2/1e3, 1.1*L/2/1e3)  

    ax.axvline(-L/2/1e3, linestyle='dotted', color='black')
    ax.axvline(L/2/1e3, linestyle='dotted', color='black')

    plt.ylabel('Event Time (year)')
    ax.axvline(-L/2/1e3+cte.L_VS1/1e3, linestyle='dotted', color='blue')
    ax.axvline(L/2/1e3-cte.L_VS1/1e3, linestyle='dotted', color='blue')
    ax.axvline(-cte.L_VS2/1e3, linestyle='dotted', color='red')
    ax.axvline(+cte.L_VS2/1e3, linestyle='dotted', color='red')
    #plt.title('A realistic paleoseismic data: Coseismic Slip Distribution (not observing coseismic slip below '+str(Slip_thresh)+' m)')
    plt.savefig(string_save+".png", dpi=300, bbox_inches='tight')


        
    return




def plot_paleo_observations(
    Nx, t, v, slip, T_filter, z,
    z_obs_timing, z_obs_slip,
    v_thresh, s_thresh, std_dating_noise,
    Time_slip_paleo, s_thresh_prime, std_slipmeasurment_noise,
    t_plot_start_yr, t_plot_end_yr,
    Tmax=None, random_seed=0, cmap="viridis", s=18, vmin=None, vmax=None
):

    """
    Make a paleo-style raster plot of 'observed' events:
      - y-axis: time in years (limited to [t_plot_start_yr, t_plot_end_yr])
      - x-axis: fault coordinate centered to [-L/2, L/2] (km)
      - each point = an observed event; color = measured coseismic slip (m)
      - colorbar shows slip (m)

    Inputs mirror GenPaleo where relevant. Units must match my simulation:
      - t in seconds; z in km; slip in meters; v in same units as your v_thresh.

    Notes:
      * I assume timing and slip are observed at the same locations (as you said).
      * I add the same observation noises I use in GenPaleo.
      * I threshold events by v_thresh (to detect), and by s_thresh_prime (to keep for plotting).
      * Time window for plotting is an absolute range in YEARS on the y-axis.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    # --- RNG and shape handling (aligned with GenPaleo) ---
    rng = np.random.default_rng(random_seed)

    total = t.size
    if total % Nx != 0:
        raise ValueError(f"t.size={total} not divisible by Nx={Nx}")
    Nt = total // Nx

    t = t.reshape(Nt, Nx)[:, 0]        # (Nt,)
    V_ox = v.reshape(Nt, Nx)           # (Nt, Nx)
    slip = slip.reshape(Nt, Nx)        # (Nt, Nx)

    # --- spin-up removal (years -> seconds) ---
    if t[-1] > T_filter * cte.t_yr:
        idx = np.searchsorted(t, T_filter * cte.t_yr, side="left")
        t = t[idx:]
        V_ox = V_ox[idx:, :]
        slip = slip[idx:, :]

    # --- Tmax cutoff (keep t <= Tmax) ---
    if Tmax is not None:
        tmax_abs = Tmax * cte.t_yr
        keep = t <= tmax_abs
        if not np.any(keep):
            raise ValueError("Tmax is before first time sample after filtering.")
        t = t[keep]
        V_ox = V_ox[keep, :]
        slip = slip[keep, :]

    # --- map observation locations to nearest grid indices ---
    z_obs_timing = np.atleast_1d(z_obs_timing)
    z_obs_slip = np.atleast_1d(z_obs_slip)
    # you said they are the same, but we'll still compute both
    Z_obs_timing_idx = np.array([np.argmin(np.abs(z - zi)) for zi in z_obs_timing])
    Z_obs_slip_idx   = np.array([np.argmin(np.abs(z - zi)) for zi in z_obs_slip])

    # --- helper: event detection (same as my find_event_times) ---
    def _find_event_times(v_z, t_z, vthr):
        flag = 0
        tstarts, tends, istarts, iends = [], [], [], []
        for i in range(1, len(v_z)):
            if flag == 0 and v_z[i] > vthr:
                flag = 1
                tstarts.append(t_z[i])
                istarts.append(i)
            elif flag == 1 and v_z[i] < vthr:
                flag = 0
                tends.append(t_z[i])
                iends.append(i)
        if len(tstarts) == len(tends) + 1:
            tstarts = tstarts[:-1]
            istarts = istarts[:-1]
        return (np.asarray(tstarts), np.asarray(tends),
                np.asarray(istarts), np.asarray(iends))

    # --- prepare plot data (X positions, Y times, C colors=slip) ---
    # center x-axis to [-L/2, L/2] (km)
    zmin, zmax = float(z.min()), float(z.max())
    x_center = (zmin + zmax) / 2.0
    x_plot_positions_km = z - x_center



        # Build arrays of scatter points
    X_pts, Y_pts_yr, C_slip_m = [], [], []

    # Paleo slip observation window (for slip eligibility, as in GenPaleo)
    T_end_sim = t[-1]
    T_slip_start = T_end_sim - Time_slip_paleo * cte.t_yr

    # absolute y-axis window in years
    ylo_abs_yr = float(t_plot_start_yr)
    yhi_abs_yr = float(t_plot_end_yr)
    if yhi_abs_yr <= ylo_abs_yr:
        raise ValueError("t_plot_end_yr must be greater than t_plot_start_yr")

    # We will "observe" events at the z_obs_slip sites (since timing/slip obs are same)
    for zi in z_obs_slip:
        z_idx = int(np.argmin(np.abs(z - zi)))
        print(z_idx)
        v_z = V_ox[:, z_idx]
        s_z = slip[:, z_idx]

        T_start, T_end, I_start, I_end = _find_event_times(v_z, t, v_thresh)
        if len(T_start) != len(T_end):
            # Just skip this site if something is off
            continue
        if len(T_start) == 0:
            continue

        # Apply slip paleo window (keep events whose START is within last Time_slip_paleo years)
        valid = np.ones_like(T_start, dtype=bool)
        if T_slip_start > t[0]:
            valid &= (T_start >= T_slip_start)
        if not np.any(valid):
            continue

        T_start = T_start[valid]
        T_end   = T_end[valid]
        I_start = I_start[valid]
        I_end   = I_end[valid]

        # Compute coseismic slip for those events
        S_evt = s_z[I_end] - s_z[I_start]  # meters
        keep = S_evt > s_thresh_prime
        if not np.any(keep):
            continue

        T_keep = T_start[keep]
        S_keep = S_evt[keep]

        # Add observation noises:
        # - observed time = start time + dating noise (years -> seconds)
        T_obs = T_keep + rng.normal(0.0, std_dating_noise * cte.t_yr, size=T_keep.size)
        # - measured slip = true slip + measurement noise
        S_obs = S_keep + rng.normal(0.0, std_slipmeasurment_noise, size=S_keep.size)

        # Keep only points inside the requested plotting y-window (in YEARS)
        T_obs_yr = T_obs / cte.t_yr
        mask_window = (T_obs_yr >= ylo_abs_yr) & (T_obs_yr <= yhi_abs_yr)
        if not np.any(mask_window):
            continue

        # Append to global arrays
        X_pts.append(np.full(np.sum(mask_window), x_plot_positions_km[z_idx]))
        Y_pts_yr.append(T_obs_yr[mask_window])
        C_slip_m.append(S_obs[mask_window])
    Xp = np.concatenate(X_pts)
    Yp = np.concatenate(Y_pts_yr)
    Cp = np.concatenate(C_slip_m)

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(10, 6))
    sc = ax.scatter(Xp, Yp, c=Cp, s=s, cmap=cmap, vmin=vmin, vmax=vmax, edgecolors="none")
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Measured coseismic slip (m)")

    ax.set_xlabel("Fault position (km, centered)")
    ax.set_ylabel("Time (years)")
    ax.set_xlim(x_plot_positions_km.min(), x_plot_positions_km.max())
    ax.set_ylim(ylo_abs_yr, yhi_abs_yr)
    ax.set_title("Paleoseismic-style observations: event times colored by slip")

    ax.grid(True, alpha=0.25)


    return 