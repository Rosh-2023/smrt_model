#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jul 30 19:43:06 2026

@author: raza
"""

'''
To have brightness temeprature map for different segments without multiprocessing

-Given porosity
-Given r1, r2 combinations
-Check temeprature profiles path "mheats_file_path"

'''

import itertools
import numpy as np
from scipy.interpolate import griddata
from scipy.interpolate import interp1d
from datetime import datetime, timedelta
from scipy.io import readsav
from smrt import make_snowpack, sensor_list, make_model, make_ice_column
from smrt.permittivity.ice import ice_permittivity_dirty,ice_permittivity_Cuzzi_et_al_1980
from smrt.my_codes.electrical_skin_depth import d_el_bilayer,d_el_bilayer_with_absorption_only,d_el_monolayer,d_el_monolayer_with_absorption_only,d_el_from_formula
from smrt.permittivity.generic_mixing_formula import polder_van_santen,maxwell_garnett,maxwell_garnett_for_spheres
import concurrent.futures
import gc
def find_nearest_index(array, value, verbose=False):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    if verbose:
        print(f"The input value was {value}, but taken value is {array[idx]}.")
    return idx

################------LOCAL-------------#########

#Cassini Data folder
file_path="/Users/raza/Documents/Enceladus/Cassini_data/Mid-Resolution/transfer_8659260_files_4cefc8dc/" #supporting files folder !
#temperature map folder
mheats_file_path='/Users/raza/Documents/Thermal model/Multilayer model-Multiheats/Outputs/4_Monolayer_whole_moon_maps/' #outputs from mheats
#save path
smrt_saving_filepath="/Users/raza/Documents/RT model/SMRT/Outputs/"


########Salman ######
################ ------SERVER meso center (comment first block at top) if not N1118/bb10 -------#########

# #Cassini Data folder
# file_path="/data/sraza/Cassini_data/Mid-Resolution/"
# #temperature map folder
# mheats_file_path='/data/sraza/Thermal_model/Outputs/Enceladus_maps/Monolayer_whole_moon_maps/'



########-------spirit save path------------- #########
#smrt_saving_filepath="/data/sraza/thermal_emission_model_smrt/Outputs/"

#######-------spiritx save path------------- #########
#smrt_saving_filepath="/homedata/sraza/thermal_emission_model_smrt/Outputs/"



############# Lea #######################
################ ------SERVER meso center (uncomment first block at top) if not N1118/bb10 -------#########

# #Cassini Data folder
# file_path="/data/llanoix/Cassini_data/Mid-Resolution/"
# #temperature map folder
# mheats_file_path='/data/llanoix/Thermal_model/Outputs/Enceladus_maps/Monolayer_whole_moon_maps/'



# ########-------spirit save path------------- #########
# smrt_saving_filepath="/data/llanoix/thermal_emission_model_smrt/Outputs/"

# ########-------spiritx save path------------- #########
# #smrt_saving_filepath="/homedata/llanoix/thermal_emission_model_smrt/Outputs/"






################------SERVER calcul 4 -------------#########

# #Cassini Data folder
# file_path="/net/nfs/groupe/dione/Stage_Salman/Cassini_data/Mid-Resolution/"
# #temperature map folder
# mheats_file_path='/net/nfs/groupe/dione/Stage_Salman/mheats_model/outputs/Enceladus/Monolayer_whole_moon_maps/'
# #save path
# smrt_saving_filepath="/net/nfs/groupe/dione/Stage_Salman/smrt_model/smrt_outputs/"


#Mid Resolution segments to run?

obs_ID=["7r"]#,"8r","9r","10u","11u"]





####################### MAIN ################

#Enc_map with LHT shape
map_enc=np.loadtxt(file_path+'enc_map.txt')
map_enc_=map_enc.T
anom_enc=np.empty((181,361))
anom_enc[:-1,0:180]=map_enc_[:,179::-1]
anom_enc[:-1,180:360]=map_enc_[:,180:]
anom_enc[-1,:]=anom_enc[0,:]
anom_enc[:,-1]=anom_enc[:,0] #final map with west logitude

#West logitude as in map
lat_map=np.arange(-90,91,1)
long_map=np.arange(-180,181,1)


#Temperature profiles are saved for different dates and different diurnal time
obs_date_temp_profiles = ["2032 FEB 19 00:31:46.598","2009 AUG 15 00:25:49.135","2011 NOV 06 05:00:28.344",
                             "2017 MAY 15 00:21:24.109","2025 MAY 01 00:30:46.448"]
ind_date_temp_profile=2 # for E16 year

ind_day_temp_profile=19 #40 points in one day







porosity=0.40#From best fit monolayer - cf: LUT 

grain_size=[200e-6,600e-6]

grain_list = list(itertools.product(grain_size, grain_size))
r1_r2_lists=[
    (r1, r2) for r1, r2 in grain_list 
    if r1<r2
]

regolith_thickness=[0.1]

rho_bulk=918 #Kg/m3

#dust fraction
fraction_dust = 0.0# [0.0,0.01,0.02]
eps_dust = 2.03 + 1j*0.022

microstructure_model = 'exponential'

#model = make_model("symsce_torquato21", "dort")
model = make_model("symsce_torquato21", "dort",  rtsolver_options=dict(stream_mode="uniform_air",
                                                                    phase_normalization="auto",#True,#"auto",
                                                                    error_handling="exception",
                                                                    process_coherent_layers=False,
                                                                    #prune_deep_snowpack=True,
                                                                    diagonalization_method="shur_forcedtriu"))


#201*201 Tb map
sz3=201
interv=4
#for different mid-resoltuion observations


obs_segments_list=["7r","8r","9r","10u","11u"]
start_end_time_observation=[[['2011 NOV 06 05:07:31.0743','2011 NOV 06 05:57:12.4184']], #7r
                            [['2011 NOV 06 05:57:13.0844','2011 NOV 06 06:10:24.6896']], #8r
                    [['2011 NOV 06 06:22:33.2918','2011 NOV 06 06:31:45.3623']], #9r
                    [['2011 NOV 06 06:32:51.9619','2011 NOV 06 06:46:33.3879']], #10u 
                    [['2011 NOV 06 06:58:12.5835','2011 NOV 06 07:12:54.5289']]] #11u



delta_time = 5.0 #minutes, to take rotation  into account


start_end_time_T_profiles=['2011 NOV 06 05:00:28.344','2011 NOV 06 05:49:48.391',
                      '2011 NOV 06 06:39:08.438','2011 NOV 06 07:28:28.485'] #from flux file

# Parse to datetime objects
fmt = "%Y %b %d %H:%M:%S.%f"
t_profiles = [datetime.strptime(t, fmt) for t in start_end_time_T_profiles]

# Interpolate timestamps (every 5 min between each consecutive profile)
interp_times = []
for i in range(len(t_profiles)-1):
    t0, t1 = t_profiles[i], t_profiles[i+1]
    dt = (t1 - t0) / 10  # 10 substeps (=> 5 min approx)
    for k in range(10):
        interp_times.append(t0 + k*dt)
# include the very last one
interp_times.append(t_profiles[-1])



for idx_r1_r2 in range(len(r1_r2_lists)): 
    
    r1_r2_both_terrains=r1_r2_lists[idx_r1_r2]
    
    for idx_reg_thick in range(len(regolith_thickness)):
        
        reg_thick=regolith_thickness[idx_reg_thick]
    
    
        for i_obs in range(len(obs_ID)):
            obs_segment=obs_ID[i_obs]
            
            
            
            idx_time_obs_seg=obs_segments_list.index(obs_segment)
            
            file_name_angles='EN016_angles_'+obs_segment+'.sav'
            file_angles=readsav(file_path+file_name_angles)
            
            '''
            Find at 5 minutes of interval the times of observation stamps, 
            -> if last delta t is less than 5 minutes, consider the end time of observation
            -> Calculate how many observation stamps are there ("obs_stamps"), find corresponding indices for third index in inc_arr and make a loop over it
            
            ->  find from nearest time obs and time temp profile to get temp profile
            '''
            
            
            # Observation times
            start_end_time_obs = start_end_time_observation[idx_time_obs_seg]
            obs_intervals = []
            
            for s, e in start_end_time_obs:
                start = datetime.strptime(s, fmt)
                end = datetime.strptime(e, fmt)
                current = start
                while current < end:
                    obs_intervals.append(current)
                    current += timedelta(minutes=5)
                # always include final end time even if less than 5 min apart
                if obs_intervals[-1] != end:
                    obs_intervals.append(end)
            
            #print(f"\nObservation times = {len(obs_intervals)}")
            #print(obs_intervals)
            
            # Match observation times to nearest interpolated temperature profile times
            interp_times_np = np.array(interp_times, dtype='datetime64[ms]')
            obs_times_np = np.array(obs_intervals, dtype='datetime64[ms]')
            
            # Compute closest index for each observation
            indices_temp_profile = [np.argmin(np.abs(interp_times_np - obs_t)) for obs_t in obs_times_np]
        
        
        
            n_frames = len(indices_temp_profile)  # number of desired timestamps
            n_total = file_angles['inc_arr'].shape[2]
            
            indices_rotation = np.linspace(0, n_total - 1, n_frames, dtype=int)
            
        
        
            for i_rotation in range(len(indices_temp_profile)):
                i_rotation_temp_profile=indices_temp_profile[i_rotation]
                i_rotation_enc=indices_rotation[i_rotation]
                
                
            
                angles_theta_inc = (180/np.pi)*file_angles['inc_arr'][:,:,i_rotation_enc]#(180/np.pi)*
                angles_phi = file_angles['theta_arr'][:,:,i_rotation_enc]#
                
                file_name_sat_lat_lon='EN016latlon2sat_'+obs_segment+'_2019.sav'
                file_sat_lat_lon=readsav(file_path+file_name_sat_lat_lon)
            
                
                x2=file_sat_lat_lon['satlon'][:,:,i_rotation_enc] 
                y2=file_sat_lat_lon['satlat'][:,:,i_rotation_enc]
            
            
                
                
                ### T(z) map ########
                
                
                mheats_file_name='Enceladus_monolayer_p_'+str(int(100*porosity))+'_endo_flux0_Shoshany.npz'
            
                with np.load(mheats_file_path + mheats_file_name) as mheats_file:
                    # Extract only what you need
                    depth_monolayer = mheats_file['depth'].copy()
                    temp_monolayer_obs = mheats_file['temps_matrix'][:, :, ind_date_temp_profile, 
                                                                     ind_day_temp_profile:ind_day_temp_profile+4, :].copy()
                    Longs = mheats_file['Longs'].copy()
                    Lats = mheats_file['Lats'].copy()
                    diurnal_skin_depth = mheats_file['diurnal_skin_depth']
                    seasonal_skin_depth = mheats_file['seasonal_skin_depth']
                # File is automatically closed, memory freed
                
                X_Temp_map, Y_Temp_map = np.meshgrid(Longs, Lats)
                del Longs, Lats  # Free after use
                
                
                #converting T(z) to rectangular coordinates
        
                '''
                
                use grid data to interpolate the temperature profile from CA time to end of 11u time - 5 minutes step (31 profiles)
                
                -> which one to take or corresponding stamp - find from nearest time obs and time temp profile
                
                temp_monolayer_at_CA=temp_monolayer[:,:,2,19:23,:] -> interpolate 19-23 into 31 profiles
                
                '''
                
                
                # boundaries
                idx_dsd = find_nearest_index(depth_monolayer, diurnal_skin_depth)
                idx_5ssd = find_nearest_index(depth_monolayer, 5 * seasonal_skin_depth)
                idx_max = len(depth_monolayer) - 1
                
                # non-overlapping index lists
                indices_1 = np.linspace(0, idx_dsd, 2, dtype=int)
                indices_2 = np.linspace(idx_dsd + 1, idx_5ssd, 8, dtype=int)
                indices_3 = np.linspace(idx_5ssd + 1, idx_max, 2, dtype=int)
                
                # all indices
                indices_list = np.concatenate([indices_1, indices_2, indices_3])
                
                idx_reg_thick=find_nearest_index(depth_monolayer, reg_thick)
                
                # Add if not already present
                if idx_reg_thick not in indices_list:
                    indices_list = np.sort(np.append(indices_list, idx_reg_thick))
                            
                            
                del idx_dsd, idx_5ssd, idx_max, indices_1, indices_2, indices_3
                
                
                
                t_original = np.arange(4)                     
                t_new = np.linspace(0, 3, 31)                 
                
                # Interpolate along the "time" axis (axis=2)
                interp_func = interp1d(t_original, temp_monolayer_obs, kind='quadratic', axis=2)
                
                del temp_monolayer_obs
                
                # Get interpolated temperature profiles
                temp_monolayer_interp = interp_func(t_new)  # temperature profiles at 5 minutes interval
                        
                    
                    
                #select temp corresponding to one obs time\
                     
                temp_monolayer=temp_monolayer_interp[:,:,i_rotation_temp_profile,:]
                     
                # Monolayer data interpolation
                T_rect_mono = np.zeros((sz3, sz3,len(depth_monolayer)))
                flat_temp_monolayer = temp_monolayer.reshape(-1, temp_monolayer.shape[-1])
                
                del temp_monolayer
                
                T_interpolated = griddata((X_Temp_map.flatten(), Y_Temp_map.flatten()), flat_temp_monolayer, (x2, y2), method='linear', fill_value=-99)
                
                del flat_temp_monolayer
                
                T_interpolated = T_interpolated.reshape(sz3, sz3, len(depth_monolayer))
                
                T_rect_mono[:, :, :] = T_interpolated
                
                del T_interpolated
                
                
                gc.collect()
                
                
                
                '''
                Add dust fraction loop, rho?
                '''
        
                
               #Calculating brightness temperature with SMRT model
                Tb = np.zeros((sz3//interv+1, sz3//interv+1)) 
                Sigma0 = np.zeros((4,sz3//interv+1, sz3//interv+1)) 
                Tb_components = np.zeros((2,sz3//interv+1, sz3//interv+1))
                counter = 0
                
                for x in range(0, sz3-1, interv): 
                    for y in range(0, sz3-1, interv):
                        counter += 1
                        
                        print("Advancement : ",round(counter/100,interv),"%")
    
                        incs = angles_theta_inc[x,y] 
                        print('Incidnce angle',incs)
                        
                        frequency_cassini = 13.78e9
                        cassini_radar = sensor_list.cassini_radar(frequency_cassini,theta=incs) 
                        
                        #, polarization=['V','H']
                        cassini_radiom = sensor_list.passive(frequency_cassini, incs)
                        
                        if T_rect_mono[x, y,0] > -98:
                            
                            rho=rho_bulk*(1-porosity)
                            T_phys = T_rect_mono[x, y,indices_list]
                            depth = depth_monolayer[indices_list]
                            
                            #extrapolation
                            depth_ext = np.append(depth, 5000.0)
                            Tphy_ext  = np.append(T_phys, T_phys[-1])
                            
                            rad1=r1_r2_both_terrains[0]
                            rad2=r1_r2_both_terrains[1]
                            
                            # Grain-radius profile
                            rad = np.empty_like(depth_ext, dtype=float)
                            
                            # Interface index
                            idx_interface = find_nearest_index(depth_ext, reg_thick)#np.searchsorted(depth_ext, reg_thick, side='right')
                            
                            # Top layer: r1
                            rad[:idx_interface+1] = rad1
                            
                            # Bottom layer: r2
                            rad[idx_interface+1:] = rad2
                                                    
                            #find index of reg_thick at depth_ext and upto index rad1 and then rad2
                            
                            
                            corr_length = 4* (1-rho/ rho_bulk) / (3 / rad) #picard 2021
                            Layer = make_snowpack(thickness=np.diff(depth_ext),
                                                microstructure_model='exponential',
                                                temperature=(Tphy_ext[:-1] + Tphy_ext[1:]) / 2,
                                                
                                                corr_length=corr_length[1:],
                                                density=rho, 
                                                fraction_dust = fraction_dust,
                                                dust_permittivity = eps_dust,
                                                ice_permittivity_model = ice_permittivity_Cuzzi_et_al_1980,#ice_permittivity_dirty,
                                                
                                                interface=None) 
                        
                            medium = Layer  
    
    
                           
    
    
                            result_radar = model.run(cassini_radar, medium, parallel_computation=False)
                            result_radio=model.run(cassini_radiom, medium, parallel_computation=False)
            
                            print("Tb :", result_radio.TbV(), result_radio.TbH())
                            print("sigmaVV : ",np.asarray(result_radar.sigma())[0,0])
                            
                            
                            Sigma0[:,x // interv, y // interv] = np.asarray(result_radar.sigma())[0,0] ,np.asarray(result_radar.sigma())[0,1],np.asarray(result_radar.sigma())[1,0],np.asarray(result_radar.sigma())[1,1]
    
                            #Tb(θ)=TbV(θ)cos^2(φ)+TbHsin^2(φ)
                            Tb_vertical=result_radio.TbV()*(np.cos(angles_phi[x,y]))**2
                            Tb_horizontal=result_radio.TbH()*(np.sin(angles_phi[x,y]))**2
                            Tb[x // interv, y // interv]=Tb_vertical+Tb_horizontal
                            if np.isnan(angles_phi[x,y]):
                                Tb[x // interv, y // interv]=(result_radio.TbV()+result_radio.TbH())/ 2
                                
                            Tb_components[0,x // interv, y // interv]=result_radio.TbV()
                            Tb_components[1,x // interv, y // interv]=result_radio.TbH()
                            print("Tb with phi:",Tb[x // interv, y // interv])
                data={"grain_size_r1_r2":r1_r2_both_terrains,
                      "poro":porosity,
                      "reg_thick":reg_thick,
                      
                      "fraction_dust":fraction_dust,     
                     
                      "Tb":Tb,
                      "Tb_components":Tb_components,
                      "Sigma0":Sigma0}
    
                filename='SMRT_output_Enceladus_mid_resolution_'+obs_segment+'_'+str(i_rotation_enc)+'_test_interv4_poro'+str(int(porosity*100))+'_d'+str(int(1e2*reg_thick))+'_r1'+str(int(1e6*rad1))+'_r2'+str(int(1e6*rad2))+'.npz'#_fixed_top_layer_thickness
                np.savez(smrt_saving_filepath+filename, **data)
                print('File saved')
                
                #Free arrays after saving
                del Tb, Sigma0, Tb_components, data
                
            # After grain_size loop, free temperature arrays
            del T_rect_mono
            del angles_theta_inc, angles_phi, x2, y2
           
            gc.collect()


#15.814258815116254 8.448061614943281 - d = 0.1m            
#16.586480947755415 8.856407631209958 - d = 1m
#20.866858646077656 11.231673273533138 - d = 10m                                     
#15.68046829477504 8.377403834732355  - d = 30m
#15.7296015972031 8.403767495808248 - d = 100m

# SMRT check : Incience angle, theoritical case 
#checks - first block, cpu required, cases    