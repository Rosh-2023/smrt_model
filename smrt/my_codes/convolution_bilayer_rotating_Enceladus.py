#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 25 20:19:39 2026

@author: raza
"""
import numpy as np
from scipy.io import readsav
from scipy.interpolate import RectBivariateSpline, interp2d
from scipy.ndimage import rotate
from scipy.interpolate import interp1d, griddata,RegularGridInterpolator

import matplotlib.pyplot as plt

from matplotlib.legend import Legend
import matplotlib.cm as cm

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from datetime import datetime, timedelta
from bisect import bisect_left
import itertools
import matplotlib.colors as colors
import rasterio
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import os
import matplotlib.image as mpimg
from matplotlib.colors import LogNorm
import matplotlib.ticker as ticker

porosity=0.40#From best fit monolayer - cf: LUT 


########### Here only for one param combination. To do for whole parameters sets put all the values of grain sizes and thickness####

grain_size1=[100e-6]#,300e-6,400e-6,500e-6,600e-6,700e-6
grain_size2=[600e-6]


grain_list = list(itertools.product(grain_size1, grain_size2))
r1_r2_lists=[
    (r1, r2) for r1, r2 in grain_list 
    if r1<r2
]


#regolith_thickness=[0.1,1.0,5.0,10.0,15.0,20.0,30.0,50.0]#100,500

regolith_thickness_LHT=[0.1]

regolith_thickness_THT=[50.0]#0.1,1.0,5.0,10.0,15.0,20.0,30.0,50.0,100,500


d_LHT_THT_list=list(itertools.product(regolith_thickness_LHT,regolith_thickness_THT))

d_LHT_THT=[
    (d_LHT, d_THT) for d_LHT, d_THT in d_LHT_THT_list 
    #if d_LHT<d_THT
]


####### Currently for 7r i.e ID 6 and ind_obs=0#############
ID=[6,7,8,9,10]
Obs_ID=["7r","8r","9r","10u","11u"]
color_list=['r','g','c','b','m']

ind_obs=0
indices_rotation=[[0,23,47,71,95,119,142,166,190,214,238],[0,20,40,60],[0,21,43],[0,16,32,48],[0,16,32,48]]


####---------LOCAL : in supporting_files--------####


##To be changed ####
file_path="/Users/raza/Documents/Enceladus/Cassini_data/Mid-Resolution/transfer_8659260_files_4cefc8dc/"

###Location of Tb maps folders: To be changed 
smrt_saving_filepath="/Users/raza/Documents/RT model/SMRT/Outputs/bilayer_p1_p2_same_40_r1_r2_combinations_different_d/"

EN016_stds=readsav(file_path+'EN016_stds.sav')

EN016_spice_time=readsav(file_path+'EN016_data_spice_time3_fix.sav')

radiation_pattern_ff=file_path+'Beam3_C27_2007.ff'
#by order first xp, yp, beam, don't count first value 

# Read all data as a flat array of floats
with open(radiation_pattern_ff, "r") as f:
    data = np.array(list(map(float, f.read().split())))  # Convert to float array

# Extract values based on the given structure
N = int(data[0])  # First value is N

X = data[1:402]  # Next 401 values are X
Y = data[402:803]  # Next 401 values are Y

radiation_pattern = data[803:803 + (401 * 401)]  # Next 401x401 values are the radiation pattern
radiation_pattern = radiation_pattern.reshape((401, 401))  # Reshape into 2D grid

extra_values = data[803 + (401 * 401):]  # Store any remaining values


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

#Disk view o Enceladus for particular obs type with anamolous LHT shape
X_map,Y_map=np.meshgrid(long_map, lat_map)




#201*201 Tb map
sz3=201
interv=4




file_name_sat_lat_lon='EN016latlon2sat_'+Obs_ID[ind_obs]+'_2019.sav'
file_sat_lat_lon=readsav(file_path+file_name_sat_lat_lon)

file_name_angles='EN016_angles_'+Obs_ID[ind_obs]+'.sav'
file_angles=readsav(file_path+file_name_angles)
            




fmt = "%Y %b %d %H:%M:%S.%f"

start_end_time_observation=[[['2011 NOV 06 05:07:31.0743','2011 NOV 06 05:57:12.4184']], #7r
                            [['2011 NOV 06 05:57:13.0844','2011 NOV 06 06:10:24.6896']], #8r
                    [['2011 NOV 06 06:22:33.2918','2011 NOV 06 06:31:45.3623']], #9r
                    [['2011 NOV 06 06:32:51.9619','2011 NOV 06 06:46:33.3879']], #10u 
                    [['2011 NOV 06 06:58:12.5835','2011 NOV 06 07:12:54.5289']]] #11u
# Observation times
start_end_time_obs = start_end_time_observation[ind_obs]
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


indices0=EN016_spice_time['i0i'][ID[ind_obs]]
indices1=EN016_spice_time['i1i'][ID[ind_obs]]


# Slice the relevant portion of the full time array
ref_time_strings = EN016_spice_time['tab_time_cal'][indices0 : indices1]

# Convert all reference strings to datetime objects
ref_times = [datetime.strptime(ts.decode(), fmt) for ts in ref_time_strings]

# For each target time, find the nearest reference time index
# ----------------------------------------------------------------------
def find_nearest_indices(targets, references):
    indices = []
    for t in targets:
        pos = bisect_left(references, t)
        # Edge cases: beginning or end of the list
        if pos == 0:
            indices.append(0)
        elif pos == len(references):
            indices.append(len(references) - 1)
        else:
            left = references[pos - 1]
            right = references[pos]
            # Choose the closer one
            if t - left <= right - t:
                indices.append(pos - 1)
            else:
                indices.append(pos)
    return indices

# Local indices inside the sliced reference array
local_indices = find_nearest_indices(obs_intervals, ref_times)

# Global indices (positions in the full EN016_spice_time['tab_time_cal'])
global_indices = [idx + indices0 for idx in local_indices] #Not needed !

n = indices1-indices0  # Number of points




# Original data
a, b = np.linspace(-2, 2, 51), np.linspace(-2, 2, 51)
a_mesh, b_mesh = np.meshgrid(b, a)

# New grid (321x321)
a_new, b_new = np.linspace(-2, 2, 201), np.linspace(-2, 2, 201)
a_new_mesh, b_new_mesh = np.meshgrid(b_new, a_new)
off_limb_size=321 

scale = EN016_spice_time['scale_sub_sc'][indices0:indices1] 
x_satelite = EN016_spice_time['xt_spice'][indices0:indices1] #satellite x, with observation burst ID (time)
y_satelite = EN016_spice_time['yt_spice'][indices0:indices1] #satellite y, with observation burst ID (time)

#nu=conv['nu'][indices0:indices1] # ATTENTION ----- antenna filling factor, not to be used in convolution

pol=EN016_spice_time['pol_north_x'][indices0:indices1] 
# Input beam
Xp = np.arange(401) / 100.0 - 2.0 #beam pattern x, antenna pattern The limits of x and y are ±2°, since this is the extent of the beam map pattern.
Yp = np.arange(401) / 100.0 - 2.0 #beam pattern y
Tcmb = 2.725  # Cosmic background temperature
# create full 2D beam coordinates
Xp_grid, Yp_grid = np.meshgrid(Xp, Yp)   # shape (401, 401)

# Normalize beam pattern
beam=radiation_pattern
Norm = 1.0 / np.sum(beam)



##### 
'''

To generate whole redcued chi2 map for all params combination after convolution
'''
####
chi2_matrix=np.zeros((len(r1_r2_lists),len(d_LHT_THT)),dtype=np.float32)


counter=0          
for i_rad_pair, rad_pair in enumerate(r1_r2_lists):## radius in r1, r2 ..not changing with terrains

    #i_rad_pair, rad_pair = args  
    
    rad1,rad2=rad_pair

    
    
    for i_d_LHT_THT in range(len(d_LHT_THT)):
        reg_thick_pair = d_LHT_THT[i_d_LHT_THT]  ## regolith thickness changing between terrains to have anomalous Tb map


        print('Case ',rad_pair,reg_thick_pair)   

       
    
        Ta_simulated = np.zeros(n, dtype=np.float32)
        Tb_cube = np.zeros((len(indices_rotation[ind_obs]), off_limb_size, off_limb_size) ,dtype=np.float32)

        
        #for idx_rot_segment in range(len(indices_rotation[ind_obs])-1):
        for idx_rot_segment in range(len(indices_rotation[ind_obs])):
            i_rotation_enc=indices_rotation[ind_obs][idx_rot_segment]
        
            '''
            Find corresponding simulated Tb map
            '''
        
            x2=file_sat_lat_lon['satlon'][:,:,i_rotation_enc] 
            y2=file_sat_lat_lon['satlat'][:,:,i_rotation_enc]
            angles_phi = file_angles['theta_arr'][:,:,i_rotation_enc]#
        
            
            enc_disk_with_LHT_shape = griddata((X_map.flatten(),Y_map.flatten()),anom_enc.flatten(), (x2,y2), method='linear', fill_value=-99)
        
            enc_disk_map_with_LHT_shape = enc_disk_with_LHT_shape.reshape(y2.shape)
        
            Tb_map_combined = np.zeros((sz3//interv+1, sz3//interv+1),dtype=np.float32) 
        
            file_name_leading='SMRT_output_Enceladus_mid_resolution_'+Obs_ID[ind_obs]+'_'+str(i_rotation_enc)+'_test_interv4_poro'+str(int(porosity*100))+'_d'+str(int(1e2*reg_thick_pair[0]))+'_r1'+str(int(1e6*rad1))+'_r2'+str(int(1e6*rad2))+'.npz'
            file_name_trailing='SMRT_output_Enceladus_mid_resolution_'+Obs_ID[ind_obs]+'_'+str(i_rotation_enc)+'_test_interv4_poro'+str(int(porosity*100))+'_d'+str(int(1e2*reg_thick_pair[1]))+'_r1'+str(int(1e6*rad1))+'_r2'+str(int(1e6*rad2))+'.npz'
            
            
            
            path_leading  = os.path.join(smrt_saving_filepath, file_name_leading)
            path_trailing = os.path.join(smrt_saving_filepath, file_name_trailing)

            # check files exist
            if not (os.path.exists(path_leading) and os.path.exists(path_trailing)):
                print("Missing file(s), skipping:", file_name_leading, file_name_trailing)
                break

            
            ###############---------- open - read - close immediately --------##########
            with np.load(path_leading) as data_leading:
                TbV_leading,TbH_leading = data_leading['Tb_components']
                
            
            with np.load(path_trailing) as data_trailing:
                TbV_trailing,TbH_trailing = data_trailing['Tb_components']
                
            
            counter=0
            
            for x in range(0, sz3-1, interv): 
                for y in range(0, sz3-1, interv):
                    
                    counter += 1
                    
                    
                    
                    if enc_disk_map_with_LHT_shape[x, y] > -98:
                        phi_polarization=angles_phi[x,y]
                        
                        if enc_disk_map_with_LHT_shape[x, y] > 0: 
            
                            case = "Leading Hemishphere"
                            #print(case)
                            #Tb_map_combined[x // interv, y // interv]=file_map_4_leading['Tb'][x // interv, y // interv]

                            
                            ######---------Tb(θ)=TbH(θ)cos^2(φ)+TbVsin^2(φ) - 7r, 8r, 9r-opposite -------#########
                            TbV=TbV_leading[x // interv, y // interv]
                            TbH=TbH_leading[x // interv, y // interv]
                            
                            Tb_vertical=TbV*(np.sin(phi_polarization))**2
                            Tb_horizontal=TbH*(np.cos(phi_polarization))**2
                        
                            Tb_map_combined[x // interv, y // interv]=Tb_vertical+Tb_horizontal
                        
                            if np.isnan(phi_polarization):
                                Tb_map_combined[x // interv, y // interv]=(TbV+TbH)/ 2
                              
            
                        else:
                            case = "Trailing Hemishphere"
                            #print(case)
                            #Tb_map_combined[x // interv, y // interv]=file_map_4_trailing['Tb'][x // interv, y // interv]

                            TbV=TbV_trailing[x // interv, y // interv]
                            TbH=TbH_trailing[x // interv, y // interv]
                        
                            Tb_vertical=TbV*(np.sin(phi_polarization))**2
                            Tb_horizontal=TbH*(np.cos(phi_polarization))**2
                        
                            Tb_map_combined[x // interv, y // interv]=Tb_vertical+Tb_horizontal
                        
                            if np.isnan(phi_polarization):
                                Tb_map_combined[x // interv, y // interv]=(TbV+TbH)/ 2

                    
                    else:
                        continue


            
            
            '''
            
            
            Do convolution to get antenna temperature, Ta
            
            
            
            '''
        
        
        
        
            
            # #print("=======",idx_rot_segment,"=======")
            # if idx_rot_segment == 0:
            #     # First rotation segment: assign to indices from start up to local_indices[1]/2
            #     start_idx = local_indices[idx_rot_segment]
            #     end_idx = local_indices[1] // 2
               
                
            # elif idx_rot_segment == len(indices_rotation[ind_obs]) - 1:
            #     # Last rotation segment: assign to indices from local_indices[-2]/2 to end
            #     start_idx = (local_indices[-1]-local_indices[-2]) // 2 + local_indices[-2]+1
            #     end_idx = local_indices[-1]
                
            # else:
            #     # Middle rotation segments: assign to indices between segment boundaries
            #     start_idx = (local_indices[idx_rot_segment] - local_indices[idx_rot_segment-1]) // 2 + local_indices[idx_rot_segment-1] +1
            #     end_idx = (local_indices[idx_rot_segment + 1] - local_indices[idx_rot_segment]) // 2 + local_indices[idx_rot_segment]


            # # start_idx = local_indices[idx_rot_segment]
            # # end_idx = local_indices[idx_rot_segment+1]
            
            # obs_burst_idx=np.linspace(start_idx,end_idx,(end_idx-start_idx)+1,endpoint=True,dtype=int)
            
            
        
        
        
                
        
            
            Tb_map = Tb_map_combined
            #Tb_map = np.where(Tb_map == 0, 2.7, Tb_map)
            
            # Interpolator
            interp_func = RegularGridInterpolator((a, b), Tb_map, method='linear')
            # Evaluate interpolation
            Tb_map_high_res = interp_func((b_new_mesh, a_new_mesh))
            
            '''
            It creates the whole Tb maps with each five minutes of observation times i.e 11*321*321 
            where 321 is image size
            
            '''
            
            
            Tb_map_off_limb_scan=np.zeros((off_limb_size,off_limb_size))
            mid=int((off_limb_size-1)/2)
            Tb_map_off_limb_scan[mid-100:mid+101,mid-100:mid+101]=Tb_map_high_res
            
            Tb_map_off_limb_scan = np.where(Tb_map_off_limb_scan == 0.0, Tcmb, Tb_map_off_limb_scan)
            
            Tb_cube[idx_rot_segment,:,:] = Tb_map_off_limb_scan
            
            #Tm=Tb_map_off_limb_scan 
            
               
            
            
            
        '''
        
        One example to see the simulated anomalous Tb map
        
        '''
            
        fig, ax = plt.subplots(figsize=(10, 8))

        a_new1, b_new1 = np.linspace(-3.2, 3.2, 321), np.linspace(-3.2, 3.2, 321)
        a_new_mesh1, b_new_mesh1 = np.meshgrid(b_new1, a_new1)

        im=ax.pcolormesh(a_new_mesh1, b_new_mesh1, Tb_cube[0,:,:], vmin=Tcmb,vmax=50, cmap='jet')
        
        cbar=fig.colorbar(im)#,pad=0.1,shrink=0.8
        cbar.set_label(r"$T_b$ (K)", fontsize=24)   # colorbar label size
        cbar.ax.tick_params(labelsize=24)   
        ax.tick_params('x',labelsize = 24)
        ax.tick_params('y',labelsize = 24)
        ax.set_yticks([-2,-1,-0.5,0.0,0.5,1.0,2.0])
        plt.show()



        
            
        rot_axis = local_indices#np.arange(len(indices_rotation[ind_obs]))   # size 11
        obs_axis = np.arange(n)
        
        
        # x_axis = np.arange(off_limb_size)
        # y_axis = np.arange(off_limb_size)
        
        # interp3d = RegularGridInterpolator(
        #     (rot_axis, x_axis, y_axis),
        #     Tb_cube,
        #     method='cubic',
        #     bounds_error=False,
        #     fill_value=None
        # )

        # R, X, Y = np.meshgrid(
        #     obs_axis,
        #     x_axis,
        #     y_axis,
        #     indexing='ij'
        # )

        # points = np.column_stack([
        #     R.ravel(),
        #     X.ravel(),
        #     Y.ravel()
        # ])

        # Tb_cube = interp3d(points).reshape(n,off_limb_size,off_limb_size)
        
        '''
        interpolation of Tb maps at each 5 minutes to get for each burst ID Tb map
        '''
        Tb_cube_full = interp1d(
            rot_axis,
            Tb_cube,          # shape (n_rot, 321, 321)
            axis=0,
            kind='cubic',
            # bounds_error=False,
            # fill_value='extrapolate',
        )




            
            
        '''
        
        Here is the actual calculation for convolution. It picks up right Tb map in each burst ID i from interpolation of Tb maps at each 5 minutes
        
        
        '''
        for i in obs_axis:
            #Tm=Tb_cube[i,:,:]
            Tm=Tb_cube_full(float(i)).astype(np.float32)
            # create interpolator for Tm
            interp_func = RectBivariateSpline(np.arange(Tm.shape[0]), np.arange(Tm.shape[1]), Tm)
        
            # Compute beam offsets relative to coordinate system
            xtoffset = 0.0 #xtoff_proj * np.cos(pol[i] - np.pi / 2) + ytoff_proj * np.sin(pol[i] - np.pi / 2)
            ytoffset = 0.0 #ytoff_proj * np.cos(pol[i] - np.pi / 2) - xtoff_proj * np.sin(pol[i] - np.pi / 2)
            
            # shift beam by pointing offsets
            Xp0 = Xp_grid - xtoffset
            Yp0 = Yp_grid - ytoffset
            
            
            # --- map beam angular coordinates to Tb map pixel indices ---
            # scale[i] converts degrees to pixels???
            Xpc = (Xp0 * scale[i]) + (x_satelite[i] * 100.0) + off_limb_size // 2
            Ypc = (Yp0 * scale[i]) + (y_satelite[i] * 100.0) + off_limb_size // 2
        
            # flatten grids for interpolation, Better to regulargrid interpolator???
            Xpc_flat = Xpc.ravel()
            Ypc_flat = Ypc.ravel()
        
            # --- interpolate Tb at beam locations ---
            M_flat = interp_func.ev(Ypc_flat, Xpc_flat)
            M = M_flat.reshape(Xpc.shape)  # back to 2D
        
            # --- rotate the beam pattern according to spacecraft polarization ---
            bt = rotate(beam, pol[i]*(180.0/np.pi), reshape=False, order=1)
        
            # --- full 2D convolution: weighted sum ---
            Ta_simulated[i] = Norm * np.sum(M * bt) - Tcmb  # subtract cosmic background



        #Calculate chi2

        # Chi-squared calculation
        
        #sigma_G = 0.058 / np.sqrt(EN016_spice_time['integ_time'][indices0:indices1]) + 0.045
        #sigma_err = np.sqrt(EN016_stds['stds_all'][indices0:indices1]**2 + sigma_G**2)
        sigma_err = np.sqrt(EN016_stds['stds_all'][indices0:indices1]**2 + (0.02*EN016_spice_time['ta'][indices0:indices1])**2)


    
        residuals = EN016_spice_time['Ta'][indices0:indices1] - Ta_simulated
        #sigma_err = EN016_stds['stds_all'][indices0:indices1]
        Xi2 = np.sum((residuals**2) / (sigma_err**2)) 

        chi2_matrix[i_rad_pair,i_d_LHT_THT] = Xi2

