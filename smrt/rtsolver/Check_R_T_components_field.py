#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May 23 14:19:21 2025

@author: raza
"""
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from smrt import make_water_body,make_snowpack, sensor_list, make_model,make_ice_column
from smrt.core.interface import make_interface, Substrate, SubstrateBase
from smrt.substrate import transparent
from smrt.permittivity.ice import ice_permittivity_Cuzzi_et_al_1980,ice_permittivity_dirty
from smrt.my_codes.electrical_skin_depth import d_el_from_integral, d_el_from_integral_only_absorption, d_el_bilayer,d_el_bilayer_with_absorption_only,d_el_from_formula
#from smrt.emmodel import sce_common
from smrt.rtsolver.dort import compute_stream

from smrt.rtsolver.dort import InterfaceProperties





def find_nearest(array, value, verbose=False):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    if verbose:
        print(f"The input value was {value}, but taken value is {array[idx]}.")
    return idx



# Bulk properties
rho_bulk=918.0 #Kg/m3


#---------- Layer properties ---------
porosities1=[0.90]#,0.80]#np.linspace(0.1,0.90,10)#[0.90]#, 0.80, 0.60, 0.40]#[0.90, 0.80, 0.60, 0.40,0.20]
porosities2=[0.90]#[0.05,0.20,0.30,0.40,0.60]#,0.30, 0.20]#0.40, 0.30, 0.20]
regolith_thickness=[50.0]#[10.0,100.0,500.0]#[1.0, 10.0, 50.0, 100.0, 500.0]

ocean_depth=[5.0]#[2.0sa,5.0]

#2200highest
radius1=[500e-6]#np.linspace(10,500,10)*1.0e-6#[5.0e-6,100e-6,200.0e-6,500.0e-6]#[3200e-6]#[20.0e-6,50.0e-6,100.0e-6,200.0e-6,500.0e-6,700.0e-6,850.0e-6]#grain radius 
radius2=[500.0e-6]#np.linspace(10,500,10)*1.0e-6#[5.0e-6,100e-6,200.0e-6,500.0e-6,600.0e-6]

##Lats/Longs
E16_swath_lats=[-57.711]  #,-59.030] #south pole terrain for enceladus (-60,150), (-75,90) 
E16_swath_longs=[125.933] #,-3.059] #Day point for Iapetus (10,150), night point (10,-10) 




#Microstructure - sticky hard sphere (SHS)
microstructure_model = 'exponential'#'exponential',independent_sphere

#Permittivity
eps_dust = 2.03 + 1j*0.022 #tholins from Paillou et al. 2008
dust_fraction1 = [0.00] # [0.0,0.01,0.05,0.10,0.20]
dust_fraction2 = [0.00] 


#mss = np.array([0.005,0.05,0.1,0.27,0.54,0.81,1.0])#,1.0, 1.3
#0.06
mss = [0.002]#,0.5,1.0]#np.linspace(0.0005,1.0,10)#np.array([1.0])#upto 0.3 decreases, then icreases upto 2, then stars decreasing
print("RMS slope",np.rad2deg(np.arctan(np.sqrt(mss))))
#sensors and incident angles


incs = [50.0] 

#incs = np.linspace(0.0,70.0,14,endpoint=True)




#Outputs to be saved
result_radar_matrix=np.zeros((3,len(incs),len(mss),len(radius1),len(radius2),
                              len(dust_fraction1),len(dust_fraction2),len(E16_swath_lats)))
                              
result_radio_matrix=np.zeros((2,len(incs),len(mss),len(radius1),len(radius2),
                              len(dust_fraction1),len(dust_fraction2),len(E16_swath_lats)))

#both absorpt+scat, just absorp,  - two cases (using both layers eps - see calc code)
elec_skin=np.zeros((2,len(incs),len(mss),len(radius1),len(radius2),
                              len(dust_fraction1),len(dust_fraction2),len(E16_swath_lats)))

#both absorpt+scat, just absorp,  - two cases (using both layers eps - see calc code)
elec_skin_from_integral=np.zeros((2,len(incs),len(mss),len(radius1),len(radius2),
                              len(dust_fraction1),len(dust_fraction2),len(E16_swath_lats)))


#with formula for both layers - 1 for first layer, second index for second alyer
elec_skin_formula=np.zeros((2,len(incs),len(mss),len(radius1),len(radius2),
                              len(dust_fraction1),len(dust_fraction2),len(E16_swath_lats)))

#Ka, Ks
coeff=np.zeros((2,2,len(incs),len(mss),len(radius1),len(radius2),
                              len(dust_fraction1),len(dust_fraction2),len(E16_swath_lats)))
eff_permittivity=np.zeros((2,len(incs),len(mss),len(radius1),len(radius2),
                              len(dust_fraction1),len(dust_fraction2),len(E16_swath_lats)),dtype=np.complex128)


######MAIN###########

for p1 in range(len(porosities1)):
    poro1=porosities1[p1]
    for p2 in range(len(porosities2)):
        poro2=porosities2[p2]
        
        for iregolith_thickness in range(len(regolith_thickness)):
            d=regolith_thickness[iregolith_thickness]
            
            for iocean in range(len(ocean_depth)):  
                ocean=ocean_depth[iocean]
                
                for imss in range(len(mss)):
                    rmss=mss[imss]
                    for iinc in range(len(incs)):
                        inc=incs[iinc]
                        
                        
                        cassini_radar = sensor_list.cassini_radar(theta=inc) 
                        frequency_cassini = 13.78e9
                        #, polarization=['V','H']
                        cassini_radiom = sensor_list.passive(frequency_cassini, inc)
                          
                        #making model
                        model = make_model("sce_torquato21", "dort")#sce_torquato21,iba,rayleigh
                        
                        
                        for r1 in range(len(radius1)):
                            rad1=radius1[r1]
                            
                            for r2 in range(len(radius2)):
                                rad2=radius2[r2]
                                
                                for dust1 in range(len(dust_fraction1)):
                                    fraction_dust1=dust_fraction1[dust1]
                                    
                                    for dust2 in range(len(dust_fraction2)):
                                        fraction_dust2=dust_fraction2[dust2]
                    
                    
                                    #(1.135821460896014+4.969172846949118e-06j)
                                        #For each Lat/Long
                                        for ilatlong in range(len(E16_swath_lats)): 
                                            Lat=E16_swath_lats[ilatlong]
                                            Long=E16_swath_longs[ilatlong]
                                            
                                            print("Computing...for RMS slope of = ",rmss,"incidence angle =", inc ," r1=",rad1,"r2=",rad2,"dust fraction1 =",fraction_dust1, "dust fraction2 =",fraction_dust2,
                                                  "ocean depth=",ocean,"for the porosity of",  poro1,"/",poro2, "regolith thickness of ", d,
                                                  " Lat =",Lat, "and Long =", Long, "\n" )
                                            
                                            
                                            # file_name='Enceladus_bilayer_p1_'+str(int(100*poro1))+'_p2_'+str(int(100*poro2))+'_d_'+str(int(100*d))+'_T_bottom273_at_'+str(int(ocean))+'km_Shoshany.npz'
                                            
                                            # mheats_file=np.load(mheats_file_path+file_name)
                                            
                                            
                                            # #depth 
                                            # Z= mheats_file['depth'][::100] #thickness in m
                                            # print("Size of computational box is:", len(Z))
                                            
                                            
                                            # #tenperature
                                            # lats, longs = mheats_file['Lats'],mheats_file['Longs']
                                            # SPT_temperature_map=mheats_file['temps_matrix'][:,:,Date_index,Diurnal_index,:]
                                            # temperature = get_desired_temperature_profile(SPT_temperature_map, lats, longs, Lat, Long)
                                            
                                            # temperature_mheats=temperature[::100] 
                                            
                                            Z1=np.linspace(0,d,1,endpoint=False)
                                            Z2=np.linspace(d,ocean*1000.0,2,endpoint=True)
                                            Z=np.concatenate((Z1,Z2))
                                            
                                            #Z=np.linspace(0,5000,10)
                                            #density and correlation length (Grain size)
                                            index_interface=find_nearest(Z, d)
                                            #ice volume
                                            frac_volume=np.zeros((len(Z)))
                                            frac_volume[0:index_interface+1]=1-(poro1+fraction_dust1)
                                            frac_volume[index_interface+1:]=1-(poro2+fraction_dust2)
                                            
                                            
                                            
                                            
                                            grain_rad=np.zeros((len(Z)))
                                            
                                            grain_rad[0:index_interface+1]=rad1
                                            grain_rad[index_interface+1:]=rad2
                                            
                                            rho=frac_volume*rho_bulk
                                            
                                            corr_L = 4* (1-rho/ rho_bulk) / (3 / grain_rad) #picard 2021
                                            
                                            #s_max=0.022/(8*np.cos(70*np.pi/180)) #criteria for rough surface
                                            #l=np.sqrt((2*s_max**2) / rmss)
                                            l=0.022*1.1#0.011370930550201115#0.021883366046983842#0.011370930550201115#6.0528e-3
                                            #corr_L[1]=l
                                    
                                            c=299792458.0
                                            k=2*np.pi / (c/frequency_cassini)
                                            print('correlation length is',l) 
                                            # print('rmsh height is', s_max)
                                            # print('conditions are',k*s_max,k*l)
                                            s=np.sqrt((rmss/2) * (l**2))   #rms height
                                            #mss=2*s**2/l**2
                                            
                                            print('rms height is',s) 
                                            print('conditions are',k*s,k*l)
                                            
                                            
                                            frac_dust=np.zeros((len(Z)))
                                            frac_dust[0:index_interface+1]=fraction_dust1
                                            frac_dust[index_interface+1:]=fraction_dust2
                                            
                                            
                                            # Making the medium - Layer  
                                            medium = make_snowpack(thickness=np.diff(Z),
                                                                    microstructure_model=microstructure_model,
                                                                    #radius=grain_rad[1:],
                                                                    temperature=100.0,#(temperature_mheats[:-1] + temperature_mheats[1:]) / 2,#100.0,#
                                                                    corr_length=corr_L[1:],
                                                                    density=rho[1:], 
                                                                    fraction_dust = frac_dust[1:],
                                                                    dust_permittivity = eps_dust,
                                                                    ice_permittivity_model = ice_permittivity_Cuzzi_et_al_1980,#ice_permittivity_Cuzzi_et_al_1980, #ice_permittivity_dirty,
                                                                    #surface=make_interface("geometrical_optics", mean_square_slope=rmss),
                                                                    
                                                                    interface=None,substrate=None)#,substrate=transparent

                                            result_radar = model.run(cassini_radar, medium, parallel_computation=False)
                                            print("sigmaVV",np.asarray(result_radar.sigma())[0,0])
                                            print("sigmaHH",np.asarray(result_radar.sigma())[1,1])
                                            
                                            eff_eps=np.asarray(result_radar.other_data['effective_permittivity'])
                                            I0_up_nmu_nphi=np.asarray(result_radar.other_data['I0_up_nmu_nphi'])
                                            I1_up_nmu_nphi=np.asarray(result_radar.other_data['I1_up_nmu_nphi'])
                                            
                                            
                                
                                            intensity_up_volume_scattering_nmu_nphi=np.asarray(result_radar.other_data['intensity_up_volume_scattering_nmu_nphi'])
                                            intensity_up_surface_reflection_nmu_nphi=np.asarray(result_radar.other_data['intensity_up_surface_reflection_nmu_nphi'])
                                            intensity_down_nmu_nphi=np.asarray(result_radar.other_data['intensity_down_nmu_nphi'])
n_max_stream=256
m_max=2
npol = 3


stream_mode="most_refringent"

substrate_permittivity = medium.substrate.permittivity(cassini_radiom.frequency) \
            if medium.substrate is not None else None

streams = compute_stream(n_max_stream, eff_eps, substrate_permittivity, mode=stream_mode)


interfaces = InterfaceProperties(cassini_radiom.frequency, medium.interfaces, medium.substrate,
                                         eff_eps, streams, m_max, npol)




Rbottom_coh_0=interfaces.Rbottom_coh.get(-1).values
Rbottom_diff_0=interfaces.Rbottom_diff.get(-1).values
Tbottom_coh_0=interfaces.Tbottom_coh.get(-1).values
Tbottom_diff_0=interfaces.Tbottom_diff.get(-1).values



Rtop_coh_0=interfaces.Rtop_coh.get(0).values
Rtop_diff_0=interfaces.Rtop_diff.get(0).values
Ttop_coh_0=interfaces.Ttop_coh.get(0).values
Ttop_diff_0=interfaces.Ttop_diff.get(0).values



Rbottom_coh_1=interfaces.Rbottom_coh.get(0).values
Rbottom_diff_1=interfaces.Rbottom_diff.get(0).values
Tbottom_coh_1=interfaces.Tbottom_coh.get(0).values
Tbottom_diff_1=interfaces.Tbottom_diff.get(0).values



Rtop_coh_1=interfaces.Rtop_coh.get(1).values
Rtop_diff_1=interfaces.Rtop_diff.get(1).values
Ttop_coh_1=interfaces.Ttop_coh.get(1).values
Ttop_diff_1=interfaces.Ttop_diff.get(1).values







# Rbottom_coh_2=interfaces.Rbottom_coh.get(1).values
# Rbottom_diff_2=interfaces.Rbottom_diff.get(1).values
# Tbottom_coh_2=interfaces.Tbottom_coh.get(1).values
# Tbottom_diff_2=interfaces.Tbottom_diff.get(1).values



# Rtop_coh_2=interfaces.Rtop_coh.get(2).values
# Rtop_diff_2=interfaces.Rtop_diff.get(2).values
# Ttop_coh_2=interfaces.Ttop_coh.get(2).values
# Ttop_diff_2=interfaces.Ttop_diff.get(2).values


# print("Rbottom_coh_1",Rbottom_coh_1.values.shape)#
# print("Rbottom_diff_1",Rbottom_diff_1.values.shape)
# print("Tbottom_coh_1",Tbottom_coh_1.values.shape)
# print("Tbottom_diff_1",Tbottom_diff_1.values.shape)

# print("Rtop_coh_1",Rtop_coh_1.values.shape)
# print("Rtop_diff_1",Rtop_diff_1.values.shape)
# print("Ttop_coh_1",Ttop_coh_1.values.shape)
#print("Ttop_diff_1",Ttop_diff_1.values.shape)


data={"reflection_top_1":Rtop_coh_1+Rtop_diff_1,
      "transmission_top_1":Ttop_coh_1+Ttop_diff_1,
      "reflection_bottom_1":Rbottom_coh_1+Rbottom_diff_1,
      "transmission_bottom_1":Tbottom_coh_1+Tbottom_diff_1,
      "streams_1":streams.mu[1],"streams_0":streams.mu[0],"outmu":streams.outmu,
      "Rbottom_coh_0":Rbottom_coh_0,"Rbottom_diff_0":Rbottom_diff_0,"Tbottom_coh_0":Tbottom_coh_0,"Tbottom_diff_0":Tbottom_diff_0,
      "Rtop_coh_0":Rtop_coh_0,"Rtop_diff_0":Rtop_diff_0,"Ttop_coh_0":Ttop_coh_0,"Ttop_diff_0":Ttop_diff_0,
      "Rbottom_coh_1":Rbottom_coh_1,"Rbottom_diff_1":Rbottom_diff_1,"Tbottom_coh_1":Tbottom_coh_1,"Tbottom_diff_1":Tbottom_diff_1,
      "Rtop_coh_1":Rtop_coh_1,"Rtop_diff_1":Rtop_diff_1,"Ttop_coh_1":Ttop_coh_1,"Ttop_diff_1":Ttop_diff_1,
      "I0_up_nmu_nphi":I0_up_nmu_nphi,
      "I1_up_nmu_nphi":I1_up_nmu_nphi,
      "intensity_up_volume_scattering_nmu_nphi":intensity_up_volume_scattering_nmu_nphi,
      "intensity_up_surface_reflection_nmu_nphi":intensity_up_surface_reflection_nmu_nphi,
      "intensity_down_nmu_nphi":intensity_down_nmu_nphi
      
}

Save_filepath='/Users/raza/Documents/RT model/SMRT/Outputs/'
filename='R_T_fields_at_interface1_0_nsamples1024_nmaxstream256_smooth_case_5um_grains.npz'#RMS_slope45degree
#np.savez(Save_filepath+filename, **data)
print("File saved")



































































