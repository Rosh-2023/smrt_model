#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 11:52:57 2026

@author: raza
"""

lon_spice=EN016_spice_time['lon_spice'][indices0:indices1] # ==-999
lat_spice=EN016_spice_time['lat_spice'][indices0:indices1]

local_time=EN016_spice_time['local_hour'][indices0:indices1]
burst_id=EN016_spice_time['burst_id'][indices0:indices1]


ta=EN016_spice_time['Ta'][indices0:indices1]
residual=ta-Ta_simulated#_matrix_1d_interpolator_bests[-1,:]

indices_obs = np.arange(indices1-indices0)

mask_basic = (~np.isnan(ta)) & (ta > 0.0) & (lon_spice!=-999.0)


fig, ax = plt.subplots(figsize=(12,8))


# ax.scatter(burst_id[mask_basic],
#         ta[mask_basic], s=2, color = 'k') #gray_shades[-1], color = 'c'
# ax.scatter(burst_id[mask_basic],
#         Ta_simulated[mask_basic], s=2, color = 'r') #gray_shades[-1], color = 'c'


ax.scatter(local_time[mask_basic],
        residual[mask_basic], s=2,color = 'r')

# ax.scatter(burst_id[mask_basic],
#         residual[mask_basic], s=2,color = 'r')



ax.set_ylabel("Residuals (K)", fontsize=24)
#ax.set_xlabel(r'Longitude ($\degree$)', fontsize=24)
ax.set_xlabel(r'Local hour', fontsize=24)
#ax.set_xlabel('Burst ID', fontsize=24)
#ax.set_xlabel(r'Frames', fontsize=24)
#ax.set_ylabel("$T_{A}$ (K)", fontsize=24)

ax.tick_params('x',labelsize = 24)
ax.tick_params('y',labelsize = 24)

# ax.plot([],[],label='Measured $T_A$', color = 'k')
# ax.plot([],[],label=r'Simulated $T_A$',color = 'r')#gray_shades[-1]


#fig.suptitle(rf'$r_{{1}}$ = 100 um, $r_{{2}}$ = 600 um, $d_{{LHT}}$ = 0.1 m, $d_{{THT}}$ = 50 m,  segment = {Obs_ID[ind_obs]}', fontsize=24) #\n Time = {time_obs[iobs]}

#ax.legend(fontsize=24, title_fontsize=24)#title='Max depth',
#plt.grid(True, which='both', linestyle='--', linewidth=0.4)
#plt.style.use('ggplot')#seaborn-v0_8-notebook
# plt.savefig('/Users/raza/Documents/Thesis_SR/chapter6/7r_residual_longitude_mask.png', transparent=None, dpi=600, format=None,
#     metadata=None, bbox_inches='tight', pad_inches=0.1,
#     facecolor='auto', edgecolor='auto', backend=None,
#    )

#Best fit:  (0.5, 0.40) (0.0004, 0.000250)
print(min(Ta_simulated))