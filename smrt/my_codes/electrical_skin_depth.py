#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Feb 29 12:02:09 2024

@author: raza
"""
import numpy as np
from smrt.core.globalconstants import C_SPEED


# def d_el_bilayer(ka1,ka2,ks1,ks2,eff_eps1,eff_eps2,theta,d):
#     theta=theta*(np.pi/180)
#     theta_=np.arcsin((np.sqrt(1)*np.sin(theta))/np.sqrt(eff_eps1.real))
#     #print(theta_)
#     skind_depth=np.cos(theta_)/(ka1+ks1)
#     #print("First d_el guess is",skind_depth)
#     if skind_depth <= d:
#         #print("skind_depth <= d")
#         elec_skin_depth=skind_depth
#     else:
#         #print("skind_depth > d")
#         theta__=np.arcsin((np.sqrt(eff_eps1.real)*np.sin(theta_))/np.sqrt(eff_eps2.real))
#         term1=((ka1+ks1)*d)/np.cos(theta_)
#         term2=((ka2+ks2)*d)/np.cos(theta__)
#         term3=(ka2+ks2)/np.cos(theta__)
#         elec_skin_depth=(1-term1+term2)/term3
#     return elec_skin_depth
#(ka_array[0],ka_array[1],eps_array[0],eps_array[1],theta,regolith_thickness)
# def d_el_bilayer(ka1, ka2, ks1, ks2, eff_eps1, eff_eps2, theta, d):
#     theta = np.radians(theta)  # Convert degrees to radians
#     theta_ = np.arcsin((np.sin(theta)) / np.sqrt(eff_eps1.real))
#     skind_depth = np.cos(theta_) / (ka1 + ks1)

#     # Boolean mask for skind_depth <= d
#     mask = skind_depth <= d

#     # Initialize result array
#     elec_skin_depth = np.empty_like(skind_depth)

#     # Where skind_depth <= d
#     elec_skin_depth[mask] = skind_depth[mask]

#     # Where skind_depth > d
#     if np.any(~mask):
#         theta__ = np.arcsin((np.sqrt(eff_eps1.real) * np.sin(theta_[~mask])) / np.sqrt(eff_eps2.real))
#         term1 = ((ka1 + ks1) * d) / np.cos(theta_[~mask])
#         term2 = ((ka2 + ks2) * d) / np.cos(theta__)
#         term3 = (ka2 + ks2) / np.cos(theta__)
#         elec_skin_depth[~mask] = (1 - term1 + term2) / term3

#     return elec_skin_depth
# def d_el_bilayer_with_absorption_only(ka1,ka2,eff_eps1,eff_eps2,theta,d):
#     theta = np.radians(theta)  # Convert degrees to radians
#     theta_ = np.arcsin((np.sin(theta)) / np.sqrt(eff_eps1.real))
#     skind_depth = np.cos(theta_) / (ka1)

#     # Boolean mask for skind_depth <= d
#     mask = skind_depth <= d

#     # Initialize result array
#     elec_skin_depth = np.empty_like(skind_depth)

#     # Where skind_depth <= d
#     elec_skin_depth[mask] = skind_depth[mask]

#     # Where skind_depth > d
#     if np.any(~mask):
#         theta__ = np.arcsin((np.sqrt(eff_eps1.real) * np.sin(theta_[~mask])) / np.sqrt(eff_eps2.real))
#         term1 = ((ka1) * d) / np.cos(theta_[~mask])
#         term2 = ((ka2) * d) / np.cos(theta__)
#         term3 = (ka2) / np.cos(theta__)
#         elec_skin_depth[~mask] = (1 - term1 + term2) / term3

#     return elec_skin_depth




# def d_el_monolayer(ka, ks,eff_eps, theta):
#     # Convert degrees to radians
#     theta = np.radians(theta)

#     # Calculate transmission angle
#     theta_ = np.arcsin(np.sin(theta) / np.sqrt(eff_eps.real))

#     # Compute electrical skin depth
#     elec_skin_depth = np.cos(theta_) / (ka + ks)

#     return elec_skin_depth

# def d_el_monolayer_with_absorption_only(ka,eff_eps, theta):
#     # Convert degrees to radians
#     theta = np.radians(theta)

#     # Calculate transmission angle
#     theta_ = np.arcsin(np.sin(theta) / np.sqrt(eff_eps.real))

#     # Compute electrical skin depth
#     elec_skin_depth = np.cos(theta_) / (ka)

#     return elec_skin_depth

def d_el_from_formula(freq,eff_eps):
    skind_depth=((C_SPEED/freq)/(4*np.pi))*((eff_eps.real/2)*(np.sqrt(1+(eff_eps.imag/eff_eps.real)**2)-1))**-0.5
    return skind_depth


# # Compute the cumulative sum of the integral approximation
# dz=np.diff(Z)
# integral_values = np.cumsum((ka + ks) * sec_theta_dash * dz)

# # Find the index where the integral first reaches or exceeds 1
# index = np.searchsorted(integral_values, 1)

# # Compute the corresponding depth δ_el
# if index < len(dz):
#     delta_el = np.sum(dz[:index+1])  # Sum up dz values until the found index
#     print(f"δ_el = {delta_el}")
# else:
#     print("Integration does not reach 1 within the given range.")
 
def d_el_from_integral(ka,ks,theta_inc,eff_eps,dz):
    theta_inc=theta_inc*(np.pi/180)
    eff_eps_with_vacuum=np.insert(eff_eps,0,1.0)
    sec_theta_dash=np.zeros((len(eff_eps)))
    for i in range(len(eff_eps)):
        theta_dash=np.arcsin((np.sqrt(eff_eps_with_vacuum[i].real)*np.sin(theta_inc))/np.sqrt(eff_eps_with_vacuum[i+1].real))
        sec_theta_dash[i]=1/np.cos(theta_dash) 
        theta_inc=theta_dash
    integral_values = np.cumsum((ka + ks) * sec_theta_dash * dz)

    # Find the index where the integral first reaches or exceeds 1
    index = np.searchsorted(integral_values, 1.0)

    # Compute the corresponding depth δ_el
    if index < len(dz):
        delta_el = np.sum(dz[:index+1])  # Sum up dz values until the found index
        print(f"δ_el = {delta_el}")
    else:
        print("Integration does not reach 1 within the given range.")
        
    return delta_el
         
  
def d_el_from_integral_only_absorption(ka,theta_inc,eff_eps,dz):
    theta_inc=theta_inc*(np.pi/180)
    eff_eps_with_vacuum=np.insert(eff_eps,0,1.0) #1 for vacuum
    sec_theta_dash=np.zeros((len(eff_eps)))
    for i in range(len(eff_eps)):
        theta_dash=np.arcsin((np.sqrt(eff_eps_with_vacuum[i].real)*np.sin(theta_inc))/np.sqrt(eff_eps_with_vacuum[i+1].real))
        sec_theta_dash[i]=1/np.cos(theta_dash) 
        theta_inc=theta_dash
    integral_values = np.cumsum((ka) * sec_theta_dash * dz)

    # Find the index where the integral first reaches or exceeds 1
    index = np.searchsorted(integral_values, 1.0)

    # Compute the corresponding depth δ_el
    if index < len(dz):
        delta_el = np.sum(dz[:index+1])  # Sum up dz values until the found index
        print(f"δ_el from absorption only = {delta_el}")
    else:
        print("Integration does not reach 1 within the given range.")
        
    return delta_el
             






'''
These below are correct:
    d_el is independent of theta
    z_el is dependent on theta - probing vertical depth
    
    [derivation can be found in paper or thesis]
'''    

def d_el_bilayer(ka1, ka2, ks1, ks2, d):
    
   d_el = 1 / (ka1 + ks1)
   
   
   if d_el <=d:
       elec_skin_depth=d_el
       
   else:
       term1 = (ka1 + ks1) * d
       term2 = (ka2 + ks2) * d
       term3 = (ka2 + ks2)
       d_el = (1 - term1 + term2) / term3
       elec_skin_depth = d_el
       
   return elec_skin_depth

def d_el_bilayer_with_absorption_only(ka1, ka2, d):
    
   d_el = 1 / (ka1)
   
   
   if d_el <=d:
       elec_skin_depth=d_el
       
   else:
       term1 = (ka1) * d
       term2 = (ka2 ) * d
       term3 = (ka2)
       d_el = (1 - term1 + term2) / term3
       elec_skin_depth = d_el
       
   return elec_skin_depth

def z_el_bilayer(ka1, ka2, ks1, ks2, eff_eps1, eff_eps2, theta, d):
    theta = np.radians(theta)  # Convert degrees to radians
    theta_ = np.arcsin((np.sin(theta)) / np.sqrt(eff_eps1.real))
    d_el = 1 / (ka1 + ks1)
    
    
    if d_el <=d:
        z_el=d_el*np.cos(theta_)
        
    else:
        theta__ = np.arcsin((np.sqrt(eff_eps1.real) * np.sin(theta_)) / np.sqrt(eff_eps2.real))
        term1 = (ka1 + ks1) * d
        term2 = (ka2 + ks2) * d
        term3 = (ka2 + ks2)
        d_el = (1 - term1 + term2) / term3
        z_el = ((d_el - (d/np.cos(theta_)))*np.cos(theta__)) + d
        #print("hello",d_el - (d*np.arccos(theta_)),d_el,d*np.arccos(theta_),d/np.cos(theta_))
        
    return z_el
        

def z_el_bilayer_with_absorption_only(ka1, ka2, eff_eps1, eff_eps2, theta, d):
    theta = np.radians(theta)  # Convert degrees to radians
    theta_ = np.arcsin((np.sin(theta)) / np.sqrt(eff_eps1.real))
    d_el = 1 / (ka1)
    
    
    if d_el <=d:
        z_el=d_el*np.cos(theta_)
        
    else:
        theta__ = np.arcsin((np.sqrt(eff_eps1.real) * np.sin(theta_)) / np.sqrt(eff_eps2.real))
        term1 = (ka1) * d
        term2 = (ka2) * d
        term3 = (ka2)
        d_el = (1 - term1 + term2) / term3
        z_el = ((d_el - (d/np.cos(theta_)))*np.cos(theta__)) + d
        
    return z_el
 

def d_el_monolayer(ka, ks):

    # Compute electrical skin depth
    elec_skin_depth = 1 / (ka + ks)

    return elec_skin_depth
def d_el_monolayer_with_absorption_only(ka):

    # Compute electrical skin depth
    elec_skin_depth = 1 / (ka)

    return elec_skin_depth


def z_el_monolayer(ka, ks,eff_eps, theta):
    # Convert degrees to radians
    theta = np.radians(theta)

    # Calculate transmission angle
    theta_ = np.arcsin(np.sin(theta) / np.sqrt(eff_eps.real))

    # Compute electrical skin depth
    z_el = np.cos(theta_) / (ka + ks)

    return z_el

def z_el_monolayer_with_absorption_only(ka,eff_eps, theta):
    # Convert degrees to radians
    theta = np.radians(theta)

    # Calculate transmission angle
    theta_ = np.arcsin(np.sin(theta) / np.sqrt(eff_eps.real))

    # Compute electrical skin depth
    z_el = np.cos(theta_) / (ka)

    return z_el