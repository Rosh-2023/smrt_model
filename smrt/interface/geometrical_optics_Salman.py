

"""
Implement the interface boundary condition under the Geometrical Approximation between layers charcterized by their effective permittivities.
This approximation is suitable for surface with roughness much larger than the roughness scales, typically k*s >> 1 and k*l >> 1, where s the rms heigth and l 
the correlation length. The precise validity range must be investigated by the user, this code does not raise any warning. An important charcateristic of 
this approximation is that the scattering do not directly depend on frequency, the only (probably weak) dependence is through the permittivities of the media.

The model is parameterized by the mean_square_slope which can be calculated as mean_square_slope = 2*s**2/l**2 for surface with a Gaussian autocorrelation function.
Other equations may exist for other autocorrelation function.

This implementation is largely based on Tsang and Kong, Scattering of Electromagnetic Waves: Advanced Topics, 2001 (Tsang_tomeIII in the following)

"""

import numpy as np
import scipy.special
import scipy.integrate
from smrt.interface.vector3 import vector3
from smrt.core.fresnel import fresnel_coefficients
from smrt.core.lib import smrt_matrix, abs2


from matplotlib import pyplot as plt
from matplotlib.legend import Legend
import matplotlib.cm as cm

frequency = 13.78e9#frequency_cassini
c = 299792458. 
#Permittivity of Dust
dust_permittivity = 2.03 + 1j*0.022 #tholins from Paillou et al. 2008
fraction_dust=0.0



def ice_permittivity_Cuzzi_et_al_1980(frequency, fraction_dust, dust_permittivity):
    'from the theoritical curve at 100 K (Whalley and Labb6 (1969)) for water ice '
    wavelength_in_cm = (c/frequency)*100 #cm 
    refractive_index = 1.78+1j*(7.5e-5/wavelength_in_cm)
    E_ice=refractive_index**2
    
    # Final permittivity with dust inclusion
    e_final = (
        E_ice
        + 3 * fraction_dust * E_ice * (dust_permittivity - E_ice)
        / (dust_permittivity + 2 * E_ice - fraction_dust * (dust_permittivity - E_ice))
    )

    return e_final
    
    


#Effective permittivity from Polder Van Santen/Bruggman
def polder_van_santen(frac_volume, eps, inclusion_shape=None, e0=1):#, mixing_ratio=1,, depol_xyz=None, length_ratio=None
    #:param e0: Permittivity of background (default is 1)
    #:param eps: Permittivity of scattering material (default is 3.185 to compare with MEMLS)
    # Polder Van Santen / de Loor / Böttcher / Bruggeman formula
    # Solution of quadratic equation arising from eqn 9.2. in Sihvola: Electromagnetic Mixing Formulas and Applications
    if (inclusion_shape is None) or (inclusion_shape == "spheres"):
        a_quad = 2.
        b_quad = eps - 2 * e0 - 3. * frac_volume * (eps - e0)
        c_quad = - eps * e0

    # Polder and Van Santen model, modified by de Loor (according to Shokr (1998) simplified by Hoekstra and Capillino (1971))
    # Solution of quadratic equation arising from eqn (18) in Shokr (1998): 'Field Observations and Model Calculations of Dielectric Properties of Arctic Sea Ice in the Microwave C-Band', IEEE.
    elif inclusion_shape == "random_needles":
        a_quad = 1.
        b_quad = eps - e0 - 5. / 3. * frac_volume * (eps - e0)
        c_quad = - eps * (e0 + 1. / 3. * frac_volume * (eps - e0))

    
    return (-b_quad + np.sqrt(b_quad**2 - 4. * a_quad * c_quad)) / (2. * a_quad)

def maxwell_garnett_for_spheres(frac_volume, eps, e0=1):
    """ Calculates effective permittivity using Maxwell-Garnett equation assuming spherical inclusion. This function is essentially an
    optimized version of py:func:`maxwell_garnett`.

"""

    Cplus = eps + 2 * e0
    Cminus = (eps - e0) * frac_volume

    Emg = (Cplus + 2 * Cminus) / (Cplus - Cminus) * e0

    return Emg
def Bohren_and_Huffman_2_components_change(eps,frac_volume,e0=1):
    """Calculates the effective permittivity in the case of a 2-components mixture of spherical inclusions with the Bohren and Huffman model.
    :e_ice : complex dielectric constant of ice
    :e_nonice : complex dielectric constant of non-icy material
    :f : volume fraction of non-icy material (e.g. porosity in the case of vacuum)
    """
    frac_volume = np.asarray(frac_volume)  # Ensure input is an array
    f1 = 1 - frac_volume

    def f(e_matrix, e_inclusion, f0):
        a = f0 * (e_inclusion - e_matrix) / (e_inclusion + 2 * e_matrix)
        return e_matrix * (1 + 3 * a / (1 - a))
    
    # Initialize an array for the effective permittivities
    eps_eff = np.zeros_like(frac_volume, dtype=complex)
    
    # Calculate the effective permittivity for each volume fraction
    for i, f1_i in enumerate(f1):
        if f1_i > 1:
            eps_eff[i] = None  # Invalid case, set to None
        elif f1_i > 0.5:  # Dust matrix
            eps_eff_i = f(e0, eps, 1 - f1_i)
            eps_eff[i] = eps_eff_i.real + 1j * abs(eps_eff_i.imag)
        else:  # Ice matrix
            eps_eff_i = f(eps, e0, f1_i)
            eps_eff[i] = eps_eff_i.real + 1j * abs(eps_eff_i.imag)
    
    return eps_eff






"""A very rough surface.

"""
mean_square_slope=np.array([0.002,0.004,0.005,0.01,0.05,0.065,0.1,0.5,1.0,1.5])
shadow_correction=True

def clip_mu(mu):
    # avoid large zenith angles that causes many troubles
    return np.clip(mu, 0.1, 1)



def diffuse_reflection_matrix(frequency, eps_1, eps_2, mu_s, mu_i, dphi, npol,mss):
    """compute the reflection coefficients for an array of incident, scattered and azimuth angles 
       in medium 1. Medium 2 is where the beam is transmitted.

    :param eps_1: permittivity of the medium where the incident beam is propagating.
    :param eps_2: permittivity of the other medium
    :param mu1: array of cosine of incident angles
    :param npol: number of polarization

    :return: the reflection matrix
"""
    mean_square_slope=mss
    mu_i = np.atleast_1d(clip_mu(mu_i))[np.newaxis, np.newaxis, :]
    mu_s = np.atleast_1d(clip_mu(mu_s))[np.newaxis, :, np.newaxis]
    dphi = np.atleast_1d(dphi)[:, np.newaxis, np.newaxis]
    
    sin_i = np.sqrt(1 - mu_i**2)
    sin_s = np.sqrt(1 - mu_s**2)
    

    cos_phi = np.cos(dphi)
    sin_phi = np.sin(dphi)

    ki = vector3.from_xyz(sin_i, 0, -mu_i)
    ks = vector3.from_xyz(sin_s * cos_phi, sin_s * sin_phi, mu_s)

    # compute the local reflection Fresnel coefficient
    kd = ki - ks   # in principe: *sqrt(eps_1), but in the following it appears everywhere as a ratio

    n = kd / (np.sign(kd.z) * kd.norm)  # EQ 2.1.123 #equivalent to np.vector3(kd_x / kd_z, kd_y / kd_z, 1)

    mu_local = -vector3.dot(n, ki)
    #print("mu_local",len(mu_local),mu_local.shape,(mu_local.max(),mu_local.min()))
    
    
    
    assert(np.all(mu_local >= 0))
    assert(np.all(mu_local <= 1.0001))  # compare with some tolerance
    Rv, Rh, _ = fresnel_coefficients(eps_1, eps_2, clip_mu(mu_local))

    # define polarizations
    hs = vector3.from_xyz(-sin_phi, cos_phi, 0)
    vs = vector3.from_xyz(mu_s * cos_phi, mu_s * sin_phi, -sin_s)

    hi = vector3.from_xyz(0, 1, 0)
    vi = vector3.from_xyz(-mu_i, 0, -sin_i)

    # compute the dot products
    cross_ki_ks_norm = vector3.cross(ki, ks).norm
    colinear = cross_ki_ks_norm < 1e-4
    # avoid warning due to divide error, the colinear case is solved independantly:
    cross_ki_ks_norm[colinear] = 1

    hs_ki = vector3.dot(hs, ki) / cross_ki_ks_norm
    hs_ki[colinear] = -1
    vs_ki = vector3.dot(vs, ki) / cross_ki_ks_norm
    vs_ki[colinear] = 0

    hi_ks = vector3.dot(hi, ks) / cross_ki_ks_norm
    hi_ks[colinear] = 1

    vi_ks = vector3.dot(vi, ks) / cross_ki_ks_norm
    vi_ks[colinear] = 0

    fvv = abs2(hs_ki * hi_ks * Rh + vs_ki * vi_ks * Rv)   # Eqs 2.1.122 in Tsang_tomeIII
    fhh = abs2(vs_ki * vi_ks * Rh + hs_ki * hi_ks * Rv)

    fhv = abs2(vs_ki * hi_ks * Rh - hs_ki * vi_ks * Rv)
    fvh = abs2(hs_ki * vi_ks * Rh - vs_ki * hi_ks * Rv)

    reflection_coefficients = smrt_matrix.zeros((npol, npol, dphi.shape[0], mu_s.shape[1], mu_i.shape[2]))
    reflection_coefficients[0, 0] = fvv
    reflection_coefficients[0, 1] = fvh
    reflection_coefficients[1, 0] = fhv
    reflection_coefficients[1, 1] = fhh
    

    smrt_norm = 1 / (4 * np.pi)  # divide by 4*pi because this is the norm for SMRT

    coef = smrt_norm / (2 *  mean_square_slope) / mu_i * kd.norm2**2 / kd.z**4 * \
        np.exp(-(kd.x**2 + kd.y**2) / (2 * kd.z**2 * mean_square_slope))  # Eq. 2.1.124


    if shadow_correction:
        
        backward = dphi == np.pi
        higher_thetas = mu_s <= mu_i
        zero_i = backward & higher_thetas
        zero_s = backward & ~higher_thetas
        # this hack to avoid division-by-zero is safe, because the shadow_function is only important for large angles
        sin_i[sin_i < 1e-3] = 1e-3
        sin_s[sin_s < 1e-3] = 1e-3

        s = 1 / (1 + (~zero_i) * shadow_function(mean_square_slope, mu_i / sin_i) +
                 (~zero_s) * shadow_function(mean_square_slope, mu_s / sin_s))
        coef *= s

    return reflection_coefficients * coef


def diffuse_transmission_matrix(frequency, eps_1, eps_2, mu_t, mu_i, dphi, npol,mss):
    """compute the transmission coefficients for an array of incident, scattered and azimuth angles
       in medium 1. Medium 2 is where the beam is transmitted.

    :param eps_1: permittivity of the medium where the incident beam is propagating.
    :param eps_2: permittivity of the other medium
    :param mu_i: array of cosine of incident angles
    :param mu_t: array of cosine of transmitted wave angles
    :param npol: number of polarization

    :return: the transmission matrix
"""
    mean_square_slope=mss
    n_2 = np.sqrt(eps_2)
    n_1 = np.sqrt(eps_1)

    eta1_eta = n_1 / n_2  # eta1 is the impedance in medium 2 and eta in medium 1. Impedance is sqrt(permeability/permittivity)

    if abs(eta1_eta - 1) < 1e-6:
        print(abs(eta1_eta - 1))
        raise NotImplementedError("the case of successive layers with identical index (%g) is not implemented" % n_2)
        return 1 / (4 * np.pi)   # return the identity matrix. The coef is to be checked.

    mu_i = np.atleast_1d(clip_mu(mu_i))[np.newaxis, np.newaxis, :]
    mu_t = np.atleast_1d(clip_mu(mu_t))[np.newaxis, :, np.newaxis]
    dphi = np.atleast_1d(dphi)[:, np.newaxis, np.newaxis]

    sin_i = np.sqrt(1 - mu_i**2)
    sin_t = np.sqrt(1 - mu_t**2)
    
    
    cos_phi = np.cos(dphi)
    sin_phi = np.sin(dphi)

    ki = vector3.from_xyz(sin_i, 0, -mu_i)
    kt = vector3.from_xyz(sin_t * cos_phi, sin_t * sin_phi, -mu_t)

    # compute the local transmission Fresnel coefficient
    ktd = ki * n_1.real - kt * n_2.real   # Eq 2.1.87

    n = ktd / (np.sign(ktd.z) * ktd.norm)  # Eq 2.1.128

    n_kt = -vector3.dot(n, kt)
    n_ki = -vector3.dot(n, ki)

    # compute Fresnel coefficients at stationary point
    Rh = (n_1.real * n_ki - n_2.real * n_kt) / (n_1.real * n_ki + n_2.real * n_kt)  # Eq. 2.1.132a
    Rv = (n_2.real * n_ki - n_1.real * n_kt) / (n_2.real * n_ki + n_1.real * n_kt)  # Eq. 2.1.132b

    no_compatible_slopes = (n_kt < 0) | (n_ki < 0)

    Rh[no_compatible_slopes] = -1
    Rv[no_compatible_slopes] = -1

    # define polarizations
    ht = vector3.from_xyz(-sin_phi, cos_phi, 0)
    vt = vector3.from_xyz(-mu_t * cos_phi, -mu_t * sin_phi, -sin_t)

    hi = vector3.from_xyz(0, 1, 0)
    vi = vector3.from_xyz(-mu_i, 0, -sin_i)

    # compute the cosines
    cross_ki_kt_norm = vector3.cross(ki, kt).norm
    colinear = cross_ki_kt_norm < 1e-4
    # avoid warning due to divide error, the colinear case is solved independantly:
    cross_ki_kt_norm[colinear] = 1

    ht_ki = vector3.dot(ht, ki) / cross_ki_kt_norm
    ht_ki[colinear] = -1  # checked with sympy

    vt_ki = vector3.dot(vt, ki) / cross_ki_kt_norm
    vt_ki[colinear] = 0  # checked with sympy

    hi_kt = vector3.dot(hi, kt) / cross_ki_kt_norm
    hi_kt[colinear] = 1    # checked with sympy
    vi_kt = vector3.dot(vi, kt) / cross_ki_kt_norm
    vi_kt[colinear] = 0    # checked with sympy

    Wvv = abs2(ht_ki * hi_kt * (1 + Rh) + vt_ki * vi_kt * (1 + Rv) * eta1_eta)   # Eqs 2.1.130 in Tsang_tomeIII
    Whh = abs2(vt_ki * vi_kt * (1 + Rh) + ht_ki * hi_kt * (1 + Rv) * eta1_eta)

    Whv = abs2(-vt_ki * hi_kt * (1 + Rh) + ht_ki * vi_kt * (1 + Rv) * eta1_eta)
    Wvh = abs2(ht_ki * vi_kt * (1 + Rh) - vt_ki * hi_kt * (1 + Rv) * eta1_eta)

    transmission_coefficients = smrt_matrix.zeros((npol, npol, dphi.shape[0], mu_t.shape[1], mu_i.shape[2]))

    transmission_coefficients[0, 0] = Wvv
    transmission_coefficients[0, 1] = Wvh
    transmission_coefficients[1, 0] = Whv
    transmission_coefficients[1, 1] = Whh

    smrt_norm = 1 / (4 * np.pi)   # SMRT requires scattering coefficient / 4 * pi

    coef = smrt_norm * 2 * eps_2 * ktd.norm2 * n_kt**2 / (eta1_eta * mean_square_slope * mu_i * ktd.z**4) * \
        np.exp(-(ktd.x**2 + ktd.y**2) / (2 * ktd.z**2 * mean_square_slope))   # Eq. 2.1.130   NB: k1^2 -> eps_2

    if shadow_correction:
        # this hack to avoid division-by-zero is safe, because the shadow_function is only important for large angles
        sin_i[sin_i < 1e-3] = 1e-3
        sin_t[sin_t < 1e-3] = 1e-3
        s = 1 / (1 + shadow_function(mean_square_slope, mu_i / sin_i) + shadow_function(mean_square_slope, mu_t / sin_t))
        coef *= s
    
    return transmission_coefficients * coef.real

def reflection_integrand_for_energy_conservation_test(frequency, eps_1, eps_2, mu_s, mu_i, dphi,mean_square_slope):
    """function relevant to compute energy conservation. See p87 in Tsang_tomeIII.
"""
    mu_i = np.atleast_1d(clip_mu(mu_i))[np.newaxis, np.newaxis, :]
    mu_s = np.atleast_1d(clip_mu(mu_s))[np.newaxis, :, np.newaxis]
    dphi = np.atleast_1d(dphi)[:, np.newaxis, np.newaxis]

    sin_i = np.sqrt(1 - mu_i**2)
    sin_s = np.sqrt(1 - mu_s**2)

    cos_phi = np.cos(dphi)
    sin_phi = np.sin(dphi)

    ki = vector3.from_xyz(sin_i, 0, -mu_i)
    ks = vector3.from_xyz(sin_s * cos_phi, sin_s * sin_phi, mu_s)

    # compute the local reflection Fresnel coefficient
    kd = ki - ks   # in principe: *sqrt(eps_1), but in the following it appears everywhere as a ratio

    n = kd / (np.sign(kd.z) * kd.norm)  # EQ 2.1.223 #equivalent to np.vector3(kd_x / kd_z, kd_y / kd_z, 1)

    mu_local = -vector3.dot(n, ki)

    Rv, Rh, _ = fresnel_coefficients(eps_1, eps_2, mu_local)

    # define polarizations
    hi = vector3.from_xyz(0, 1, 0)
    vi = vector3.from_xyz(-mu_i, 0, -sin_i)

    hi_ks = vector3.dot(hi, ks)
    vi_ks = vector3.dot(vi, ks)




    coef = 1 / (2 * np.pi * mean_square_slope) * kd.norm2**2 / (4 * mu_i * vector3.cross(ki, ks).norm2 * kd.z**4) * \
        np.exp(- (kd.x**2 + kd.y**2) / (2 * kd.z**2 * mean_square_slope))  # Eq. 2.1.124
    #print("reflection_integrand_for_energy_conservation_test",(coef * (hi_ks**2 * abs2(Rh) + vi_ks**2 * abs2(Rv))).shape)
    #print("reflection_integrand_for_energy_conservation_test",len(coef * (hi_ks**2 * abs2(Rh) + vi_ks**2 * abs2(Rv))))
    return coef * (hi_ks**2 * abs2(Rh) + vi_ks**2 * abs2(Rv)), \
        coef * (vi_ks**2 * abs2(Rh) + hi_ks**2 * abs2(Rv))

def transmission_integrand_for_energy_conservation_test(frequency, eps_1, eps_2, mu_t, mu_i, dphi,mean_square_slope):
    """function relevant to compute energy conservation. See p87 in Tsang_tomeIII.
"""
    n_2 = np.sqrt(eps_2)
    n_1 = np.sqrt(eps_1)

    mu_i = np.atleast_1d(clip_mu(mu_i))[np.newaxis, np.newaxis, :]
    mu_t = np.atleast_1d(clip_mu(mu_t))[np.newaxis, :, np.newaxis]
    dphi = np.atleast_1d(dphi)[:, np.newaxis, np.newaxis]

    sin_i = np.sqrt(1 - mu_i**2)
    sin_t = np.sqrt(1 - mu_t**2)

    cos_phi = np.cos(dphi)
    sin_phi = np.sin(dphi)

    ki = vector3.from_xyz(sin_i, 0, -mu_i)
    kt = vector3.from_xyz(sin_t * cos_phi, sin_t * sin_phi, -mu_t)

    # compute the local transmission Fresnel coefficient
    ktd = n_1.real * ki - n_2.real * kt   # Eq 2.1.87

    n = ktd / (np.sign(ktd.z) * ktd.norm)  # Eq 2.1.128

    # compute Fresnel coefficients at stationary point
    n_kt = -vector3.dot(n, kt)
    n_ki = -vector3.dot(n, ki)

    Rh = (n_1.real * n_ki - n_2.real * n_kt) / (n_1.real * n_ki + n_2.real * n_kt)  # Eq. 2.1.132a
    Rv = (n_2.real * n_ki - n_1.real * n_kt) / (n_2.real * n_ki + n_1.real * n_kt)  # Eq. 2.1.132b

    no_compatible_slopes = (n_kt < 0) | (n_ki < 0)

    Rh[no_compatible_slopes] = -1
    Rv[no_compatible_slopes] = -1

    # define polarizations

    hi = vector3.from_xyz(0, 1, 0)
    vi = vector3.from_xyz(-mu_i, 0, -sin_i)

    hi_kt = vector3.dot(hi, kt)
    vi_kt = vector3.dot(vi, kt)

    Tv = (hi_kt**2) * (1 - abs2(Rh)) + (vi_kt**2) * (1 - abs2(Rv))
    Th = (vi_kt**2) * (1 - abs2(Rh)) + (hi_kt**2) * (1 - abs2(Rv))

    coef = eps_2.real / (2 * np.pi * mean_square_slope) * ktd.norm2 * n_kt * n_ki  \
        / (mu_i * vector3.cross(ki, kt).norm2 * ktd.z**4) * \
        np.exp(- (ktd.x**2 + ktd.y**2) / (2 * ktd.z**2 * mean_square_slope))   # Eq. 2.1.130 NB: k1^2 -> eps_2

    if shadow_correction:
        sin_i[sin_i < 1e-3] = 1e-3
        sin_t[sin_t < 1e-3] = 1e-3
        s = 1 / (1 + shadow_function(mean_square_slope, mu_i / sin_i) + shadow_function(mean_square_slope, mu_t / sin_t))
        coef *= s
    #print("transmission_integrand_for_energy_conservation_test",(coef * Tv).shape)
    #print("transmission_integrand_for_energy_conservation_test",len(coef * Tv))
    
    return coef * Tv, coef * Th




n_mu = 64+1#512 + 1
n_phi = 256#128


def reflection_coefficients(frequency, eps_1, eps_2, mu_i,mss):
    # for debugging only at this stage
    

    mu = np.linspace(1e-7, 1, n_mu, endpoint=True)
    dphi = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    
    R = diffuse_reflection_matrix(13.78e9, eps_1, eps_2, mu, mu_i, dphi, 2,mss)
    return _integrate_coefficients(mu, dphi, R)

def transmission_coefficients(frequency, eps_1, eps_2, mu_i,mss):
    # for debugging only at this stage
    

    mu = np.linspace(1e-7, 1, n_mu, endpoint=True)
    dphi = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)

    T = diffuse_transmission_matrix(13.78e9, eps_1, eps_2, mu, mu_i, dphi, 2,mss) 
    #Plot this T as radiation pattern
    
    
    return _integrate_coefficients(mu, dphi, T)






def reflection_coefficients_field(frequency, eps_1, eps_2, mu_i,mss):
    # for debugging only at this stage
    

    mu = np.linspace(1e-7, 1, n_mu, endpoint=True)
    dphi = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    
    R = diffuse_reflection_matrix(13.78e9, eps_1, eps_2, mu, mu_i, dphi, 2,mss)
    
    return R.values

def transmission_coefficients_field(frequency, eps_1, eps_2, mu_i,mss):
    # for debugging only at this stage
   

    mu = np.linspace(1e-7, 1, n_mu, endpoint=True)
    dphi = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)

    T = diffuse_transmission_matrix(13.78e9, eps_1, eps_2, mu, mu_i, dphi, 2,mss) 
    
    #Plot this T as radiation pattern
    
    
    return T.values



def _integrate_coefficients(mu, dphi, x):

    # integrate the pola first, then the azimuth and last the mu
    x = x.values.sum(axis=(0, 2))

    # x is not pola_inc, mu_inc
    # return scipy.integrate.simps(x, mu, axis=0) * (dphi[1] - dphi[0])  # use simpson method if n_mu is not 2**n + 1
    return scipy.integrate.romb(x, dx=mu[1] - mu[0], axis=1) * (dphi[1] - dphi[0])

    
def shadow_function(mean_square_slope, cotan):

    # sqrt(1/pi) = 0.5641895835477563

    rel_cotan = cotan / (1.4142135623730951 * np.sqrt(mean_square_slope))  # sqrt(2)*s / mu, Eq. 2.1.154
    return 0.5 * (0.5641895835477563 / rel_cotan * np.exp(-rel_cotan**2) - scipy.special.erfc(rel_cotan))








frequency=13.78e9
theta_i=np.linspace(0,70,14,endpoint=True)
mu_i=np.cos(np.deg2rad(theta_i))

porosities=np.linspace(0.0,0.90,10,endpoint=True)
frac_vol_ice=1-porosities

permittivity=ice_permittivity_Cuzzi_et_al_1980(frequency, fraction_dust, dust_permittivity)
eps_2_mat=polder_van_santen(frac_vol_ice, permittivity)



#eps_2=1.6671082349136#6.0#1.135821460896014#+4.969172846949118e-06j)
T=np.zeros((2,len(eps_2_mat),len(mu_i),len(mean_square_slope)))
R=np.zeros((2,len(eps_2_mat),len(mu_i),len(mean_square_slope)))


T_field=np.zeros((2,n_phi,n_mu,len(mu_i),len(eps_2_mat),len(mean_square_slope)))
R_field=np.zeros((2,n_phi,n_mu,len(mu_i),len(eps_2_mat),len(mean_square_slope)))


#eps_1, eps_2, mu, mu_i, dphi, 2,mss
for ieps_2 in range(len(eps_2_mat)):
    eps_2=eps_2_mat[ieps_2]
    
    for imss in range(len(mean_square_slope)):
        mss=mean_square_slope[imss]
    
        T_field[0,:,:,:,ieps_2,imss],T_field[1,:,:,:,ieps_2,imss]=transmission_coefficients_field(frequency, 1.0, eps_2, mu_i,mss)[0,0],transmission_coefficients_field(frequency, 1.0, eps_2, mu_i,mss)[1,1]
        R_field[0,:,:,:,ieps_2,imss],R_field[1,:,:,:,ieps_2,imss]=reflection_coefficients_field(frequency, 1.0, eps_2, mu_i,mss)[0,0],reflection_coefficients_field(frequency, 1.0, eps_2, mu_i,mss)[1,1]
        T[:,ieps_2,:,imss]=transmission_coefficients(frequency, 1.0, eps_2, mu_i,mss)
        R[:,ieps_2,:,imss]=reflection_coefficients(frequency, 1.0, eps_2, mu_i,mss)

delta=1-R-T

data={"mean_square_slope":mean_square_slope,
      "porosities":porosities,"theta_i":theta_i,
      "R":R,"T":T,"delta":delta,"R_field":R_field,"T_field":T_field,
      }

Save_filepath='/Users/raza/Documents/RT model/SMRT/Outputs/'
filename='R_T_to_check_energy_conservation_saving_R_T_fields_nmu320_nsamples256.npz'
np.savez(Save_filepath+filename, **data)



"""
R and T with theta_i and porosity for one value of mss 
mean_square_slope=np.array([0.005,0.008,0.01,0.06,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0])
theta_i=np.linspace(0,80,80)
"""
idx_mss=8
fig, ax = plt.subplots(figsize=(12, 6))


npol=len(porosities)
num_shades = npol

# Create a linspace from 0 to 1 (representing shades from light to dark)
shades = np.linspace(0.8, 0.2, num_shades)

# Get grayscale shades using the 'gray' colormap
gray_shades = cm.jet(shades)


for iporo in range(len(porosities)):
    poro=round(porosities[iporo],2)

    ax.plot(theta_i, # linestyle='',
            delta[0,iporo,:,idx_mss],
            color=gray_shades[iporo],label=f'{poro}')
    
    ax.plot(theta_i, # linestyle='',
            delta[1,iporo,:,idx_mss],linestyle='dotted',
            color=gray_shades[iporo])
    
  
# ax.plot([],[],color='k',label='$T_{v}$')
# ax.plot([],[],color='k',linestyle='dotted',label='$T_{h}$')
ax.set_yscale('log')
ax.plot([],[],color='k',label='$\Delta_{v}$')
ax.plot([],[],color='k',linestyle='dotted',label='$\Delta_{h}$')

ax.set_xlabel("$\Theta_{i}$", fontsize=18)
# ax.set_ylabel('T', fontsize=18)#_{vv}
ax.set_ylabel('$\Delta$', fontsize=18)#_{vv}

ax.tick_params(labelsize=16)#[0,10,20,30,40,50,60,70,80,90],
#ax.set_title(f'$\phi_{{1}}$ = {poro1[iporo1]}, $\phi_{{2}}$ = {poro2[iporo2]}, $d$ = {d[i_d]} m, ocean depth = {ocean_depth} Km', fontsize=18)
ax.set_title(f'RMS slope, $s^2$  = {round(mean_square_slope[idx_mss],3)}, $\epsilon_{1}$ = 1.0,  \n Shadow correction = {shadow_correction}', fontsize=18)

ax.grid(True, which='both', linestyle='--', linewidth=0.4)

# Add legends
ax.legend(fontsize=16, title_fontsize=16)#title='RMS slope',

# Show plot
plt.tight_layout()
plt.show()




#### R###
fig, ax = plt.subplots(figsize=(12, 6))


npol=len(porosities)
num_shades = npol

# Create a linspace from 0 to 1 (representing shades from light to dark)
shades = np.linspace(0.8, 0.2, num_shades)

# Get grayscale shades using the 'gray' colormap
gray_shades = cm.jet(shades)


for iporo in range(len(porosities)):
    poro=round(porosities[iporo],2)

    ax.plot(theta_i, # linestyle='',
            R[0,iporo,:,idx_mss],
            color=gray_shades[iporo],label=f'{poro}')
    
    ax.plot(theta_i, # linestyle='',
            R[1,iporo,:,idx_mss],linestyle='dotted',
            color=gray_shades[iporo])
    
  
# ax.plot([],[],color='k',label='$T_{v}$')
# ax.plot([],[],color='k',linestyle='dotted',label='$T_{h}$')

ax.plot([],[],color='k',label='$R_{v}$')
ax.plot([],[],color='k',linestyle='dotted',label='$R_{h}$')

ax.set_xlabel("$\Theta_{i}$", fontsize=18)
# ax.set_ylabel('T', fontsize=18)#_{vv}
ax.set_ylabel('$R$', fontsize=18)#_{vv}

ax.tick_params(labelsize=16)#[0,10,20,30,40,50,60,70,80,90],
#ax.set_title(f'$\phi_{{1}}$ = {poro1[iporo1]}, $\phi_{{2}}$ = {poro2[iporo2]}, $d$ = {d[i_d]} m, ocean depth = {ocean_depth} Km', fontsize=18)
ax.set_title(f'RMS slope, $s^2$  = {round(mean_square_slope[idx_mss],3)}, $\epsilon_{1}$ = 1.0,  \n Shadow correction = {shadow_correction}', fontsize=18)

ax.grid(True, which='both', linestyle='--', linewidth=0.4)

# Add legends
ax.legend(fontsize=16, title_fontsize=16)#title='RMS slope',

# Show plot
plt.tight_layout()
plt.show()


#### T###
fig, ax = plt.subplots(figsize=(12, 6))


npol=len(porosities)
num_shades = npol

# Create a linspace from 0 to 1 (representing shades from light to dark)
shades = np.linspace(0.8, 0.2, num_shades)

# Get grayscale shades using the 'gray' colormap
gray_shades = cm.jet(shades)


for iporo in range(len(porosities)):
    poro=round(porosities[iporo],2)

    ax.plot(theta_i, # linestyle='',
            T[0,iporo,:,idx_mss],
            color=gray_shades[iporo],label=f'{poro}')
    
    ax.plot(theta_i, # linestyle='',
            T[1,iporo,:,idx_mss],linestyle='dotted',
            color=gray_shades[iporo])
    
  
# ax.plot([],[],color='k',label='$T_{v}$')
# ax.plot([],[],color='k',linestyle='dotted',label='$T_{h}$')

ax.plot([],[],color='k',label='$T_{v}$')
ax.plot([],[],color='k',linestyle='dotted',label='$T_{h}$')

ax.set_xlabel("$\Theta_{i}$", fontsize=18)
# ax.set_ylabel('T', fontsize=18)#_{vv}
ax.set_ylabel('$T$', fontsize=18)#_{vv}

ax.tick_params(labelsize=16)#[0,10,20,30,40,50,60,70,80,90],
#ax.set_title(f'$\phi_{{1}}$ = {poro1[iporo1]}, $\phi_{{2}}$ = {poro2[iporo2]}, $d$ = {d[i_d]} m, ocean depth = {ocean_depth} Km', fontsize=18)
ax.set_title(f'RMS slope, $s^2$  = {round(mean_square_slope[idx_mss],3)}, $\epsilon_{1}$ = 1.0,  \n Shadow correction = {shadow_correction}', fontsize=18)

ax.grid(True, which='both', linestyle='--', linewidth=0.4)

# Add legends
ax.legend(fontsize=16, title_fontsize=16)#title='RMS slope',

# Show plot
plt.tight_layout()
plt.show()


"""
R/T with theta_i for porosity and RMS slope for one value of theta_i 
mean_square_slope=np.array([0.005,0.008,0.01,0.06,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0])
theta_i=np.linspace(0,80,80)

T=np.zeros((2,len(eps_2_mat),len(mu_i),len(mean_square_slope)))
R=np.zeros((2,len(eps_2_mat),len(mu_i),len(mean_square_slope)))

"""


idx_poro=-1

fig, ax = plt.subplots(figsize=(12, 6))


npol=len(mean_square_slope)
num_shades = npol

# Create a linspace from 0 to 1 (representing shades from light to dark)
shades = np.linspace(0.8, 0.2, num_shades)

# Get grayscale shades using the 'gray' colormap
gray_shades = cm.jet(shades)



for imss in range(len(mean_square_slope)):
    mss=mean_square_slope[imss]
    
    ax.plot(theta_i, 
            R[0,idx_poro,:,imss],# linestyle='',
            
            color=gray_shades[imss],label=f'{round(mss,5)}')#,label=f'{round(mss,2)}'

    
    
  


ax.set_yscale('log')

ax.set_xlabel("$\Theta_{inc}$", fontsize=18)
ax.set_ylabel('$R_{v}$', fontsize=18)#_{vv}

ax.tick_params(labelsize=16)#[0,10,20,30,40,50,60,70,80,90],
#ax.set_title(f'$\phi_{{1}}$ = {poro1[iporo1]}, $\phi_{{2}}$ = {poro2[iporo2]}, $d$ = {d[i_d]} m, ocean depth = {ocean_depth} Km', fontsize=18)
ax.set_title(f'$\phi$ = {round(porosities[idx_poro],2)}, $\epsilon_{1}$ = 1.0,  \n Shadow correction = {shadow_correction}', fontsize=18)#RMS slope, $s^2$  = {mean_square_slope[idx_mss]},
#, $\Theta_{{i}}$ = {round(theta_i[idx_theta],2)},
ax.grid(True, which='both', linestyle='--', linewidth=0.4)

# Add legends
ax.legend(fontsize=16, title_fontsize=16)#title='RMS slope',

# Show plot
plt.tight_layout()
plt.show()



"""
R/T with theta_i for porosity and RMS slope for one value of theta_i 
mean_square_slope=np.array([0.005,0.008,0.01,0.06,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0])
theta_i=np.linspace(0,80,80)

T=np.zeros((2,len(eps_2_mat),len(mu_i),len(mean_square_slope)))
R=np.zeros((2,len(eps_2_mat),len(mu_i),len(mean_square_slope)))

"""


idx_poro=-1

fig, ax = plt.subplots(figsize=(12, 6))


npol=len(mean_square_slope)
num_shades = npol

# Create a linspace from 0 to 1 (representing shades from light to dark)
shades = np.linspace(0.8, 0.2, num_shades)

# Get grayscale shades using the 'gray' colormap
gray_shades = cm.jet(shades)



for imss in range(len(mean_square_slope)):
    mss=mean_square_slope[imss]
    
    ax.plot(theta_i, 
            T[0,idx_poro,:,imss],# linestyle='',
            
            color=gray_shades[imss],label=f'{round(mss,5)}')#,label=f'{round(mss,2)}'

    
    
  


ax.set_yscale('log')

ax.set_xlabel("$\Theta_{inc}$", fontsize=18)
ax.set_ylabel('$T_{v}$', fontsize=18)#_{vv}

ax.tick_params(labelsize=16)#[0,10,20,30,40,50,60,70,80,90],
#ax.set_title(f'$\phi_{{1}}$ = {poro1[iporo1]}, $\phi_{{2}}$ = {poro2[iporo2]}, $d$ = {d[i_d]} m, ocean depth = {ocean_depth} Km', fontsize=18)
ax.set_title(f'$\phi$ = {round(porosities[idx_poro],2)}, $\epsilon_{1}$ = 1.0,  \n Shadow correction = {shadow_correction}', fontsize=18)#RMS slope, $s^2$  = {mean_square_slope[idx_mss]},
#, $\Theta_{{i}}$ = {round(theta_i[idx_theta],2)},
ax.grid(True, which='both', linestyle='--', linewidth=0.4)

# Add legends
ax.legend(fontsize=16, title_fontsize=16)#title='RMS slope',

# Show plot
plt.tight_layout()
plt.show()



"""
R/T with theta_i for porosity and RMS slope for one value of theta_i 
mean_square_slope=np.array([0.005,0.008,0.01,0.06,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0])
theta_i=np.linspace(0,80,80)

T=np.zeros((2,len(eps_2_mat),len(mu_i),len(mean_square_slope)))
R=np.zeros((2,len(eps_2_mat),len(mu_i),len(mean_square_slope)))

"""


idx_poro=-1

fig, ax = plt.subplots(figsize=(12, 6))


npol=len(mean_square_slope)
num_shades = npol

# Create a linspace from 0 to 1 (representing shades from light to dark)
shades = np.linspace(0.8, 0.2, num_shades)

# Get grayscale shades using the 'gray' colormap
gray_shades = cm.jet(shades)



for imss in range(len(mean_square_slope)):
    mss=mean_square_slope[imss]
    
    ax.plot(theta_i, 
            delta[0,idx_poro,:,imss],# linestyle='',
            
            color=gray_shades[imss],label=f'{round(mss,5)}')#,label=f'{round(mss,2)}'

    
    
  


#ax.set_yscale('log')

ax.set_xlabel("$\Theta_{inc}$", fontsize=18)
#ax.set_ylabel('$T_{v}$', fontsize=18)#_{vv}
ax.set_ylabel('$\Delta$', fontsize=18)#_{vv}
ax.tick_params(labelsize=16)#[0,10,20,30,40,50,60,70,80,90],
#ax.set_title(f'$\phi_{{1}}$ = {poro1[iporo1]}, $\phi_{{2}}$ = {poro2[iporo2]}, $d$ = {d[i_d]} m, ocean depth = {ocean_depth} Km', fontsize=18)
ax.set_title(f'$\phi$ = {round(porosities[idx_poro],2)}, $\epsilon_{1}$ = 1.0,  \n Shadow correction = {shadow_correction}', fontsize=18)#RMS slope, $s^2$  = {mean_square_slope[idx_mss]},
#, $\Theta_{{i}}$ = {round(theta_i[idx_theta],2)},
ax.grid(True, which='both', linestyle='--', linewidth=0.4)

# Add legends
ax.legend(fontsize=16, title_fontsize=16)#title='RMS slope',

# Show plot
plt.tight_layout()
plt.show()









# Sigma0 from GO







def backscattering_cross_section(eps2,theta_i,mss):
    n=np.sqrt(eps_2)
    Rv_formula=abs2((n-1)/(n+1))
   
    print(Rv_formula)
    Rv, Rh, _ = fresnel_coefficients(1.0, eps2, 1.)
    print(abs2(Rv),Rh)
    
    # sigma_vv =  (abs2(Rv) / (np.cos(np.deg2rad(theta_i))**4 * 2*mss)) * \
    #     np.exp(-np.tan(np.deg2rad(theta_i)) / (2*mss))#eqn 2.1.126 Tsang 2001
        
        
    sigma_vv =  (Rv_formula / (np.cos(np.deg2rad(theta_i))**4 * 2*mss)) * \
        np.exp(-np.tan(np.deg2rad(theta_i)) / (2*mss))#eqn 2.1.126 Tsang 2001
        
    cot=1/np.tan(np.deg2rad(theta_i))    
    s = 1 / (1 + shadow_function(mss, cot) + shadow_function(mss, cot))
    
    if shadow_correction:
        sigma_vv=sigma_vv*s
        
    return sigma_vv#*s

sigma0=np.zeros((len(eps_2_mat),len(mu_i),len(mean_square_slope)))

for ieps_2 in range(len(eps_2_mat)):
    eps_2=eps_2_mat[ieps_2]
    #print("eps_2",eps_2)
    for imss in range(len(mean_square_slope)):
        mss=mean_square_slope[imss]
    
        sigma0[ieps_2,:,imss] = backscattering_cross_section(eps_2,theta_i,mss)
    


data={"mean_square_slope":mean_square_slope,
      "porosities":porosities,"theta_i":theta_i,
      "sigma0":sigma0,
      }

Save_filepath='/Users/raza/Documents/RT model/SMRT/Outputs/'
filename='Sigma0_from_GO.npz'
np.savez(Save_filepath+filename, **data)

"""
sigma0 with theta_i and porosity for one value of mss 
mean_square_slope=np.array([0.005,0.008,0.01,0.06,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0])
theta_i=np.linspace(0,80,80)
"""
idx_mss=3

fig, ax = plt.subplots(figsize=(12, 6))


npol=len(porosities)
num_shades = npol

# Create a linspace from 0 to 1 (representing shades from light to dark)
shades = np.linspace(0.8, 0.2, num_shades)

# Get grayscale shades using the 'gray' colormap
gray_shades = cm.jet(shades)


for iporo in range(len(porosities)):
    poro=round(porosities[iporo],2)

    ax.plot(theta_i, # linestyle='',
            sigma0[iporo,:,idx_mss],
            color=gray_shades[iporo],label=f'{poro}')
    
    
    
  


ax.set_yscale('log')

ax.set_xlabel("$\Theta_{i}$", fontsize=18)
ax.set_ylabel('$\sigma_{vv}$', fontsize=18)#_{vv}

ax.tick_params(labelsize=16)#[0,10,20,30,40,50,60,70,80,90],
#ax.set_title(f'$\phi_{{1}}$ = {poro1[iporo1]}, $\phi_{{2}}$ = {poro2[iporo2]}, $d$ = {d[i_d]} m, ocean depth = {ocean_depth} Km', fontsize=18)
ax.set_title(f'RMS slope, $s^2$  = {mean_square_slope[idx_mss]}, $\epsilon_{1}$ = 1.0,  \n Shadow correction = {shadow_correction}', fontsize=18)

ax.grid(True, which='both', linestyle='--', linewidth=0.4)

# Add legends
ax.legend(fontsize=16, title_fontsize=16)#title='RMS slope',

# Show plot
plt.tight_layout()
plt.show()




"""
sigma0 with theta_i and porosity for one value of theta_i 
mean_square_slope=np.array([0.005,0.008,0.01,0.06,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0])
theta_i=np.linspace(0,80,80)
"""
idx_theta=10
idx_mss=3


fig, ax = plt.subplots(figsize=(12, 6))


npol=len(porosities)
num_shades = npol

# Create a linspace from 0 to 1 (representing shades from light to dark)
shades = np.linspace(0.8, 0.2, num_shades)

# Get grayscale shades using the 'gray' colormap
gray_shades = cm.jet(shades)




ax.plot(porosities, # linestyle='',
        sigma0[:,idx_theta,idx_mss],
        color=gray_shades[iporo],label=f'{theta_i[idx_theta]}')

    
    
  


#ax.set_yscale('log')

ax.set_xlabel("$\phi$", fontsize=18)
ax.set_ylabel('$\sigma_{vv}$', fontsize=18)#_{vv}

ax.tick_params(labelsize=16)#[0,10,20,30,40,50,60,70,80,90],
#ax.set_title(f'$\phi_{{1}}$ = {poro1[iporo1]}, $\phi_{{2}}$ = {poro2[iporo2]}, $d$ = {d[i_d]} m, ocean depth = {ocean_depth} Km', fontsize=18)
ax.set_title(f'RMS slope, $s^2$  = {mean_square_slope[idx_mss]},$\Theta_{{i}}$ = {round(theta_i[idx_theta],2)}, $\epsilon_{1}$ = 1.0,  \n Shadow correction = {shadow_correction}', fontsize=18)

ax.grid(True, which='both', linestyle='--', linewidth=0.4)

# Add legends
ax.legend(fontsize=16, title_fontsize=16)#title='RMS slope',

# Show plot
plt.tight_layout()
plt.show()



"""
sigma0 with theta_i and porosity and RMS slope for one value of theta_i 
mean_square_slope=np.array([0.005,0.008,0.01,0.06,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0])
theta_i=np.linspace(0,80,80)
"""
idx_theta=10



fig, ax = plt.subplots(figsize=(12, 6))


npol=len(mean_square_slope)
num_shades = npol

# Create a linspace from 0 to 1 (representing shades from light to dark)
shades = np.linspace(0.8, 0.2, num_shades)

# Get grayscale shades using the 'gray' colormap
gray_shades = cm.jet(shades)



for imss in range(len(mean_square_slope)):
    mss=mean_square_slope[imss]
    
    ax.plot(porosities, 
            sigma0[:,idx_theta,imss],# linestyle='',
            
            color=gray_shades[imss],label=f'{round(mss,5)}')#,label=f'{round(mss,2)}'

    
    
  


ax.set_yscale('log')

ax.set_xlabel("$\phi$", fontsize=18)
ax.set_ylabel('$\sigma_{vv}$', fontsize=18)#_{vv}

ax.tick_params(labelsize=16)#[0,10,20,30,40,50,60,70,80,90],
#ax.set_title(f'$\phi_{{1}}$ = {poro1[iporo1]}, $\phi_{{2}}$ = {poro2[iporo2]}, $d$ = {d[i_d]} m, ocean depth = {ocean_depth} Km', fontsize=18)
ax.set_title(f'$\Theta_{{i}}$ = {round(theta_i[idx_theta],2)}, $\epsilon_{1}$ = 1.0,  \n Shadow correction = {shadow_correction}', fontsize=18)#RMS slope, $s^2$  = {mean_square_slope[idx_mss]},

ax.grid(True, which='both', linestyle='--', linewidth=0.4)

# Add legends
ax.legend(fontsize=16, title_fontsize=16)#title='RMS slope',

# Show plot
plt.tight_layout()
plt.show()

    

"""
sigma0 with theta_i and porosity and RMS slope for one value of theta_i 
mean_square_slope=np.array([0.005,0.008,0.01,0.06,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0])
theta_i=np.linspace(0,80,80)
"""
idx_mss=3



fig, ax = plt.subplots(figsize=(12, 6))


npol=len(porosities)
num_shades = npol

# Create a linspace from 0 to 1 (representing shades from light to dark)
shades = np.linspace(0.8, 0.2, num_shades)

# Get grayscale shades using the 'gray' colormap
gray_shades = cm.jet(shades)



for iporo in range(len(porosities)):
    poro=round(porosities[iporo],2)
    
    ax.plot(theta_i, 
            sigma0[iporo,:,idx_mss],# linestyle='',
            
            color=gray_shades[iporo],label=f'{round(poro,2)}')#,label=f'{round(mss,2)}'

    
    
  


ax.set_yscale('log')

ax.set_xlabel("$\Theta_{i}$", fontsize=18)
ax.set_ylabel('$\sigma_{vv}$', fontsize=18)#_{vv}

ax.tick_params(labelsize=16)#[0,10,20,30,40,50,60,70,80,90],
#ax.set_title(f'$\phi_{{1}}$ = {poro1[iporo1]}, $\phi_{{2}}$ = {poro2[iporo2]}, $d$ = {d[i_d]} m, ocean depth = {ocean_depth} Km', fontsize=18)
ax.set_title(f'RMS slope, $s^2$  = {mean_square_slope[idx_mss]}, $\epsilon_{1}$ = 1.0,  \n Shadow correction = {shadow_correction}', fontsize=18)#RMS slope, $s^2$  = {mean_square_slope[idx_mss]},

ax.grid(True, which='both', linestyle='--', linewidth=0.4)

# Add legends
ax.legend(fontsize=16, title_fontsize=16)#title='RMS slope',

# Show plot
plt.tight_layout()
plt.show()

    