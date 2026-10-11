import numpy as np
from datetime import datetime, timezone, timedelta
from phantom.physics.radar import (monostatic_received_power_w, calibrate_sigma0, sigma0_to_beta0,
    sigma0_to_gamma0, slant_range_resolution_m, ground_range_resolution_m,
    stripmap_azimuth_resolution_m, moving_target_azimuth_shift_m, monostatic_doppler_shift_hz)
from phantom.physics.orbit import (KeplerElements, solve_kepler, propagate_kepler, row_acquisition_time,
    geodetic_to_ecef, ecef_to_geodetic, orbit_residuals)
from phantom.physics.geometry import doppler_centroid_hz


def test_radar_equation_and_calibration_chain():
    assert monostatic_received_power_w(100, 10, 10, 0.056, 10, 800_000) > 0
    result=calibrate_sigma0(np.array([100.,25.]),np.array([2.,5.]),noise_sigma0=1.0)
    np.testing.assert_allclose(result,[24.,0.])
    s=np.array([.2,.4]); t=np.deg2rad([30.,45.])
    np.testing.assert_allclose(sigma0_to_beta0(s,t),s/np.sin(t))
    np.testing.assert_allclose(sigma0_to_gamma0(s,t),s/np.cos(t))


def test_resolution_and_moving_target_formulas():
    assert np.isclose(slant_range_resolution_m(20e6), 299_792_458/(40e6))
    assert ground_range_resolution_m(20e6,np.pi/6) > slant_range_resolution_m(20e6)
    assert stripmap_azimuth_resolution_m(12.) == 6.
    assert np.isclose(moving_target_azimuth_shift_m(800_000,7500,5),800_000/7500*5)
    assert np.isclose(monostatic_doppler_shift_hz(10,.056),-20/.056)


def test_kepler_geodesy_row_time_and_residuals():
    epoch=datetime(2026,1,1,tzinfo=timezone.utc)
    e=KeplerElements(7_000_000,.001,np.deg2rad(98),.4,.5,.2,epoch)
    E=solve_kepler(.7,.1)
    assert np.isclose(E-.1*np.sin(E),.7,atol=1e-10)
    pos,vel,ecef=propagate_kepler(e,epoch+timedelta(seconds=20))
    assert pos.shape==vel.shape==ecef.shape==(3,)
    lat,lon,h=np.deg2rad(12.3),np.deg2rad(77.5),100.0
    back=ecef_to_geodetic(geodetic_to_ecef(lat,lon,h))
    np.testing.assert_allclose(back,[lat,lon,h],atol=2e-7)
    t=row_acquisition_time(50,101,epoch,epoch+timedelta(seconds=10))
    assert t==epoch+timedelta(seconds=5)
    assert orbit_residuals(pos,pos)["rmse_m"]==0


def test_doppler_centroid_zero_radial_component():
    # Platform moves perpendicular to sensor-target LOS.
    f=doppler_centroid_hz([0,0,0],[0,10,0],[1000,0,0],.056)
    assert abs(f)<1e-12
