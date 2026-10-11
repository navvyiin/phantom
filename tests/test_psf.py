import numpy as np
from phantom.physics.psf import simulate_sar_psf, simulate_dirty_beam, matched_filter, clean_deconvolution, peak_sidelobe_level_db


def test_sar_psf_peak_sidelobes_and_matched_filter():
    psf=simulate_sar_psf(65)
    assert np.isclose(psf.max(),1)
    assert peak_sidelobe_level_db(psf)<0
    image=np.zeros((65,65)); image[32,32]=4*psf[32,32]
    # Construct a target response at the same centre with the PSF kernel.
    image=np.zeros((129,129)); image[32:97,32:97]=4*psf
    response=matched_filter(image,psf)
    assert np.unravel_index(response.argmax(),response.shape)==(64,64)


def test_dirty_beam_and_clean_reduce_residual_for_point_source():
    uv=np.zeros((65,65),complex); uv[::2,::2]=1
    beam=simulate_dirty_beam(uv)
    assert beam.shape==(65,65) and np.isfinite(beam).all()
    psf=simulate_sar_psf(33)
    dirty=np.zeros((65,65)); dirty[16:49,16:49]=5*psf
    result=clean_deconvolution(dirty,psf,gain=.2,threshold=.05,max_iterations=50)
    assert result.components.shape==dirty.shape
    assert np.linalg.norm(result.residual)<np.linalg.norm(dirty)
