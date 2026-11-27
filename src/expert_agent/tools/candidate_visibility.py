"""Conditional fixed-aperture visibility descriptors, not grade thresholds."""
import math

VERSION='fixed_aperture_surface_signal_v1'


def surface_signal_descriptor(conditional_snr,pixels,psf_fwhm):
    """SNR / sqrt(aperture area / Gaussian-equivalent PSF beam area).

    This ranks mean visibility under a fixed footprint. Nonuniform noise and
    foreground/morphology assumptions remain; it is not a certified per-beam
    detection significance, intrinsic surface brightness, or physical identity.
    """
    if conditional_snr is None or not math.isfinite(conditional_snr) or pixels<=0 or psf_fwhm<=0:return None
    beam=math.pi/(4*math.log(2))*psf_fwhm**2
    return conditional_snr/math.sqrt(pixels/beam)
