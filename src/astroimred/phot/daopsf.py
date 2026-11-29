import numpy as np
from astropy.modeling import Fittable2DModel, Parameter
from astropy.modeling.fitting import LevMarLSQFitter
from astropy.nddata import Cutout2D
from astropy.table import Table, vstack
from astropy.units import UnitsError
from photutils.psf import SourceGrouper
from scipy.special import erf

__all__ = [
    "dao_nstar_clamp",
    "dao_weight_map",
    "dao_nstar",
    "daophot_concat",
    "IntegratedGaussianPRF",
    "IntegratedGaussian2D",
]


def dao_nstar_clamp(p_old, p_new_raw, p_clamp):
    """The "clamp" for NSTAR routine
    Notes
    -----
    StetsonPB 1987, PASP, 99, 191, p.208
    """
    dp_raw = p_new_raw - p_old
    p_new = p_old + dp_raw / (1 + np.abs(dp_raw) / p_clamp)
    return p_new


def dao_weight_map(data, position, r_fit):
    """The weight for centering routine
    Notes
    -----
    StetsonPB 1987, PASP, 99, 191, p.207
    https://iraf.net/irafhelp.php?val=daopars&help=Help+Page
    https://iraf.readthedocs.io/en/latest/tasks/noao/digiphot/daophot/daopars.html
    """
    x0, y0 = position
    if np.any(np.array(data.shape) > (2 * r_fit + 1)):  # To save CPU
        cut = Cutout2D(
            data=data, position=(x0, y0), size=(2 * r_fit + 1), mode="partial"
        )
        data = cut.data
        x0, y0 = cut.to_cutout_position((x0, y0))

    nx, ny = data.shape[1], data.shape[0]
    yy_data, xx_data = np.mgrid[:ny, :nx]

    # add 1.e-6 to avoid zero division
    distance_map = np.sqrt((xx_data - x0) ** 2 + (yy_data - y0) ** 2) + 1.0e-6
    dist = np.ma.array(data=distance_map, mask=(distance_map > r_fit))
    rsq = dist**2 / r_fit**2
    weight_map = 5.0 / (5.0 + rsq / (1.0 - rsq))
    return weight_map


def dao_nstar(
    data,
    psf,
    position=None,
    r_fit=2,
    flux_init=1,
    sky=0,
    err=None,
    fitter=None,
    full=True,
):
    """
    psf : `~photutils.psf.FittableImageModel`
    """
    if position is None:
        position = ((data.shape[1] - 1) / 2, (data.shape[0] - 1) / 2)

    if err is None:
        err = np.zeros_like(data)
    if fitter is None:
        fitter = LevMarLSQFitter()

    psf_init = psf.copy()
    psf_init.flux = flux_init

    fbox = 2 * r_fit + 1  # fitting box size
    fcut = Cutout2D(data, position=position, size=fbox, mode="partial")  # "fitting" cut
    fcut_err = Cutout2D(err, position=position, size=fbox, mode="partial").data
    fcut_skysub = fcut.data - sky  # Must be sky subtracted before PSF fitting
    pos_fcut_init = fcut.to_cutout_position(position)  # Order of x, y
    psf_init.x_0, psf_init.y_0 = fcut.center_cutout

    dao_weight = dao_weight_map(fcut_skysub, pos_fcut_init, r_fit)
    # astropy gets ``weight`` = 1 / sigma.. strange..
    astropy_weight = np.sqrt(dao_weight.data) / fcut_err
    astropy_weight[dao_weight.mask] = 0

    yy_fit, xx_fit = np.mgrid[: fcut_skysub.shape[1], : fcut_skysub.shape[0]]
    fit = fitter(psf_init, xx_fit, yy_fit, fcut_skysub, weights=dao_weight)
    pos_fit = fcut.to_original_position((fit.x_0, fit.y_0))
    fit.x_0, fit.y_0 = pos_fit

    if full:
        return (fit, pos_fit, fitter, astropy_weight, fcut, fcut_skysub, fcut_err)

    else:
        return fit, pos_fit, fitter


def dao_substar(data, position, fitted_psf, size):
    pass


def daophot_concat(
    filelist,
    crit_separation,
    xcol="x",
    ycol="y",
    table_reader=Table.read,
    reader_kwargs=None,
):
    """Concatenates the DAOPHOT-like results
    filelist : list of path-like
        The list of file paths to be concatenated.
    """
    if reader_kwargs is None:
        reader_kwargs = {}

    tablist = []
    for fpath in filelist:
        tab = table_reader(fpath, **reader_kwargs)
        tablist.append(tab)
    tabs = vstack(tablist)
    if "group_id" in tabs.colnames:
        tabs.remove_column("group_id")
    tabs["id"] = np.arange(len(tabs)) + 1

    tabs[xcol].name = "x_0"
    tabs[ycol].name = "y_0"
    grouper = SourceGrouper(min_separation=crit_separation)
    tabs_g = tabs.copy()
    tabs_g["group_id"] = grouper(tabs_g["x_0"], tabs_g["y_0"])
    tabs_g["x_0"].name = xcol
    tabs_g["y_0"].name = ycol
    return tabs_g


class IntegratedGaussianPRF(Fittable2DModel):
    r"""
    Circular Gaussian model integrated over pixels.

    Because it is integrated, this model is considered a PRF, *not* a PSF (see
    :ref:`psf-terminology` for more about the terminology used here.)

    This model is a Gaussian *integrated* over an area of ``1`` (in units of
    the model input coordinates, e.g., 1 pixel). This is in contrast to the
    apparently similar `astropy.modeling.functional_models.Gaussian2D`, which
    is the value of a 2D Gaussian *at* the input coordinates, with no
    integration. So this model is equivalent to assuming the PSF is Gaussian at
    a *sub-pixel* level.

    Parameters
    ----------
    sigma : float
        Width of the Gaussian PSF.
    flux : float, optional
        Total integrated flux over the entire PSF
    x_0 : float, optional
        Position of the peak in x direction.
    y_0 : float, optional
        Position of the peak in y direction.

    Notes
    -----
    This model is evaluated according to the following formula:

        .. math::

            f(x, y) =
                \frac{F}{4}
                \left[
                {\rm erf} \left(\frac{x - x_0 + 0.5}
                {\sqrt{2} \sigma} \right) -
                {\rm erf} \left(\frac{x - x_0 - 0.5}
                {\sqrt{2} \sigma} \right)
                \right]
                \left[
                {\rm erf} \left(\frac{y - y_0 + 0.5}
                {\sqrt{2} \sigma} \right) -
                {\rm erf} \left(\frac{y - y_0 - 0.5}
                {\sqrt{2} \sigma} \right)
                \right]

    where ``erf`` denotes the error function and ``F`` the total integrated
    flux.

    The only difference from `~photutils.psf.IntegratedGaussianPRF` is that the
    bounding box is 7-sigma, following DAOPHOT ver 4 mathsubs.f/DAOERF
    function.
    """

    flux = Parameter(default=1)
    x_0 = Parameter(default=0)
    y_0 = Parameter(default=0)
    sigma = Parameter(default=1, fixed=True)

    _erf = None

    @property
    def bounding_box(self):
        halfwidth = 7 * self.sigma
        return (
            (int(self.y_0 - halfwidth), int(self.y_0 + halfwidth)),
            (int(self.x_0 - halfwidth), int(self.x_0 + halfwidth)),
        )

    def __init__(
        self,
        sigma=sigma.default,
        x_0=x_0.default,
        y_0=y_0.default,
        flux=flux.default,
        **kwargs,
    ):
        if self._erf is None:
            from scipy.special import erf

            self.__class__._erf = erf

        super().__init__(n_models=1, sigma=sigma, x_0=x_0, y_0=y_0, flux=flux, **kwargs)

    def evaluate(self, x, y, flux, x_0, y_0, sigma):
        """Model function Gaussian PSF model."""
        sqrt2sig = np.sqrt(2) * sigma
        return (
            flux
            / 4
            * (
                (
                    self._erf((x - x_0 + 0.5) / sqrt2sig)
                    - self._erf((x - x_0 - 0.5) / sqrt2sig)
                )
                * (
                    self._erf((y - y_0 + 0.5) / sqrt2sig)
                    - self._erf((y - y_0 - 0.5) / sqrt2sig)
                )
            )
        )


FLOAT_EPSILON = float(np.finfo(np.float32).tiny)

# Note that we define this here rather than using the value defined in
# astropy.stats to avoid importing astropy.stats every time astropy.modeling
# is loaded.
GAUSSIAN_SIGMA_TO_FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))


class IntegratedGaussian2D(Fittable2DModel):
    """Integrate a circular Gaussian over each unit-square pixel.

    Parameters
    ----------
    flux : float, optional
        Total flux over the plane. The default is 1.
    x_mean, y_mean : float, optional
        Centroid in pixels. Integer coordinates are pixel centers.
        Both coordinates default to 0.
    stddev : float, optional
        Standard deviation of the underlying Gaussian in pixels. The default
        is 1.

    Notes
    -----
    Each pixel receives the product of the two one-dimensional Gaussian
    integrals over its edges, multiplied by the total flux. Cropping the
    image removes flux outside the crop.
    """

    flux = Parameter(default=1, description="Total flux of the integrated Gaussian")
    x_mean = Parameter(
        default=0, description="Peak position (along x axis) of Gaussian"
    )
    y_mean = Parameter(
        default=0, description="Peak position (along y axis) of Gaussian"
    )
    stddev = Parameter(default=1, description="Standard deviation of the Gaussian")

    def __init__(
        self,
        flux=flux.default,
        x_mean=x_mean.default,
        y_mean=y_mean.default,
        stddev=None,
        **kwargs,
    ):
        if stddev is None:
            stddev = self.__class__.stddev.default

        # Ensure stddev makes sense if its bounds are not explicitly set.
        # stddev must be non-zero and positive.
        # TODO: Investigate why setting this in Parameter above causes
        #       convolution tests to hang.
        kwargs.setdefault("bounds", {})
        kwargs["bounds"].setdefault("stddev", (FLOAT_EPSILON, None))

        super().__init__(
            flux=flux,
            x_mean=x_mean,
            y_mean=y_mean,
            stddev=stddev,
            **kwargs,
        )

    @property
    def fwhm(self):
        """Gaussian full width at half maximum."""
        return self.stddev * GAUSSIAN_SIGMA_TO_FWHM

    def bounding_box(self, factor=5.5):
        """Return the y and x limits at `factor` standard deviations from the center."""
        a = factor * self.stddev

        return (
            (self.y_mean - a, self.y_mean + a),
            (self.x_mean - a, self.x_mean + a),
        )

    @staticmethod
    def evaluate(x, y, flux, x_mean, y_mean, stddev):
        """Return the flux inside each pixel centered at (x, y)."""
        sqrt2sig = np.sqrt(2) * stddev
        return (
            flux
            / 4
            * (
                (
                    erf((x - x_mean + 0.5) / sqrt2sig)
                    - erf((x - x_mean - 0.5) / sqrt2sig)
                )
                * (
                    erf((y - y_mean + 0.5) / sqrt2sig)
                    - erf((y - y_mean - 0.5) / sqrt2sig)
                )
            )
        )

    @staticmethod
    def fit_deriv(x, y, flux, x_mean, y_mean, stddev):
        """Return pixel-flux derivatives in model parameter order."""
        sqrt2sig = np.sqrt(2) * stddev
        twosigsq = 2 * stddev**2
        # FIXME: dg_dx_mean and dg_dy_mean are wrong by the factor sqrt(2) * stddev.
        # The right factor is flux / (2 * sqrt(2 * pi) * stddev).
        flux_2sqrtpi = flux / (2 * np.sqrt(np.pi))
        x1 = x - x_mean - 0.5
        x2 = x - x_mean + 0.5
        y1 = y - y_mean - 0.5
        y2 = y - y_mean + 0.5
        e_x1_2s_sq = np.exp(-(x1**2) / twosigsq)
        e_x2_2s_sq = np.exp(-(x2**2) / twosigsq)
        e_y1_2s_sq = np.exp(-(y1**2) / twosigsq)
        e_y2_2s_sq = np.exp(-(y2**2) / twosigsq)
        erfxx = erf(x2 / sqrt2sig) - erf(x1 / sqrt2sig)
        erfyy = erf(y2 / sqrt2sig) - erf(y1 / sqrt2sig)

        dg_df = (erfxx * erfyy) / 4
        dg_dx_mean = flux_2sqrtpi * (e_x1_2s_sq - e_x2_2s_sq) * erfyy
        dg_dy_mean = flux_2sqrtpi * (e_y1_2s_sq - e_y2_2s_sq) * erfxx
        dg_dstddev = (
            flux
            / (twosigsq * np.sqrt(2 * np.pi))
            * (
                (x1 * e_x1_2s_sq - x2 * e_x2_2s_sq) * erfyy
                + (y1 * e_y1_2s_sq - y2 * e_y2_2s_sq) * erfxx
            )
        )

        return [dg_df, dg_dx_mean, dg_dy_mean, dg_dstddev]

    @property
    def input_units(self):
        if self.x_mean.unit is None and self.y_mean.unit is None:
            return None
        return {self.inputs[0]: self.x_mean.unit, self.inputs[1]: self.y_mean.unit}

    def _parameter_units_for_data_units(self, inputs_unit, outputs_unit):
        # Note that here we need to make sure that x and y are in the same
        # units otherwise this can lead to issues since rotation is not well
        # defined.
        if inputs_unit[self.inputs[0]] != inputs_unit[self.inputs[1]]:
            raise UnitsError("Units of 'x' and 'y' inputs should match")
        return {
            "x_mean": inputs_unit[self.inputs[0]],
            "y_mean": inputs_unit[self.inputs[0]],
            "stddev": inputs_unit[self.inputs[0]],
            "flux": outputs_unit[self.outputs[0]],
        }
