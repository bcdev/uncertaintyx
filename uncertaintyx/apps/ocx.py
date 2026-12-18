#  Copyright (c) Brockmann Consult GmbH, 2026.
#  License: MIT
"""
Empirical model functions for NASA Ocean Colour algorithms. Refer to the
Algorithm Publication Tool (https://doi.org/10.5067/JCQB8QALDOYD).

Refer to McKinna et al. (2019, https://doi.org/10.3389/feart.2019.00176)
for propagating radiometric data uncertainties through NASA Ocean Colour
algorithms.

Further references:

Hu et al. (2019). Improving Satellite Global Chlorophyll a Data
Products Through Algorithm Refinement and Data Recovery. Journal
of Geophysical Research: Oceans, 124(3), 1524-1543.
https://doi.org/10.1029/2019JC014941.

O'Reilly and Werdell (2019). Chlorophyll algorithms for ocean
color sensors - OC4, OC5 & OC6. Remote Sensing of Environment,
229, 32-47. https://doi.org/10.1016/j.rse.2019.04.021.
"""

from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from ..m.jax import ToM
from ..math.jax import fuzzy_gt
from ..math.jax import gumbel_uncertainty
from ..math.jax import softmax

__all__ = ["CI", "OCx", "OCI"]


@jax.jit
def blend(bounds, chl_ci, chl_oc):
    """
    Returns a blended chlorophyll concentration.

    The blending is only meaningful if the chlorophyll
    concentration (CI) is within the given bounds.

    :param bounds: The bounds.
    :param chl_ci: The chlorophyll concentration (CI).
    :param chl_oc: The chlorophyll concentration (OCx).
    :returns: The blended chlorophyll concentration.
    """
    width = bounds[1] - bounds[0]
    ti = bounds[1] - chl_ci
    tx = chl_ci - bounds[0]
    return (chl_ci * ti + chl_oc * tx) / width


@jax.jit
def max_band_ratio(x):
    """
    Returns the maximum band ratio as a tuple of ratio and
    its band index.
    """
    i = jnp.nanargmax(x[:-1])
    b = x[i] / x[-1]
    return b, i


@jax.jit
def max_band_ratio_fuzzy(x):
    """
    Returns the maximum band ratio as a tuple of ratios and
    their probabilistic weights.
    """
    r, u = x
    w = softmax(r[:-1], gumbel_uncertainty(u[:-1]))
    b = jnp.where(w > 0.0, r[:-1], r[-1]) / r[-1]
    return b, w


@jax.jit
def maybe_adjust(g, G, U):  # noqa: N806
    r"""
    Adjusts a remote sensing reflectance in the green
    waveband, if its central wavelength is not within
    :math:`555 \pm 2 \mathrm{nm}`.

    :param g: The central wavelength (nm) of the green waveband.
    :param G: The remote sensing reflectance (sr-1).
    :param U: The remote sensing reflectance uncertainty (sr-1).
    :returns: The adjusted remote sensing reflectance (sr-1).
    """

    def adjust(coefficients):
        """
        Adjusts remote sensing reflectance utilizing fuzzy logic.
        """
        t, a, b, c, d = coefficients
        return fuzzy_gt(t - G, 10.0 ** (a * jnp.log10(G) - b), c * G - d, U)

    coefficients = jnp.asarray(
        [
            [0.001723, 0.986, 0.081495, 1.031, 0.000216],
            [0.001597, 0.988, 0.062195, 1.014, 0.000128],
            [0.001148, 1.023, -0.103624, 0.979, -0.000121],
            [0.000891, 1.039, -0.183044, 0.971, -0.000170],
        ]
    )
    return jnp.where(
        g < 547.5,
        adjust(coefficients[0]),
        jnp.where(
            g < 553.0,
            adjust(coefficients[1]),
            jnp.where(
                g > 562.5,
                adjust(coefficients[3]),
                jnp.where(
                    g > 557.0,
                    adjust(coefficients[2]),
                    G,
                ),
            ),
        ),
    )


class CI(ToM):
    """
    The differentiable ocean colour chlorophyll index (∂CI) model function.

    The nearest wavebands to 443, 555, and 670 nm are used for the blue,
    green, and red, respectively, for all sensors.
    """

    def __init__(self):
        """Creates a new model function instance."""

        def f(p, x):
            r"""
            The model function.

            Let :math:`p = (a_0, a_1) \in \mathbb{R}^{2}` be the model
            parameters and let :math:`\lambda = (\lambda_\mathrm{b},
            \lambda_\mathrm{g}, \lambda_\mathrm{r}) \in \mathbb{R}^{3}`
            denote the central wavelengths (nm) of wavebands in the
            blue, green and red, respectively. Further let either

            .. math::
                x = (\lambda, R_\mathrm{rs}(\lambda))
                \in \mathbb{R}^{2 \times 3}

            or

            .. math::
                x = (\lambda, R_\mathrm{rs}(\lambda), U_\mathrm{rs}(\lambda))
                \in \mathbb{R}^{3 \times 3}

            with remote sensing reflectance :math:`R_\mathrm{rs}(\lambda)`
            and standard uncertainties :math:`U_\mathrm{rs}(\lambda)` be
            the function inputs. If uncertainties are provided, the green
            band remote sensing reflectance correction uses fuzzy logic.

            :param p: The parameters :math:`p \in \mathbb{R}^{2}`.
            :param x: The inputs :math:`x`.
            :returns: The chlorophyll concentration (mg m-3).
            """
            b = x[0, 0]
            """
            The central wavelength (nm) of the 443 nm proxy waveband.
            """
            g = x[0, 1]
            """
            The central wavelength (nm) of the 555 nm proxy waveband.
            """
            r = x[0, 2]
            """
            The central wavelength (nm) of the 670 nm proxy waveband.
            """
            B = x[1, 0]  # noqa: N806
            """
            The remote sensing reflectance in the 443 nm proxy waveband.
            """
            G = maybe_adjust(  # noqa: N806
                g, x[1, 1], x[2, 1] if x.shape[0] == 3 else 0.0
            )
            """
            The remote sensing reflectance in the 555 nm proxy waveband,
            possibly adjusted to exactly 555 nm.
            """
            R = x[1, 2]  # noqa: N806
            """
            The remote sensing reflectance in the 670 nm proxy waveband.
            """
            a0, a1 = p
            """The parameters."""

            return 10.0 ** (
                a0 + a1 * (G - (B + (R - B) * (555.0 - b) / (r - b)))
            )

        super().__init__(f)

    def prior(
        self,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
        preset: str | None = None,
    ) -> np.ndarray:
        """Returns the OCI default parameter values (Hu et al., 2019)."""
        return np.asarray([-0.4287, 230.47])


class OCx(ToM):
    """
    The differentiable ∂OCx chlorophyll model function.

    The 2-4 nearest wavebands to 412, 443, 490 and 510 nm are used
    for the blue, while the nearest waveband to 555 nm is used for
    the green, for all sensors.
    """

    def __init__(self):
        """Creates a new model function instance."""

        def f(p, x):
            r"""
            The model function.

            Let :math:`p = (p_0, \dots p_4) \in \mathbb{R}^{5}` be the
            model parameters and let :math:`\lambda = (\lambda_1,\dots
            \lambda_\mathrm{m}) \in \mathbb{R}^{m}` denote the central
            wavelengths of :math:`2 \le m-1 \le 4` wavebands in the blue,
            and a single waveband :math:`\lambda_{m}` in the green.
            Further let either

            .. math::
                x = R_\mathrm{rs}(\lambda) \in \mathbb{R}^{m}

            or

            .. math::
                x = (R_\mathrm{rs}(\lambda), U_\mathrm{rs}(\lambda))
                \in \mathbb{R}^{2 \times m}

            with remote sensing reflectance :math:`R_\mathrm{rs}(\lambda)`
            and standard uncertainties :math:`U_\mathrm{rs}(\lambda)`
            quantifying the uncorrelated random component of radiometric
            uncertainty be the function inputs.

            If uncertainties are provided, logarithmic band ratio polynomials
            are combined utilizing fuzzy logic.

            :param p: The parameters :math:`p \in \mathbb{R}^{5}`.
            :param x: The inputs :math:`x`.
            :returns: The chlorophyll concentration (mg m-3).
            """
            if x.ndim == 1:
                b, _ = max_band_ratio(x)
                """
                The band ratio.
                """
                chl = 10.0 ** jnp.polyval(p[::-1], jnp.log10(b))
            else:
                b, w = max_band_ratio_fuzzy(x)
                """
                All band ratios and their probabilistic weights.
                """
                chl = 10.0 ** jnp.dot(w, jnp.polyval(p[::-1], jnp.log10(b)))
            return chl

        super().__init__(f)

    def prior(
        self,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
        preset: Literal[
            "OC3_CZCS",
            "OC4_GOCI",
            "OC4_HAWKEYE",
            "OC4_MERIS",
            "OC3_MODIS",
            "OC4_OCTS",
            "OC4_OLCI",
            "OC4_OCI",
            "OC4_SEAWIFS",
            "OC3_VIIRS20",
            "OC3_VIIRS21",
        ]
        | None = None,
    ) -> np.ndarray:
        """
        Returns the OCX default parameter values for different sensors.

        The default parameter set returned is for SeaWiFS.
        """
        params = [0.32814, -3.20725, 3.22969, -1.36769, -0.81739]
        match preset:
            case "OC3_CZCS":
                params = [0.31841, -4.56386, 8.63979, -8.41411, 1.91532]
            case "OC4_GOCI":
                params = [0.28043, -2.49033, 1.53980, -0.09926, -0.68403]
            case "OC4_HAWKEYE":
                params = [0.32814, -3.20725, 3.22969, -1.36769, -0.81739]
            case "OC4_MERIS":
                params = [0.42487, -3.20974, 2.89721, -0.75258, -0.98259]
            case "OC3_MODIS":
                params = [0.26294, -2.64669, 1.28364, 1.08209, -1.76828]
            case "OC4_OCTS":
                params = [0.54655, -3.51799, 3.39128, -0.91567, -0.97112]
            case "OC4_OLCI":
                params = [0.42540, -3.21679, 2.86907, -0.62628, -1.09333]
            case "OC4_OCI":
                params = [0.32814, -3.20725, 3.22969, -1.36769, -0.81739]
            case "OC4_SEAWIFS":
                params = [0.32814, -3.20725, 3.22969, -1.36769, -0.81739]
            case "OC3_VIIRS20":  # NOAA-20
                params = [0.28153, -2.65472, 1.30882, 1.31521, -2.08622]
            case "OC3_VIIRS21":  # NOAA-21
                params = [0.24765, -2.54926, 1.55323, 0.39485, -1.54632]
            case _:
                pass
        return np.asarray(params)


class OCI(ToM):
    """
    The OCI model function.

    The 2-4 nearest wavebands to 412, 443, 490 and 510 nm are used
    for the blue, while the nearest waveband to 555 nm is used for
    the green, and the nearest waveband to 670 nm is used for the
    red.
    """

    def __init__(self, as_log10: bool = False, b: Literal[0, 1] = 0):
        """
        Creates a new model function instance.

        :param as_log10: To return the logarithmic chlorophyll concentration.
        :param b: The index of the blue waveband near 443 nm.
        """
        ci: ToM = CI()
        """The CI model function."""
        oc: ToM = OCx()
        """The OCx model function."""

        def f(p, x):
            r"""
            The OCI model function.

            Let :math:`p \in \mathbb{R}^{k}, k = 2 + 2 + 5` be the
            model parameters and let :math:`\lambda = (\lambda_1,\dots
            \lambda_\mathrm{m}) \in \mathbb{R}^{m}` denote the central
            wavelengths of :math:`2 \le m-2 \le 4` wavebands in the blue,
            and a single waveband :math:`\lambda_{m-1}` in the green, and
            a single waveband :math:`\lambda_{m}` in the red. Further let
            either

            .. math::
                x = (\lambda, R_\mathrm{rs}(\lambda))
                \in \mathbb{R}^{2 \times m}

            or

            .. math::
                x = (\lambda, R_\mathrm{rs}(\lambda), U_\mathrm{rs}(\lambda))
                \in \mathbb{R}^{3 \times m}

            with remote sensing reflectance :math:`R_\mathrm{rs}(\lambda)`
            and standard uncertainties :math:`U_\mathrm{rs}(\lambda)`
            quantifying the uncorrelated random component of radiometric
            uncertainty be the function inputs.

            :param p: The parameters :math:`p \in \mathbb{R}^{k}`.
            :param x: The inputs :math:`x`.
            :returns: The chlorophyll concentration (mg m-3).
            """

            p_ci, p_oc = p[2:4], p[4:9]
            """
            The CI and OCx parameters.
            """
            x_ci, x_oc = x[:, [b, -2, -1]], jnp.squeeze(x[1:, 0:-1])
            """
            The CI and OCx inputs.
            """
            chl_ci, chl_oc = ci.f(p_ci, x_ci), oc.f(p_oc, x_oc)
            """
            The CI and OCx chlorophyll concentrations.
            """
            chl = jnp.where(
                chl_ci < p[0],
                chl_ci,
                jnp.where(chl_ci > p[1], chl_oc, blend(p, chl_ci, chl_oc)),
            )
            """
            The blended chlorophyll concentration.
            
            Blending occurs when CI is between 0.25 and 0.35 mg m-3,
            creating a continuous handover between CI (low chlorophyll
            specialist) and OCx (baseline). CI acts as regime detector.
            Low CI values favour CI while high CI values favour OCx.
            """
            return jnp.log10(chl) if as_log10 else chl

        super().__init__(f)
        self.ci = ci
        self.oc = oc

    def prior(
        self,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
        preset: Literal[
            "OC3_CZCS",
            "OC4_GOCI",
            "OC4_HAWKEYE",
            "OC4_MERIS",
            "OC3_MODIS",
            "OC4_OCTS",
            "OC4_OLCI",
            "OC4_OCI",
            "OC4_SEAWIFS",
            "OC3_VIIRS20",
            "OC3_VIIRS21",
        ]
        | None = None,
    ) -> np.ndarray:
        """
        Returns the OCI default parameter values.

        Elements ``[0:2]`` refer to the blending, elements ``[2:4]``
        refer to CI, and elements ``[4:9]`` refer to OCx. The default
        OCX parameter set returned is for SeaWiFS.
        """
        return np.concatenate(
            (
                np.asarray([0.25, 0.35]),
                self.ci.prior(x, y),
                self.oc.prior(x, y, preset),
            )
        )
