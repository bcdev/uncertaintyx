#  Copyright (c) Brockmann Consult GmbH, 2026.
#  License: MIT
"""
This module provides functions and empirical model functions used on
ESA's Phytoplankton CCI project.
"""

import jax.numpy as jnp
import numpy as np

from .ocx import OCI
from ..m.jax import ToM

__all__ = ["Maranon", "MaranonOCI"]


class Maranon(ToM):
    r"""
    The Maranon et al. (2014) phytoplankton biomass model:

    .. math::
        y = x^{a} \times 10^{b}

    Computes phytoplankton biomass concentration from a given
    chlorophyll concentration. For details refer to:

    Marañón et al. (2014). Resource Supply Overrides Temperature
    as a Controlling Factor of Marine Phytoplankton Growth.
    https://doi.org/10.1371/journal.pone.0099312.
    """

    def __init__(self, as_log10: bool = False):
        """
        Creates a new model function instance.

        :param as_log10: To return the logarithmic biomass concentration.
        """

        def f(p, x):
            r"""
            The phytoplankton biomass model function.

            :param p: The parameters :math:`p = (a, b)`.
            :param x: The chlorophyll concentration :math:`x` (mg m-3).
            :returns: The phytoplankton biomass :math:`y` (mg C m-3).
            """
            a, b = p
            y = jnp.power(x, a) * 10.0**b
            return jnp.log10(y) if as_log10 else y

        super().__init__(f)

    def prior(
        self,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
        preset: str | None = None,
    ) -> np.ndarray:
        return np.asarray([0.89, 1.79])


class MaranonOCI(ToM):
    """
    Concatenation of the Maranon et al. (2014) phytoplankton biomass
    model and the OCI chlorophyll algorithm.
    """

    def __init__(self, as_log10: bool = False):
        """
        Creates a new model function instance.

        :param as_log10: To return the logarithmic biomass concentration.
        """

        oc = OCI()
        pc = Maranon(as_log10)

        def f(p, x):
            """
            Returns the phytoplankton biomass (mg C m-3).
            """
            return pc.f(p[-2:], oc.f(p[:-2], x))

        super().__init__(f)
        self.oc: ToM = oc
        self.pc: ToM = pc

    def prior(
        self,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
        preset: str | None = None,
    ) -> np.ndarray:
        return np.concatenate((self.oc.prior(x, y, preset), self.pc.prior()))
