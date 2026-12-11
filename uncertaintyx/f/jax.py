#  Copyright (c) Brockmann Consult GmbH, 2026.
#  License: MIT
"""
Interface adapters for pure JAX functions.

Adapters employ JAX algorithmic differentiation to compute
derivatives of generic functions.
"""

from typing import Any
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..tyx import F


@jax.jit(static_argnums=(0, 2))
def jac(f: Callable[[Array], Array], x: Array, rev: bool = True) -> Array:
    r"""
    Evaluates the Jacobian :math:`(G_x f)(X)`.

    Let :math:`m, n` be shapes (natural numbers or tuples
    of natural numbers) and let

    .. math::
        f: \mathbb{R}^{m} \to \mathbb{R}^{n}

    be mappable over the batch dimension :math:`M`,
    then:

    :param f: The function :math:`f`.
    :param x: :math:`X \in \mathbb{R}^{M \times m}`.
    :param rev: Use reverse mode.
    :returns: :math:`(G_x f)(X) \in \mathbb{R}^{M \times n \times m}`.
    """
    return jax.vmap(make_jac(f, rev))(x)


@jax.jit(static_argnums=(0, 3, 4))
def lpu(
    d: int, g: Array, u: Array, diag: bool = False, part: bool = False
) -> Array:
    r"""
    Implementation of the law of propagation of uncertainty in
    general tensor form.

    Using Einstein's summation convention and the symmetry of the
    input uncertainty tensor :math:`U`:, the output uncertainty
    tensor reads:

    .. math::
        V_{\dots ij} = G_{\dots ik}U_{\dots lk}G_{\dots jl}

    with multi-indices :math:`k, l \in D \subset \mathbb{N}^d`
    for some :math:`d \in \mathbb{N}`. The summation is taken over
    all :math:`k, l \in D`.

    Under the same notation as :func:`lpu_p`:

    :param d: The number of inner tensor dimensions.
    :param g: Jacobian :math:`G \in \mathbb{R}^{M \times \cdots \times D}`.
    :param u: Tensor :math:`U \in \mathbb{R}^{M \times \cdots \times D}`.
    :param diag: To return only variance elements of :math:`V`.
    :param part: To return separate variance budget parts.
    :returns: Tensor :math:`V \in \mathbb{R}^{M \times \cdots}`.
    """
    return jax.vmap(make_lpu(d, diag, part), in_axes=(0, 0))(g, u)


def make_jac(
    f: Callable[[Array], Array | tuple[Array, Array]],
    rev: bool = True,
    has_aux: bool = False,
) -> Callable[[Array], Array | tuple[Array, Array]]:
    """
    Returns the single-sample Jacobian function.

    :param f: The single-sample function.
    :param rev: Use reverse mode.
    :param has_aux: The function has auxiliary data.
    :returns: The single-sample Jacobian function.
    """
    return (
        jax.jacrev(f, has_aux=has_aux)
        if rev
        else jax.jacfwd(f, has_aux=has_aux)
    )


def make_lpu(
    d: int, diag: bool = False, part: bool = False
) -> Callable[[Array, Array], Array]:
    """
    Returns the law of propagation of uncertainty.

    :param d: The number of inner tensor dimensions.
    :param diag: To return only variance elements.
    :param part: To return separate variance budget parts.
    :returns: The law of propagation of uncertainty.
    """

    def lpu(g: Array, u: Array) -> Array:
        """The law of propagation of uncertainty."""
        dims = tuple(range(-d, 0))
        gu = jnp.tensordot(g, u, (dims, dims)) if u.ndim != d else g * u
        return (
            gu * g
            if part
            else jnp.sum(gu * g, dims)
            if diag
            else jnp.tensordot(gu, g, (dims, dims))
        )

    return lpu


@jax.jit(static_argnums=(0, 2))
def eps(f: Callable[[Array], Array], x: Array, rev: bool = True) -> Array:
    r"""
    Evaluates the elasticity
    :math:`(E_x f)(X) = (f(X))^{-1} (G_x f)(X) X`.

    Under the same notation as :func:`jac`:

    :param f: The function :math:`f`.
    :param x: :math:`X \in \mathbb{R}^{M \times m}`.
    :param rev: Use reverse mode.
    :returns: :math:`(E_x f)(X) \in \mathbb{R}^{M \times n \times m}`.
    """
    return jax.vmap(make_eps(f, rev))(x)


def make_eps(
    f: Callable[[Array], Array], rev: bool = True
) -> Callable[[Array], Array]:
    """
    Returns the single-sample elasticity function.

    :param f: The single-sample function.
    :param rev: Use reverse mode.
    :returns: The single-sample elasticity function.
    """

    jac = make_jac(lambda _x: (_y := f(_x), _y), rev=rev, has_aux=True)

    def eps(x: Array) -> Array:
        """The single-sample elasticity function."""
        d = x.ndim
        g, y = jac(x)
        return (g * x) / jnp.expand_dims(y, axis=tuple(range(-d, 0)))

    return eps


@jax.jit(static_argnums=(0,))
def vec(f: Callable[[Array], Array], x: Array) -> Array:
    r"""
    Evaluates :math:`f(X)`.

    Under the same notation as :func:`jac`:

    :param f: The function :math:`f`.
    :param x: :math:`X \in \mathbb{R}^{M \times m}`.
    :returns: :math:`Y \in \mathbb{R}^{M \times n}`.
    """
    return jax.vmap(f)(x)


def jac_no_jit(  # pragma: no cover
    f: Callable[[Array], Array], x: Array, rev: bool = True
) -> Array:
    """Noncompiled version of :func:`jac` for debugging."""
    return jax.vmap(jax.jacrev(f) if rev else jax.jacfwd(f))(x)


def vec_no_jit(  # pragma: no cover
    f: Callable[[Array], Array], x: Array
) -> Array:
    """Noncompiled version of :func:`vec` for debugging."""
    return jax.vmap(f)(x)


class ToF(F):
    r"""
    Adapts a pure function

    .. math::
        f: \mathbb{R}^{m} \to \mathbb{R}^{n}, \quad
        (x) \mapsto f(x)

    where :math:`m, n` are shapes (natural numbers or tuples
    of natural numbers) to the function interface ``F``.
    """

    def __init__(
        self, f: Callable[[Array], Array], rev: bool = True, jit: bool = True
    ):
        """
        Creates a new instance of this class.

        :param f: The function :math:`f`.
        :param rev: Use reverse mode for the Jacobian.
        :param jit: Switches JIT compilation on and off (for debugging).
        """
        self._f = jax.jit(f) if jit else f
        self._rev = rev
        self._jit = jit

    def eval(self, x: np.ndarray) -> np.ndarray:
        x_ = jnp.asarray(x)
        y_ = vec(self._f, x_) if self._jit else vec_no_jit(self._f, x_)
        return np.asarray(y_)

    def jac(self, x: np.ndarray) -> np.ndarray:
        x_ = jnp.asarray(x)
        g_ = (
            jac(self._f, x_, self._rev)
            if self._jit
            else jac_no_jit(self._f, x_, self._rev)
        )
        return np.asarray(g_)

    def eps(self, x: np.ndarray) -> np.ndarray:
        x_ = jnp.asarray(x)
        e_ = eps(self._f, x_, self._rev)
        return np.asarray(e_)

    def lpu(
        self,
        x: np.ndarray,
        u: np.ndarray,
        diag: bool = False,
        part: bool = False,
    ) -> np.ndarray:
        x_ = jnp.asarray(x)
        u_ = jnp.asarray(u)
        v_ = lpu(x_.ndim - 1, jac(self._f, x_, self._rev), u_, diag, part)
        return np.asarray(v_)

    @property
    def f(self) -> Callable[[Array], Array]:
        return self._f


class Line(ToF):
    """
    A test function.

    The test function is exemplary for linear forward models.
    """

    def __init__(self, a: Any = 1.0, b: Any = 0.0):
        def f(x):
            """The test function."""
            return a * x + b

        super().__init__(f)


class Sphere(ToF):
    """
    A test function.

    The test function has a global minimum at zero.
    """

    def __init__(self):
        def f(x):
            """The test function."""
            return jnp.sum(jnp.square(x))

        super().__init__(f)


class Ellipsoid(ToF):
    """
    A test function.

    The test function has a global minimum at zero.
    All axes are scaled differently.
    """

    def __init__(self):
        def f(x):
            """The test function."""
            m = x.size
            p = jnp.power(1.0e06, jnp.arange(0, m) / (m - 1))
            return jnp.sum(p * jnp.square(x))

        super().__init__(f)


class Cigar(ToF):
    """
    A test function.

    The test function has a global minimum at zero.
    One axis is scaled extremely.
    """

    def __init__(self):
        def f(x):
            """The test function."""
            a = jnp.sum(jnp.square(x[:1]))
            b = jnp.sum(jnp.square(x[1:]))
            return 1.0e06 * a + b

        super().__init__(f)


class Tablet(ToF):
    """
    A test function.

    The test function has a global minimum at zero.
    All but one axes are scaled extremely.
    """

    def __init__(self):
        def f(x):
            """The test function."""
            a = jnp.sum(jnp.square(x[:1]))
            b = jnp.sum(jnp.square(x[1:]))
            return a + 1.0e06 * b

        super().__init__(f)


class Rosenbrock(ToF):
    """
    The Rosenbrock test function.

    The Rosenbrock function has a global and a local minimum.
    """

    def __init__(self):
        def f(x):
            """The Rosenbrock test function."""
            a = jnp.square(x[1:] - jnp.square(x[:-1]))
            b = jnp.square(1.0 - x[:-1])
            return jnp.sum(100.0 * a + b)

        super().__init__(f)


class DifferentPowers(ToF):
    """
    A test function.

    The test function has a global minimum at zero.
    Axes are badly scaled.
    """

    def __init__(self):
        def f(x):
            """The test function."""
            m = x.size
            p = jnp.power(
                jnp.square(x), 1.0 + (5.0 * jnp.arange(0, m)) / (m - 1)
            )
            return jnp.sum(p)

        super().__init__(f)
