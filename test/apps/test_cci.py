#  Copyright (c) Brockmann Consult GmbH, 2026.
#  License: MIT

import unittest
from importlib import resources
from typing import Any

import numpy as np
import pandas as pd

from uncertaintyx.apps.ocx import OCI
from uncertaintyx.plot.plots import LinePlot
from uncertaintyx.plot.plots import ScatterPlot
from uncertaintyx.tyx import M


def read_matchup_data(
    package: str, filename: str, preselected: bool = False
) -> dict[str, np.ndarray]:
    """
    Returns the OC CCI sample data table.

    :param package: The package name.
    :param filename: The filename.
    :param preselected: The preselected option.
    :returns: The data table.
    """
    with resources.path(package, filename) as resource:

        def normalize_name(name: str) -> str:
            """Normalizes a given column name"""
            return (
                name.replace("_CenterPixel", "").replace("_mean", "").lower()
            )

        with open(resource) as r:
            df = pd.read_csv(r, sep=";")
            if not preselected:
                pix_names = [
                    c
                    for c in df.columns
                    if c.endswith("CenterPixel") or c == "chlor_a_mean"
                ]
                rrs_names = [
                    c
                    for c in df.columns
                    if c.startswith("Rrs") and c.endswith("CenterPixel")
                ]
                df = df[(df[rrs_names] > 0.0).all(axis=1)]
                df = (
                    df.dropna(subset=pix_names)
                    .drop_duplicates(subset=rrs_names)
                    .reset_index(drop=True)
                )
            cols = {
                normalize_name(name): df[name].to_numpy()
                for name in (
                    df if preselected else (["idx", "lat", "lon"] + pix_names)
                )
            }
    return cols


def owt_sampling(
    table: np.ndarray, n_samples: int, f_min=0.05
) -> tuple[np.ndarray, Any]:
    r"""
    Conducts a Kennard-Stone sampling from a table with OWT class
    membership values :math:`f_k \in [0, 1]` with
    :math:`k \in \{1, ..., K\}`.

    The selected samples exhibit maximum diversity in terms of the
    Hellinger distance in :math:`[0, 1]^{K}.`

    :param table: The OWT table.
    :param n_samples: The number of samples to select.
    :param f_min: The minimum class membership value considered.
    :returns: The selected samples (in terms of table row indices)
        and their soft Gini index.
    """

    def metric(x, y):
        """Returns the unnormalized squared Hellinger distance."""
        return np.sum(np.square(np.sqrt(x) - np.sqrt(y)), axis=1)

    def soft_gini(table):
        """
        Returns the soft Gini coefficient across summed OWT membership
        scores.
        """
        s_cols = np.sort(np.sum(table, axis=0))
        n_cols = s_cols.shape[0]
        i_cols = np.arange(1, n_cols + 1)
        return np.sum((2 * i_cols - n_cols - 1) * s_cols) / (
            n_cols * np.sum(s_cols)
        )

    valid_idx = np.flatnonzero(table.max(axis=1) > f_min)
    table = table[valid_idx]
    n_rows = table.shape[0]
    n_cols = table.shape[1]
    if n_samples >= n_rows:
        return valid_idx, soft_gini(table)

    samples: list[int] = []
    for col in range(n_cols):
        best = int(np.argmax(table[:, col]))
        if table[best, col] > f_min and best not in samples:
            samples.append(best)

    if len(samples) >= n_samples:
        samples = samples[:n_samples]
        return valid_idx[samples], soft_gini(table[samples])

    metrics = np.full(n_rows, np.inf)
    for sample in samples:
        metrics = np.minimum(metrics, metric(table, table[sample]))
    while len(samples) < n_samples:
        next_sample = np.argmax(metrics)
        # noinspection PyTypeChecker
        samples.append(next_sample)
        metrics = np.minimum(metrics, metric(table, table[next_sample]))

    return valid_idx[samples], soft_gini(table[samples])


def gum_uncertainty_budget(
    model: M,
    p: np.ndarray,
    x: np.ndarray,
    u_x: np.ndarray,
    u_p: np.ndarray,
) -> dict[str, np.ndarray]:
    r"""
    Computes the uncertainty budget for a given model
    function.

    Decomposes the total model uncertainty into separate
    contributions (JCGM 100:2008, Sections 5.1–5.2, and
    JCGM 102:2011).

    :param model: Model function.
    :param p: The model parameters :math:`p \in \mathbb{R}^{k}`.
    :param x: The input :math:`X \in \mathbb{R}^{M \times m}`.
    :param u_p: The uncertainty tensor :math:`U(p)`.
    :param u_x: The uncertainty tensor :math:`U(X)`.
    :returns: The uncertainty budget.
    """

    def var(d: int, u: np.ndarray) -> np.ndarray:
        """Returns the variance elements of an uncertainty tensor."""
        if u.ndim - 1 == d:
            return u
        m = np.prod(u.shape[-d:], dtype=int)
        v = np.diagonal(u.reshape(-1, m, m), axis1=-2, axis2=-1)
        return v.reshape(u.shape[:-d])

    d_p = p.ndim
    d_x = x.ndim - 1
    v_x = var(d_x, u_x)

    v_y_var_x_parts = model.lpu_x(p, x, v_x, part=True)
    v_y_tot_x_parts = model.lpu_x(p, x, u_x, part=True)
    v_y_cov_x_parts = v_y_tot_x_parts - v_y_var_x_parts
    v_y_tot_p_parts = model.lpu_p(p, u_p, x, part=True)

    dims_x = tuple(range(-d_x, 0))
    dims_p = tuple(range(-d_p, 0))

    v_y_tot_x = np.sum(v_y_tot_x_parts, axis=dims_x)
    v_y_var_x = np.sum(v_y_var_x_parts, axis=dims_x)
    v_y_cov_x = v_y_tot_x - v_y_var_x
    v_y_tot_p = np.sum(v_y_tot_p_parts, axis=dims_p)
    v_y_tot = v_y_tot_x + v_y_tot_p

    v_y_tot_expanded_x = np.expand_dims(v_y_tot, axis=dims_x)
    v_y_tot_expanded_p = np.expand_dims(v_y_tot, axis=dims_p)

    g = np.sqrt(v_y_tot_x / v_y_var_x)
    """The input error correlation impact factor :math:`\Gamma`."""

    return {
        "v_tot": v_y_tot,
        "share_tot_x": v_y_tot_x / v_y_tot,
        "share_var_x": v_y_var_x / v_y_tot,
        "share_cov_x": v_y_cov_x / v_y_tot,
        "share_tot_p": v_y_tot_p / v_y_tot,
        "share_tot_x_parts": v_y_tot_x_parts / v_y_tot_expanded_x,
        "share_var_x_parts": v_y_var_x_parts / v_y_tot_expanded_x,
        "share_cov_x_parts": v_y_cov_x_parts / v_y_tot_expanded_x,
        "share_tot_p_parts": v_y_tot_p_parts / v_y_tot_expanded_p,
        "gamma": g,
    }


def plot_rrs_distribution(wav: np.ndarray, rrs: np.ndarray):
    """
    Plots the remote sensing reflectance for the selected 1400 samples.
    """
    LinePlot().plot(
        wav,
        rrs[:70],
        xticks="auto",
        xlabel="wavelength (nm)",
        ylabel=r"$R_{\mathrm{rs}}$ (sr$^{-1}$)",
        yrange=(-0.001, 0.031),
        title=r"Remote sensing reflectance distribution (70 samples)",
        savefig="hellinger_rrs_70.png",
    )
    LinePlot().plot(
        wav,
        rrs,
        xticks="auto",
        xlabel="wavelength (nm)",
        ylabel=r"$R_{\mathrm{rs}}$ (sr$^{-1}$)",
        yrange=(-0.001, 0.031),
        title=r"Remote sensing reflectance distribution (1400 samples)",
        savefig="hellinger_rrs.png",
    )


def plot_owt_distribution(cls: np.ndarray, owt: np.ndarray):
    """
    Plots the OWT class membership for the selected 1400 samples.
    """
    LinePlot(style="whitegrid").plot(
        cls,
        np.sqrt(owt[:70]),
        xticks="auto",
        xlabel=r"water class $k$",
        ylabel=r"$\sqrt{w_k}$",
        title=r"Water class distribution (70 samples)",
        markers_only=True,
        savefig="hellinger_owt_70.png",
    )
    LinePlot(style="whitegrid").plot(
        cls,
        np.sqrt(owt),
        xticks="auto",
        xlabel=r"water class $k$",
        ylabel=r"$\sqrt{w_k}$",
        title=r"Water class distribution (1400 samples)",
        markers_only=True,
        savefig="hellinger_owt.png",
    )


def plot_oci_elasticity_vs_chl(
    wav: np.ndarray, chl: np.ndarray, eps: np.ndarray
):
    """
    Plots the OCI elasticity for the selected 1400 samples.
    """
    chl_axis_label = r"$C_{\mathrm{chl}}$ (mg m$^{-3}$)"
    eps_axis_label = (
        r"elasticity "
        r"$\epsilon(C_{\mathrm{chl}}, R_{\mathrm{rs}}(\lambda))$"
    )
    wav_axis_label = r"wavelength $\lambda$ (nm)"

    legend_labels = tuple([rf"$\lambda = {x}$ nm" for x in wav[0]])
    """The legend labels for every channel."""
    eps_squared_sum = np.sum(eps.T**2, axis=0)
    """The sum of squared sensitivities (all channels)."""

    LinePlot().plot(
        wav,
        eps,
        xlabel=wav_axis_label,
        ylabel=eps_axis_label,
        yrange=(-12.0, 12.0),
        title="OCI algorithm",
        xticks="auto",
        savefig="oci_elasticity.png" if True else None,
    )
    ScatterPlot().plot(
        chl,
        eps.T,
        xlabel=chl_axis_label,
        ylabel=eps_axis_label,
        yrange=(-12.0, 12.0),
        labels=legend_labels,
        title="OCI algorithm",
        semilogx=True,
        savefig="oci_elasticity_vs_chl.png" if True else None,
    )
    ScatterPlot().plot(
        chl,
        np.sqrt(eps_squared_sum),
        xlabel=chl_axis_label,
        ylabel=r"elasticity magnitude",
        title="OCI algorithm",
        semilogx=True,
        savefig="oci_elasticity_magnitude_vs_chl.png" if True else None,
    )
    ScatterPlot().plot(
        chl,
        eps.T**2 / eps_squared_sum,
        xlabel=chl_axis_label,
        ylabel=r"relative variance",
        yrange=(-0.05, 1.05),
        labels=legend_labels,
        title="OCI algorithm",
        semilogx=True,
        savefig="oci_variance_relative_vs_chl.png" if True else None,
    )


class UncertaintyBudgetTest(unittest.TestCase):
    """Tests sample selection from an OC CCI matchup data table."""

    preselected = True
    """
    The CCI remote sensing reflectance and IOP samples have already been
    preselected.
    """

    def test_owt_sampling(self):
        """
        Tests the OWT sampling method.
        """
        table = np.array(
            [
                [0.90, 0.00, 0.00],
                [0.00, 0.90, 0.00],
                [0.85, 0.05, 0.00],
                [0.45, 0.45, 0.00],
            ]
        )
        samples, gini = owt_sampling(table, n_samples=3, f_min=0.05)

        self.assertEqual(3, len(samples))
        self.assertEqual(3, len(set(samples)))  # no duplicates
        self.assertEqual(3, samples[2])
        self.assertAlmostEqual(1.0 / 3.0, gini)

    def test_oci_uncertainty_budget(self):
        """
        Illustrates the OCI uncertainty budget method.
        """
        df, owt_names, rrs_names = self.get_samples()

        rrs = df[rrs_names].to_numpy()
        wav = np.broadcast_to(
            np.asarray([[int(name[4:]) for name in rrs_names]]), rrs.shape
        )
        owt = df[owt_names].to_numpy()
        cls = np.broadcast_to(
            np.asarray([[int(name[11:]) for name in owt_names]]), owt.shape
        )

        plot_rrs_distribution(wav, rrs)
        plot_owt_distribution(cls, owt)

        f = OCI()
        x = np.stack(
            [
                wav[:, 1:],
                rrs[:, 1:],
                [[0.05, 0.05, 0.05, 0.10, 0.20]] * rrs[:, 1:],
            ],
            axis=1,
        )
        u_x = np.stack(
            [
                np.broadcast_to(0.0, wav[:, 1:].shape),
                np.asarray([[0.05, 0.05, 0.05, 0.10, 0.20]] * rrs[:, 1:]),
                np.broadcast_to(0.0, rrs[:, 1:].shape),
            ],
            axis=1,
        )
        p = f.prior(preset="OC4_OLCI")
        u_p = np.broadcast_to(0.0, p.shape)

        chl = f.eval(p, x)
        eps = f.eps_x(p, x)

        plot_oci_elasticity_vs_chl(wav[:, 1:], chl, eps[:, 1, :])

        budget = gum_uncertainty_budget(
            f, p, x, np.square(u_x), np.square(u_p)
        )
        self.assertIsNotNone(budget)

    def get_samples(self) -> tuple[Any, list[str], list[str]]:
        """
        Returns the sample data table.
        """
        cols = read_matchup_data(
            "test.apps.resources.cci",
            "matchup_SIN_4km_daily_preselected.csv"
            if self.preselected
            else "matchup_SIN_4km_daily.csv",
            preselected=self.preselected,
        )
        df = pd.DataFrame(cols)
        owt_names = [
            name for name in df.columns if name.startswith("water_class")
        ]
        rrs_names = [name for name in df.columns if name.startswith("rrs")]
        owt_table = df[owt_names].to_numpy()
        idx_table, gini = owt_sampling(owt_table, n_samples=1400)
        """
        Selected sample indices and the gini index.
        
        We do not need to sample from the preselected samples, but
        we want the gini index, which we use as a hash to test.
        """
        self.assertAlmostEqual(0.446, gini, places=3)

        df = df.iloc[idx_table].copy()
        """The data frame of selected samples."""
        self.assertEqual(1400, len(df))

        if not self.preselected:
            df.to_csv(
                "matchup_SIN_4km_daily_preselected.csv",
                sep=";",
                index=False,
                float_format="%.8g",
            )

        return df, owt_names, rrs_names


if __name__ == "__main__":
    unittest.main()
