#  Copyright (c) Brockmann Consult GmbH, 2026.
#  License: MIT

import unittest
from importlib import resources

import numpy as np
import pandas as pd


def read_matchup_data(package: str, filename: str) -> dict[str, np.ndarray]:
    """
    Returns the OC CCI sample data table.

    :param package: The package name.
    :param filename: The filename.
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
            rrs_names = [
                c
                for c in df.columns
                if c.startswith("Rrs") and c.endswith("CenterPixel")
            ]
            pix_names = [
                c
                for c in df.columns
                if c.endswith("CenterPixel") or c == "chlor_a_mean"
            ]
            df = (
                df.dropna(subset=pix_names)
                .drop_duplicates(subset=rrs_names)
                .reset_index(drop=True)
            )
            cols = {
                normalize_name(name): df[name].to_numpy()
                for name in ["idx", "lat", "lon"] + pix_names
            }
    return cols


def owt_sampling(
    table: np.ndarray, sample_count: int, f_min=0.05
) -> np.ndarray:
    r"""
    Conducts a Kennard-Stone sampling from a table with OWT class
    membership values :math:`f_k \in [0, 1]` with
    :math:`k \in \{1, ..., K\}`.

    The selected samples exhibit maximum diversity in terms of the
    Hellinger distance in :math:`[0, 1]^{K}.`

    :param table: The OWT table.
    :param sample_count: The number of samples.
    :param f_min: The minimum class membership value considered.
    :returns: The selected samples (in terms of table row indices).
    """

    def metric(x, y):
        """Returns the unnormalized squared Hellinger distance."""
        return np.sum((np.sqrt(x) - np.sqrt(y)) ** 2, axis=1)

    row_count = table.shape[0]
    col_count = table.shape[1]
    if sample_count >= row_count:
        return np.arange(row_count)

    samples: list[int] = []
    for col in range(col_count):
        best = int(np.argmax(table[:, col]))
        if table[best, col] > f_min and best not in samples:
            samples.append(best)

    if len(samples) >= sample_count:
        return np.array(samples[:sample_count])

    metrics = np.full(row_count, np.inf)
    for sample in samples:
        metrics = np.minimum(metrics, metric(table, table[sample]))
    while len(samples) < sample_count:
        next_sample = int(np.argmax(metrics))
        samples.append(next_sample)
        metrics = np.minimum(metrics, metric(table, table[next_sample]))

    return np.array(samples)


class SamplingTest(unittest.TestCase):
    """Selects samples from a matchup data table."""

    def test_kennard_stone_hellinger_selection(self):
        table = np.array(
            [
                [0.90, 0.00, 0.00],
                [0.00, 0.90, 0.00],
                [0.85, 0.05, 0.00],
                [0.45, 0.45, 0.00],
            ]
        )
        samples = owt_sampling(table, sample_count=3, f_min=0.05)

        self.assertEqual(3, len(samples))
        self.assertEqual(3, len(set(samples)))  # no duplicates
        self.assertEqual(3, samples[2])

    @unittest.skip
    def test_sampling(self):
        cols = read_matchup_data(  # noqa : N806
            "test.apps.resources.cci", "matchup_SIN_4km_daily.csv"
        )
        df = pd.DataFrame(cols)
        owt_names = [c for c in df.columns if c.startswith("water_class")]
        owt_table = df[owt_names].to_numpy()
        selection = owt_sampling(owt_table, sample_count=1400)

        df_1400 = df.iloc[selection].copy()
        self.assertEqual(1400, len(df_1400))
        df_1400 = df_1400.sort_values(by=["idx"])
        df_1400.to_csv("matchup_SIN_4km_daily_1400.csv", index=False, sep=";")


if __name__ == "__main__":
    unittest.main()
