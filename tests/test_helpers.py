"""Tests for gtlo.helpers.

Requires stable_baselines to be importable (for the VecEnv import inside
helpers.py).  All tests are marked ``slow`` so CI can skip them when running
without the full TF1/stable-baselines stack.
"""
import csv

import numpy as np
import pytest

# Skip this entire module if stable_baselines is not installed.
pytest.importorskip("stable_baselines", reason="stable_baselines not installed")

from gtlo.helpers import CSVLogger, LinearScalarizer, RewardManipulation, RewardScaler


# ---------------------------------------------------------------------------
# RewardScaler
# ---------------------------------------------------------------------------

class TestRewardScaler:
    def test_scales_array_reward(self):
        scaler = RewardScaler(scale=2.0)
        r = np.array([1.0, 3.0])
        result = scaler.manipulate(r, w=None, done=False)
        np.testing.assert_array_almost_equal(result, np.array([2.0, 6.0]))

    def test_default_scale_is_identity(self):
        scaler = RewardScaler()
        r = np.array([5.0, -2.0])
        np.testing.assert_array_almost_equal(scaler.manipulate(r, w=None, done=True), r)

    def test_scale_zero_returns_zeros(self):
        scaler = RewardScaler(scale=0.0)
        r = np.array([10.0, 10.0])
        np.testing.assert_array_almost_equal(scaler.manipulate(r, w=None, done=False), np.zeros(2))


# ---------------------------------------------------------------------------
# LinearScalarizer
# ---------------------------------------------------------------------------

class TestLinearScalarizer:
    def _make(self, **kwargs):
        defaults = dict(
            min_r=None, max_r=None, clipping=False,
            min_max_scaling=False, scale=None, buffer_rewards=False,
        )
        defaults.update(kwargs)
        return LinearScalarizer(**defaults)

    def test_dot_product_with_weight(self):
        scal = self._make()
        r = np.array([1.0, 2.0])
        w = np.array([0.5, 0.5])
        result = scal.manipulate(r, w, done=True)
        assert result == pytest.approx(1.5)  # sum([0.5, 1.0]) / no scaling

    def test_equal_weights_average(self):
        scal = self._make()
        r = np.array([4.0, 4.0])
        w = np.array([0.5, 0.5])
        assert scal.manipulate(r, w, done=True) == pytest.approx(4.0)

    def test_minmax_normalisation(self):
        scal = LinearScalarizer(
            min_r=np.array([0.0, 0.0]),
            max_r=np.array([10.0, 10.0]),
            clipping=False, min_max_scaling=True,
            scale=1, buffer_rewards=False,
        )
        r = np.array([5.0, 5.0])
        w = np.array([1.0, 0.0])
        # After normalisation: [0.5, 0.5]; dot [1, 0] = 0.5
        assert scal.manipulate(r, w, done=True) == pytest.approx(0.5)

    def test_clipping_clamps_value(self):
        scal = LinearScalarizer(
            min_r=np.array([0.0, 0.0]),
            max_r=np.array([1.0, 1.0]),
            clipping=True, min_max_scaling=True,
            scale=1, buffer_rewards=False,
        )
        r = np.array([5.0, 5.0])   # exceeds max_r
        w = np.array([1.0, 0.0])
        # Clipped to [1.0, 1.0], normalised to [1.0, 1.0]; dot [1, 0] = 1.0
        assert scal.manipulate(r, w, done=True) == pytest.approx(1.0)

    def test_buffer_returns_neutral_until_done(self):
        scal = LinearScalarizer(
            min_r=None, max_r=None, clipping=False,
            min_max_scaling=False, scale=None, buffer_rewards=True,
        )
        r_step = scal.manipulate(np.array([3.0, 4.0]), w=np.array([1.0, 0.0]), done=False)
        # Not done → neutral reward (zeros)
        np.testing.assert_array_almost_equal(r_step, np.zeros(2))

    def test_buffer_accumulates_and_returns_on_done(self):
        scal = LinearScalarizer(
            min_r=None, max_r=None, clipping=False,
            min_max_scaling=False, scale=None, buffer_rewards=True,
        )
        scal.manipulate(np.array([1.0, 2.0]), w=np.array([1.0, 0.0]), done=False)
        scal.manipulate(np.array([1.0, 2.0]), w=np.array([1.0, 0.0]), done=False)
        result = scal.manipulate(np.array([1.0, 2.0]), w=np.array([1.0, 0.0]), done=True)
        # Accumulated: [3.0, 6.0]; dot [1, 0] = 3.0
        assert result == pytest.approx(3.0)

    def test_buffer_resets_after_done(self):
        scal = LinearScalarizer(
            min_r=None, max_r=None, clipping=False,
            min_max_scaling=False, scale=None, buffer_rewards=True,
        )
        scal.manipulate(np.array([5.0, 0.0]), w=np.array([1.0, 0.0]), done=True)
        # Second episode should start fresh
        r0 = scal.manipulate(np.array([1.0, 0.0]), w=np.array([1.0, 0.0]), done=False)
        np.testing.assert_array_almost_equal(r0, np.zeros(2))
        r1 = scal.manipulate(np.array([2.0, 0.0]), w=np.array([1.0, 0.0]), done=True)
        assert r1 == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# CSVLogger
# ---------------------------------------------------------------------------

class TestCSVLogger:
    def test_write_creates_file(self, tmp_path):
        log_path = tmp_path / "log.csv"
        logger = CSVLogger(log_path)
        logger.set_values({"step": 1, "hv": 0.5})
        logger.write_log()
        assert log_path.exists()

    def test_written_row_readable(self, tmp_path):
        log_path = tmp_path / "log.csv"
        logger = CSVLogger(log_path)
        logger.set_values({"step": 42, "hv": 0.99})
        logger.write_log()
        with open(log_path, newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1
        assert rows[0]["step"] == "42"
        assert rows[0]["hv"] == "0.99"

    def test_multiple_rows_appended(self, tmp_path):
        log_path = tmp_path / "log.csv"
        logger = CSVLogger(log_path)
        for i in range(3):
            logger.set_values({"step": i, "hv": float(i) * 0.1})
            logger.write_log()
        with open(log_path, newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 3
        assert rows[2]["step"] == "2"

    def test_schema_evolution_rewrites_header(self, tmp_path):
        """Adding a new column should rewrite the file with an updated header."""
        log_path = tmp_path / "log.csv"
        logger = CSVLogger(log_path)
        logger.set_values({"a": 1})
        logger.write_log()
        logger.set_values({"a": 2, "b": 99})
        logger.write_log()
        with open(log_path, newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2
        assert "b" in rows[0]  # header was extended
        assert rows[1]["b"] == "99"

    def test_set_value_single_key(self, tmp_path):
        log_path = tmp_path / "log.csv"
        logger = CSVLogger(log_path)
        logger.set_value("x", 7)
        logger.write_log()
        with open(log_path, newline="") as f:
            rows = list(csv.DictReader(f))
        assert rows[0]["x"] == "7"

    def test_values_reset_to_none_after_write(self, tmp_path):
        log_path = tmp_path / "log.csv"
        logger = CSVLogger(log_path)
        logger.set_values({"k": 1})
        logger.write_log()
        # After write, existing keys should be reset to None
        assert logger._log_dict["k"] is None
