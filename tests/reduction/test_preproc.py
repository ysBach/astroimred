import numpy as np
import pandas as pd
import pytest
from astropy.nddata import CCDData

import astroimred.reduction as imred


def test_unimplemented_helpers_raise():
    """Placeholder helpers should fail explicitly."""
    with pytest.raises(NotImplementedError):
        imred.preproc.scancor(CCDData(np.ones((3, 3)), unit="adu"))
    with pytest.raises(NotImplementedError):
        imred.preproc.illumcor(CCDData(np.ones((3, 3)), unit="adu"))


def test_array_calibration_frames_and_zero_science_exposure():
    science = CCDData(np.full((2, 2), 10.0), unit="adu", header={"EXPTIME": 60})
    master = np.array([[1, 2], [3, 4]], dtype=np.uint16)
    np.testing.assert_array_equal(
        imred.preproc.biascor(science, master).data, 10.0 - master
    )
    dark = imred.preproc.darkcor(
        science, master, dark_scale=True, exptime_data=0, exptime_dark=2
    )
    np.testing.assert_array_equal(dark.data, science.data)
    flat = imred.preproc.flatcor(science, master, flat_norm_value=None)
    np.testing.assert_allclose(flat.data, 10.0 * master.mean() / master)
    np.testing.assert_array_equal(master, [[1, 2], [3, 4]])


@pytest.mark.parametrize(
    "dtype, data, master, work_dtype",
    [
        (np.uint16, 5, 10, np.float32),
        (np.int16, 30000, -30000, np.float32),
        (np.int32, 2**31 - 1, -(2**31), np.float64),
    ],
)
def test_integer_calibration_frames_do_not_wrap(dtype, data, master, work_dtype):
    science = CCDData(np.full((2, 2), data, dtype=dtype), unit="adu")
    frame = np.full((2, 2), master, dtype=dtype)
    for result in (
        imred.preproc.biascor(science, frame),
        imred.preproc.darkcor(science, frame),
        imred.preproc.frincor(science, frame),
    ):
        np.testing.assert_array_equal(result.data, data - master)
        assert result.data.dtype == work_dtype
    scaled = imred.preproc.frincor(science, frame, fringe_scale=2)
    np.testing.assert_array_equal(scaled.data, data - 2 * master)
    np.testing.assert_array_equal(science.data, data)


def test_ccdred_integer_frames_do_not_wrap_and_float_frames_keep_dtype():
    uint_science = CCDData(np.full((2, 2), 5, dtype=np.uint16), unit="adu")
    mbias = CCDData(np.full((2, 2), 10, dtype=np.uint16), unit="adu")
    reduced = imred.preproc.ccdred(uint_science, mbias=mbias)
    np.testing.assert_array_equal(reduced.data, -5)

    float_science = CCDData(np.full((2, 2), 5, dtype=np.float32), unit="adu")
    frame = np.full((2, 2), 10, dtype=np.float32)
    for func in (imred.preproc.biascor, imred.preproc.frincor):
        assert func(float_science, frame).data.dtype == np.float32
        assert func(uint_science, frame).data.dtype == np.float32


class TestBiasCor:
    """Tests for `~imred.preproc.biascor` function."""

    def test_bias_subtraction(self):
        """Test simple bias subtraction."""
        data = np.ones((10, 10)) * 100
        bias = np.ones((10, 10)) * 10
        ccd = CCDData(data, unit="adu")
        mbias = CCDData(bias, unit="adu")

        # Expected: 100 - 10 = 90
        corrected = imred.preproc.biascor(ccd, mbias=mbias)
        np.testing.assert_allclose(corrected.data, 90.0, rtol=1e-6)

    def test_bias_file_input(self, tmp_path):
        """Test bias correction using file path."""
        data = np.ones((5, 5)) * 100
        bias = np.ones((5, 5)) * 10
        ccd = CCDData(data, unit="adu")
        mbias = CCDData(bias, unit="adu")

        bias_path = tmp_path / "mbias.fits"
        mbias.write(bias_path)

        corrected = imred.preproc.biascor(ccd, mbiaspath=bias_path)
        np.testing.assert_allclose(corrected.data, 90.0, rtol=1e-6)


class TestDarkCor:
    """Tests for `~imred.preproc.darkcor` function."""

    def test_dark_subtraction_no_scaling(self):
        """Test dark subtraction without exposure scaling."""
        data = np.ones((10, 10)) * 100
        dark = np.ones((10, 10)) * 5
        ccd = CCDData(data, unit="adu")
        # Ensure header has EXPTIME for logic, though not used if dark_scale=False?
        # Function signature: darkcor(..., exptime_key="EXPTIME", dark_scale=False)
        # Actually dark_scale=False is default. It just subtracts.
        mdark = CCDData(dark, unit="adu")

        corrected = imred.preproc.darkcor(ccd, mdark=mdark, dark_scale=False)
        # Expected: 100 - 5 = 95
        np.testing.assert_allclose(corrected.data, 95.0, rtol=1e-6)

    def test_dark_subtraction_with_scaling(self):
        """Test dark subtraction with exposure time scaling."""
        data = np.ones((10, 10)) * 100
        # Dark frame: current=1.0 e/s, but derived from 10s exposure -> value 10?
        # Usually master dark is normalized or we scale it.
        # Let's say master dark is 5 ADU for 5 sec exposure (1 ADU/s).
        # Target image is 10 sec exposure.
        # Expected dark current = 1 ADU/s * 10s = 10 ADU.

        dark_data = np.ones((10, 10)) * 5
        mdark = CCDData(dark_data, unit="adu")
        mdark.header["EXPTIME"] = 5.0

        ccd = CCDData(data, unit="adu")
        ccd.header["EXPTIME"] = 10.0

        # We need to tell the function to scale.
        corrected = imred.preproc.darkcor(
            ccd, mdark=mdark, dark_scale=True, exptime_key="EXPTIME"
        )

        # Expected: 100 - (5 * 10/5) = 100 - 10 = 90
        np.testing.assert_allclose(corrected.data, 90.0, rtol=1e-6)


class TestFlatCor:
    """Tests for `~imred.preproc.flatcor` function."""

    def test_flat_correction(self):
        """Test simple flat field correction."""
        data = np.ones((10, 10)) * 100
        # Flat: 0.8 to 1.2
        flat_data = np.ones((10, 10))
        flat_data[:, :5] = 0.8
        flat_data[:, 5:] = 1.2
        mflat = CCDData(flat_data, unit="adu")

        ccd = CCDData(data, unit="adu")

        # By default flatcor divides by mflat.
        # It also has flat_norm_value. Default=1.
        # If flat is normalized (mean ~ 1), we just divide.

        corrected = imred.preproc.flatcor(ccd, mflat=mflat, flat_norm_value=1.0)

        np.testing.assert_allclose(corrected.data[:, :5], 125.0, rtol=1e-6)
        np.testing.assert_allclose(corrected.data[:, 5:], 100 / 1.2, rtol=1e-6)


class TestCCDRed:
    """Tests for the main `~imred.preproc.ccdred` wrapper."""

    def test_full_reduction_chain(self, tmp_path):
        """Test bias -> dark -> flat chain via `~imred.preproc.ccdred`."""
        # Setup data
        shape = (10, 10)
        # Raw data: 1000 ADU flat background + signal
        raw_val = 1000.0
        ccd = CCDData(np.ones(shape) * raw_val, unit="adu")
        ccd.header["EXPTIME"] = 10.0

        # Bias: constant 10
        bias_val = 10.0
        mbias = CCDData(np.ones(shape) * bias_val, unit="adu")
        mbias_path = tmp_path / "bias.fits"
        mbias.write(mbias_path)

        # Dark: 1 ADU/s -> 10 ADU for 10s. Master dark 5s -> 5 ADU
        dark_rate = 1.0
        mdark_exptime = 5.0
        mdark = CCDData(np.ones(shape) * dark_rate * mdark_exptime, unit="adu")
        mdark.header["EXPTIME"] = mdark_exptime
        mdark_path = tmp_path / "dark.fits"
        mdark.write(mdark_path)

        # Flat: 2.0 everywhere (just to test normalization/division)
        flat_val = 2.0
        mflat = CCDData(np.ones(shape) * flat_val, unit="adu")
        mflat_path = tmp_path / "flat.fits"
        mflat.write(mflat_path)

        # Expected calculation:
        # 1. Bias subtraction: 1000 - 10 = 990
        # 2. Dark subtraction: 990 - (5 * 10/5) = 990 - 10 = 980
        # 3. Flat correction: 980 / 2.0 = 490 (assuming flat not normalized internally or norm_val=1)
        # Note: ccdred has flat_norm_value default=1.

        reduced = imred.preproc.ccdred(
            ccd,
            mbiaspath=mbias_path,
            mdarkpath=mdark_path,
            mflatpath=mflat_path,
            dark_scale=True,
            exptime_dark=5.0,
            flat_norm_value=1.0,
            verbose_bdf=0,
        )

        np.testing.assert_allclose(reduced.data, 490.0, rtol=1e-6)


class TestRunReducPlan:
    """Tests for `~imred.preproc.run_reduc_plan`."""

    def test_return_ccd_uses_ccdred(self, tmp_path):
        """Test reduction-plan execution returns in-memory CCDs."""
        shape = (5, 5)

        raw = CCDData(np.ones(shape) * 100.0, unit="adu")
        raw.header["EXPTIME"] = 1.0
        raw_path = tmp_path / "raw.fits"
        raw.write(raw_path)

        mbias_path = tmp_path / "bias.fits"
        CCDData(np.ones(shape) * 10.0, unit="adu").write(mbias_path)

        mflat_path = tmp_path / "flat.fits"
        CCDData(np.ones(shape) * 2.0, unit="adu").write(mflat_path)

        plan = pd.DataFrame(
            {
                "file": [raw_path],
                "BIASFRM": [mbias_path],
                "FLATFRM": [mflat_path],
            }
        )

        reduced = imred.preproc.run_reduc_plan(
            plan,
            return_ccd=True,
            fixpix_kw={"priority": None, "verbose": False},
            verbose=False,
        )

        assert len(reduced) == 1
        np.testing.assert_allclose(reduced[0].data, 45.0, rtol=1e-6)

    def test_preload_calibrations_use_lean_load_options(self, monkeypatch, tmp_path):
        """Preloaded calibration frames skip WCS/mask/uncertainty by default."""
        shape = (3, 3)
        raw_path = tmp_path / "raw.fits"
        bias_path = tmp_path / "bias.fits"
        CCDData(np.ones(shape) * 100.0, unit="adu").write(raw_path)
        CCDData(np.ones(shape) * 10.0, unit="adu").write(bias_path)

        calls = []
        original_load_ccd = imred.preproc.load_ccd

        def recording_load_ccd(path, *args, **kwargs):
            calls.append((path, kwargs.copy()))
            return original_load_ccd(path, *args, **kwargs)

        monkeypatch.setattr(imred.preproc, "load_ccd", recording_load_ccd)

        plan = pd.DataFrame({"file": [raw_path], "BIASFRM": [bias_path]})
        imred.preproc.run_reduc_plan(
            plan,
            preload_cals=True,
            return_ccd=True,
            fixpix_kw={"priority": None, "verbose": False},
            verbose=False,
        )

        preload_kwargs = dict(calls)[bias_path]
        assert preload_kwargs["use_wcs"] is False
        assert preload_kwargs["extension_uncertainty"] is None
        assert preload_kwargs["extension_mask"] is None
