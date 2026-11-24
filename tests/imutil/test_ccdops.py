"""Tests for CCDData manipulation helpers."""

import numpy as np
import pytest
from astropy.nddata import (
    CCDData,
    InverseVariance,
    StdDevUncertainty,
    VarianceUncertainty,
)
from astropy.nddata.utils import PartialOverlapError
from astropy.wcs import WCS

import astroimred as air
from astroimred.imutil import ccdops


def _header_value(header, key):
    value = header[key]
    if isinstance(value, tuple):
        return value[0]
    return value


class TestCcdUtils:
    """Tests for CCD helper module exports."""

    def test_ccd_helpers_have_canonical_modules(self):
        """CCD operations are exposed from ccdops."""
        assert air.imslice is ccdops.imslice
        assert air.imcut is ccdops.imcut
        assert air.cut_ccd is ccdops.cut_ccd
        assert air.bin_ccd is ccdops.bin_ccd
        assert air.set_ccd_attribute is ccdops.set_ccd_attribute

    def test_imcut_trim_centered_cutout(self):
        """imcut returns a centered ndarray cutout without metadata."""
        data = np.arange(100).reshape(10, 10)

        out = ccdops.imcut(data, position=(5, 5), size=(4, 4), mode="trim")

        np.testing.assert_array_equal(out, data[3:7, 3:7])

    def test_imcut_trim_partial_overlap(self):
        """trim mode returns only the overlapping pixels."""
        data = np.arange(100).reshape(10, 10)

        out = ccdops.imcut(data, position=(0, 0), size=(4, 4), mode="trim")

        np.testing.assert_array_equal(out, data[0:2, 0:2])

    def test_imcut_partial_fill(self):
        """partial mode preserves requested shape and fills missing pixels."""
        data = np.arange(100).reshape(10, 10)

        out = ccdops.imcut(
            data, position=(0, 0), size=(4, 4), mode="partial", fill_value=-1
        )

        expected = np.full((4, 4), -1)
        expected[2:4, 2:4] = data[0:2, 0:2]
        np.testing.assert_array_equal(out, expected)

    def test_imcut_strict_rejects_partial_overlap(self):
        """strict mode requires the requested box to be fully in frame."""
        data = np.arange(100).reshape(10, 10)

        with pytest.raises(PartialOverlapError):
            ccdops.imcut(data, position=(0, 0), size=(4, 4), mode="strict")

    def test_imcut_copy_false_returns_view(self):
        """copy=False lets trim/strict callers avoid allocation."""
        data = np.arange(100).reshape(10, 10)

        out = ccdops.imcut(data, position=(5, 5), size=(4, 4), copy=False)

        assert np.shares_memory(out, data)

    def test_imcut_accepts_ccddata_data_only(self):
        """CCDData inputs are accepted, but only the data array is cut."""
        ccd = CCDData(np.arange(100).reshape(10, 10), unit="adu")

        out = ccdops.imcut(ccd, position=(5, 5), size=4)

        assert isinstance(out, np.ndarray)
        np.testing.assert_array_equal(out, ccd.data[3:7, 3:7])

    def test_bin_ccd_uses_xyz_header_keys_for_2d(self):
        """2-D binning should write X/Y binning header cards."""
        ccd = CCDData(np.arange(6 * 8).reshape(6, 8), unit="adu")

        out = ccdops.bin_ccd(ccd, factors=(2, 3), binfunc=np.sum)

        assert out.shape == (2, 4)
        assert _header_value(out.header, "XBINNING") == 2
        assert _header_value(out.header, "YBINNING") == 3
        assert "BINNING1" not in out.header

    def test_bin_ccd_uses_xyz_header_keys_for_3d(self):
        """3-D binning should write X/Y/Z binning header cards."""
        ccd = CCDData(np.arange(4 * 6 * 8).reshape(4, 6, 8), unit="adu")

        out = ccdops.bin_ccd(ccd, factors=(2, 3, 2), binfunc=np.sum)

        assert out.shape == (2, 2, 4)
        assert _header_value(out.header, "XBINNING") == 2
        assert _header_value(out.header, "YBINNING") == 3
        assert _header_value(out.header, "ZBINNING") == 2
        assert "BINNING1" not in out.header

    def test_bin_ccd_uses_numbered_header_keys_for_4d(self):
        """Higher-dimensional binning should write generic numbered cards."""
        ccd = CCDData(np.arange(2 * 3 * 4 * 6).reshape(2, 3, 4, 6), unit="adu")

        out = ccdops.bin_ccd(ccd, factors=(2, 2, 3, 1), binfunc=np.sum)

        assert out.shape == (2, 1, 2, 3)
        assert _header_value(out.header, "BINNING1") == 2
        assert _header_value(out.header, "BINNING2") == 2
        assert _header_value(out.header, "BINNING3") == 3
        assert _header_value(out.header, "BINNING4") == 1
        assert "XBINNING" not in out.header

    def test_bin_ccd_default_is_noop_for_nd_data(self):
        """Default factors should be a no-op for any data dimensionality."""
        ccd = CCDData(np.arange(2 * 3 * 4).reshape(2, 3, 4), unit="adu")

        out = ccdops.bin_ccd(ccd)

        assert out is ccd

    def test_bin_ccd_header_records_effective_none_factor(self):
        """None factors should be recorded as their effective collapse factor."""
        ccd = CCDData(np.arange(4 * 6 * 8).reshape(4, 6, 8), unit="adu")

        out = ccdops.bin_ccd(ccd, factors=(2, 3, None), binfunc=np.sum)

        assert out.shape == (1, 2, 4)
        assert _header_value(out.header, "XBINNING") == 2
        assert _header_value(out.header, "YBINNING") == 3
        assert _header_value(out.header, "ZBINNING") == 4

    def test_bin_ccd_without_header_update_skips_timestamp(self, monkeypatch):
        """No-header binning should avoid unused FITS timestamp work."""
        ccd = CCDData(np.arange(6 * 8).reshape(6, 8), unit="adu")

        def fail_time_now():
            raise AssertionError("Time.now should not be called")

        monkeypatch.setattr(ccdops.Time, "now", fail_time_now)

        out = ccdops.bin_ccd(
            ccd,
            factors=(2, 3),
            binfunc=np.sum,
            update_header=False,
        )

        assert out.shape == (2, 4)

    def test_bin_ccd_simple_input_avoids_full_ccd_copy(self, monkeypatch):
        """Simple CCDData binning should not copy data that will be discarded."""
        ccd = CCDData(np.arange(6 * 8).reshape(6, 8), unit="adu")

        def fail_copy(self):
            raise AssertionError("CCDData.copy should not be called")

        monkeypatch.setattr(CCDData, "copy", fail_copy)

        out = ccdops.bin_ccd(
            ccd,
            factors=(2, 3),
            binfunc=np.sum,
            update_header=False,
        )

        assert out.shape == (2, 4)
        assert out.unit == ccd.unit


def _bin_test_wcs(form):
    """TAN WCS with 0.1 deg pixels: diagonal CDELT, rotated CD, or rotated PC."""
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [10.0, 20.0]
    w.wcs.crpix = [3.3, 2.7]
    rot = np.deg2rad(25)
    matrix = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
    if form == "cd":
        w.wcs.cd = 0.1 * matrix * [-1, 1]
    else:
        w.wcs.cdelt = [-0.1, 0.1]
        if form == "pc":
            w.wcs.pc = matrix
    return w


class TestBinCcdPropagation:
    """bin_ccd must rebin the WCS, the mask, and the uncertainty with the data."""

    @pytest.mark.parametrize("form", ["cdelt", "cd", "pc"])
    @pytest.mark.parametrize("copy", [True, False])
    @pytest.mark.parametrize("trim_end", [False, True])
    def test_wcs_maps_output_centers_to_input_block_centers(self, form, copy, trim_end):
        f = np.array([3, 2])  # (x, y)
        shape = (5, 7) if trim_end else (4, 6)
        w = _bin_test_wcs(form)
        out = ccdops.bin_ccd(
            CCDData(np.ones(shape), unit="adu", wcs=w),
            factors=tuple(f),
            trim_end=trim_end,
            copy=copy,
        )
        q = np.array([[0, 0], [1, 1], [0.3, 1.2]])
        expected = w.all_pix2world(f * q + (f - 1) / 2, 0)
        np.testing.assert_allclose(out.wcs.all_pix2world(q, 0), expected, atol=1e-12)

    @pytest.mark.parametrize("form", ["cdelt", "cd", "pc"])
    def test_header_wcs_keywords_are_rebinned(self, form):
        f = np.array([3, 2])
        w = _bin_test_wcs(form)
        hdr = w.to_header()
        if form == "cd":  # to_header() writes PC and CDELT, so write CD by hand
            for key in ("PC1_1", "PC1_2", "PC2_1", "PC2_2", "CDELT1", "CDELT2"):
                del hdr[key]
            for (i, j), value in np.ndenumerate(w.wcs.cd):
                hdr[f"CD{i + 1}_{j + 1}"] = value
        out = ccdops.bin_ccd(
            CCDData(np.ones((4, 6)), unit="adu", header=hdr), factors=tuple(f)
        )
        assert ("CD1_1" in out.header) == (form == "cd")
        assert ("PC1_1" in out.header) == (form == "pc")
        q = np.array([[0, 0], [1, 1], [0.3, 1.2]])
        expected = WCS(hdr).all_pix2world(f * q + (f - 1) / 2, 0)
        np.testing.assert_allclose(
            WCS(out.header).all_pix2world(q, 0), expected, atol=1e-12
        )

    def test_sip_distortion_raises(self):
        hdr = _bin_test_wcs("cdelt").to_header()
        hdr["CTYPE1"], hdr["CTYPE2"] = "RA---TAN-SIP", "DEC--TAN-SIP"
        hdr["A_ORDER"], hdr["A_2_0"] = 2, 1e-3
        hdr["B_ORDER"], hdr["B_0_2"] = 2, 1e-3
        ccd = CCDData(np.ones((4, 6)), unit="adu", header=hdr)
        with pytest.raises(ValueError, match="distortion"):
            ccdops.bin_ccd(ccd, factors=(3, 2))

    @pytest.mark.parametrize("copy", [True, False])
    @pytest.mark.parametrize(
        "kind, value, sum_value, mean_value",
        [
            (StdDevUncertainty, 2.0, 2 * np.sqrt(6), 2 / np.sqrt(6)),
            (VarianceUncertainty, 4.0, 24.0, 4 / 6),
            (InverseVariance, 0.25, 1 / 24, 6 / 4),
        ],
    )
    def test_mask_and_uncertainty_are_binned(
        self, copy, kind, value, sum_value, mean_value
    ):
        mask = np.zeros((4, 6), dtype=bool)
        mask[0, 0] = True
        for binfunc, expected in ((np.sum, sum_value), (np.mean, mean_value)):
            ccd = CCDData(
                np.ones((4, 6)),
                unit="adu",
                mask=mask.copy(),
                uncertainty=kind(np.full((4, 6), value)),
            )
            out = ccdops.bin_ccd(ccd, factors=(3, 2), binfunc=binfunc, copy=copy)
            assert isinstance(out.uncertainty, kind)
            np.testing.assert_allclose(out.uncertainty.array, expected, rtol=1e-12)
            np.testing.assert_array_equal(out.mask, [[True, False], [False, False]])

    def test_median_drops_the_uncertainty(self):
        ccd = CCDData(
            np.ones((4, 6)),
            unit="adu",
            uncertainty=StdDevUncertainty(np.full((4, 6), 2.0)),
        )
        out = ccdops.bin_ccd(ccd, factors=(3, 2), binfunc=np.median)
        assert out.uncertainty is None
