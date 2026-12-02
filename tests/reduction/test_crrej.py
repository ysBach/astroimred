import importlib

import astroscrappy.astroscrappy as _scrappy
import astroscrappy.utils
import numpy as np
import pytest
from astroscrappy import detect_cosmics

import astroimred.reduction as imred
from astroimred.reduction._presets import MEDCOMB_KEYS_INT
from astroimred.reduction.crrej import (
    LACOSMIC_CRREJ,
    LACOSMIC_KEYS,
    _reducers_medfilt,
    _sigma_clipped_std,
    parse_crrej_psf,
)


def test_lacosmic_defaults_are_package_exports():
    assert imred.LACOSMIC_KEYS is LACOSMIC_KEYS
    assert imred.LACOSMIC_CRREJ is LACOSMIC_CRREJ
    assert imred.parse_crrej_psf is parse_crrej_psf

    assert LACOSMIC_KEYS["fsmode"] == "median"
    assert LACOSMIC_CRREJ["fs"] == "median"


def test_reduction_presets_are_package_exports():
    assert imred.MEDCOMB_KEYS_INT is MEDCOMB_KEYS_INT
    assert imred.MEDCOMB_KEYS_INT["combine_method"] == "median"


def test_parse_crrej_psf_scalar_modes():
    assert parse_crrej_psf() == {"fsmode": "median"}
    assert parse_crrej_psf("gauss", psffwhm=2, psfsize=3, psfbeta=1) == {
        "fsmode": "convolve",
        "psfmodel": "gauss",
        "psffwhm": 2,
        "psfsize": 3,
    }
    assert parse_crrej_psf("moffat", psffwhm=2, psfsize=3, psfbeta=1) == {
        "fsmode": "convolve",
        "psfmodel": "moffat",
        "psffwhm": 2,
        "psfsize": 3,
        "psfbeta": 1,
    }


def test_parse_crrej_psf_list_modes():
    assert parse_crrej_psf("moffat", psffwhm=2, psfsize=3, psfbeta=[1, 2]) == {
        "fsmode": ["convolve", "convolve"],
        "psfmodel": ["moffat", "moffat"],
        "psfk": [None, None],
        "psffwhm": [2, 2],
        "psfsize": [3, 3],
        "psfbeta": [1, 2],
    }


def test_parse_crrej_psf_kernel_mode():
    kernel = np.eye(3)
    parsed = parse_crrej_psf(kernel)
    assert parsed["fsmode"] == "convolve"
    np.testing.assert_array_equal(parsed["psfk"], kernel)


def test_parse_crrej_psf_rejects_incompatible_lengths():
    with pytest.raises(ValueError, match="must all be length 1 or the same length"):
        parse_crrej_psf("moffat", psffwhm=2, psfsize=[3, 3, 3], psfbeta=[1, 2])


def test_sigma_clipped_std_returns_scalar_sample_std_after_clipping():
    data = np.array([1.0, 2.0, 3.0, 100.0, np.nan])
    kwargs = {"sigma": 2.0, "maxiters": 5, "std_ddof": 1, "stdfunc": "mad_std"}

    result = _sigma_clipped_std(data, kwargs)

    np.testing.assert_allclose(result, 1.0)


def test_sigma_clipped_std_uses_lowlevel_skip_nonfinite_std(monkeypatch):
    crrej_module = importlib.import_module("astroimred.reduction.crrej")
    calls = {}

    def fake_sigma_clipper(data, **kwargs):
        calls["sigma_clipper_kwargs"] = kwargs
        return np.array([1.0, np.nan, 2.0, 3.0])

    def fake_std_skip_nonfinite(data, ddof=0, *, copy=False):
        calls["std_data"] = np.asarray(data).copy()
        calls["std_ddof"] = ddof
        calls["std_copy"] = copy
        return 1.25

    monkeypatch.setattr(crrej_module, "sigma_clipper", fake_sigma_clipper)
    monkeypatch.setattr(
        crrej_module.rdl,
        "std_skip_nonfinite",
        fake_std_skip_nonfinite,
    )

    result = _sigma_clipped_std(np.ones((2, 3)), {"sigma": 2.0, "std_ddof": 1})

    assert result == 1.25
    assert calls["sigma_clipper_kwargs"] == {"sigma": 2.0}
    np.testing.assert_array_equal(calls["std_data"], [1.0, np.nan, 2.0, 3.0])
    assert calls["std_ddof"] == 1
    assert calls["std_copy"] is False


def test_sigma_clipped_std_rejects_astropy_only_kwargs():
    with pytest.raises(ValueError, match="Unsupported sigclip_kw"):
        _sigma_clipped_std(np.ones((2, 3)), {"axis": 0})


@pytest.mark.parametrize("size", [5, 7])
@pytest.mark.parametrize("bad", [None, np.inf, np.nan])
def test_reducers_medfilt_matches_astroscrappy(size, bad):
    native = getattr(astroscrappy.utils, f"medfilt{size}")
    data = np.random.default_rng(0).normal(100, 5, (41, 53)).astype(np.float32)
    if bad is not None:
        data[[0, 7, 20, 40], [3, 11, 30, 52]] = bad

    result = _reducers_medfilt(size, native)(data)

    np.testing.assert_array_equal(result, native(data))


def test_detect_cosmics_with_reducers_medfilt_matches_native(monkeypatch):
    rng = np.random.default_rng(1)
    data = rng.normal(1000, 30, (96, 80)).astype(np.float32)
    data[rng.integers(0, 96, 40), rng.integers(0, 80, 40)] += 5000
    kwargs = {"gain": 1.0, "readnoise": 5.0, "niter": 4, "sepmed": False}

    assert _scrappy.medfilt5 is not astroscrappy.utils.medfilt5
    mask, clean = detect_cosmics(data, **kwargs)
    for size in (5, 7):
        monkeypatch.setattr(
            _scrappy, f"medfilt{size}", getattr(astroscrappy.utils, f"medfilt{size}")
        )
    native_mask, native_clean = detect_cosmics(data, **kwargs)

    assert native_mask.sum() > 0
    np.testing.assert_array_equal(mask, native_mask)
    np.testing.assert_array_equal(clean, native_clean)
