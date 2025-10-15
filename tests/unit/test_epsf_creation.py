import numpy as np
import pytest
from astropy.table import Table
from astropy.stats import gaussian_fwhm_to_sigma
from photutils.datasets import make_noise_image
from astropy.modeling.models import Gaussian2D
from photutils.psf import ImagePSF
import tempfile
import os

from dfpsf.create_epsf import clean_morphology_params, estimate_fwhm, find_stars, extract_star_psfs, build_psf_model, \
    calculate_psf, create_epsf, plot_psf


@pytest.fixture
def fake_table():
    rng = np.random.default_rng(42)
    n = 100
    table = Table()
    table['roundness1'] = rng.normal(0.0, 0.1, size=n)
    table['roundness2'] = rng.normal(0.0, 0.1, size=n)
    table['sharpness'] = rng.normal(1.0, 0.2, size=n)

    # Add some outliers
    table['roundness1'][0] = 5.0
    table['sharpness'][1] = 10.0

    return table


def test_clean_morphology_params(fake_table):
    cleaned = clean_morphology_params(fake_table, sigma=2.0)
    assert len(cleaned) < len(fake_table)
    assert all(np.abs(cleaned['roundness1']) < 1.0)
    assert all(cleaned['sharpness'] < 3.0)





@pytest.fixture
def synthetic_star_image():
    size = 100
    n_stars = 10
    flux = 5000
    fwhm = 3.0
    sigma = fwhm * gaussian_fwhm_to_sigma

    image = np.zeros((size, size))
    rng = np.random.default_rng(123)

    for _ in range(n_stars):
        x0 = rng.uniform(10, size - 10)
        y0 = rng.uniform(10, size - 10)
        g = Gaussian2D(amplitude=flux, x_mean=x0, y_mean=y0,
                       x_stddev=sigma, y_stddev=sigma)
        y, x = np.mgrid[0:size, 0:size]
        image += g(x, y)

    # Add noise
    image += make_noise_image((size, size), distribution='gaussian', mean=0.0, stddev=2.0)

    return image


def test_estimate_fwhm(synthetic_star_image):
    fwhm, stats = estimate_fwhm(synthetic_star_image, n_stars=5)
    assert isinstance(fwhm, float)
    assert 1.0 < fwhm < 10.0
    assert stats['n_measured'] > 0
    assert stats['success_rate'] > 0.0

def test_estimate_fwhm_no_stars():
    # Create a blank image with only noise (no stars)
    blank_image = np.random.normal(loc=0.0, scale=1.0, size=(100, 100))

    with pytest.raises(ValueError, match="No stars found"):
        estimate_fwhm(blank_image)

def test_find_stars(synthetic_star_image):
    sources = find_stars(synthetic_star_image, threshold=5.0)
    assert isinstance(sources, Table)
    assert len(sources) > 0
    assert all(sources['sharpness'] > 0.1)

def test_find_stars_no_threshold(synthetic_star_image):
    sources = find_stars(synthetic_star_image, threshold=None)
    assert isinstance(sources, Table)
    assert len(sources) > 0
    assert all(sources['sharpness'] > 0.1)

@pytest.fixture
def image_with_centered_star():
    size = 51
    image = np.zeros((size, size))
    image[size // 2, size // 2] = 1000.0  # bright central peak
    image += np.random.normal(0, 1, (size, size))  # add noise

    sources = Table()
    sources['xcentroid'] = [size // 2]
    sources['ycentroid'] = [size // 2]
    sources['mag'] = [13]

    return image, sources


def test_extract_star_psfs_success(image_with_centered_star):
    image, sources = image_with_centered_star
    stars = extract_star_psfs(image, sources, size=25)

    assert stars is not None
    assert hasattr(stars, 'data')
    assert stars.data.shape == (25, 25)


def test_extract_star_psfs_edge_failure():
    # Star too close to the edge
    image = np.zeros((30, 30))
    image += np.random.normal(0, 1, (30, 30))

    sources = Table()
    sources['xcentroid'] = [3]
    sources['ycentroid'] = [3]
    sources['mag'] = [13]

    with pytest.raises(ValueError, match="No valid stars found after edge filtering"):
        extract_star_psfs(image, sources, size=25)


def test_build_psf_model_from_star_cutout(image_with_centered_star):
    image, sources = image_with_centered_star
    stars = extract_star_psfs(image, sources, size=25)

    epsf = build_psf_model(stars, oversampling=1, maxiters=5)

    assert isinstance(epsf, ImagePSF)
    assert epsf.data.shape == (27, 27)


@pytest.fixture
def mock_image_and_sources():
    size = 51
    image = np.zeros((size, size))
    image[size // 2, size // 2] = 1000.0
    image += np.random.normal(0, 1, (size, size))

    from astropy.table import Table
    sources = Table()
    sources['xcentroid'] = [size // 2, size // 2 + 1]
    sources['ycentroid'] = [size // 2, size // 2 + 1]
    sources['mag'] = [13]

    return image, sources


def test_calculate_psf_with_sources(mock_image_and_sources):
    image, sources = mock_image_and_sources
    epsf, new_sources = calculate_psf(image, sources=sources, psf_size=25)

    assert epsf is not None
    assert epsf.data.shape == (27, 27)
    assert len(new_sources) >= 1


@pytest.fixture
def better_star_image():
    size = 51
    image = np.zeros((size, size))
    rng = np.random.default_rng(123)

    # Simulate 2 stars
    stars = []
    for x0, y0 in [(25, 25), (30, 30)]:
        g = Gaussian2D(amplitude=1000, x_mean=x0, y_mean=y0, x_stddev=1.5, y_stddev=1.5)
        y, x = np.mgrid[0:size, 0:size]
        image += g(x, y)

    image += rng.normal(0, 1.0, image.shape)

    return image

def test_calculate_psf_without_sources(better_star_image):
    image = better_star_image
    with pytest.raises(ValueError, match="No valid stars found after edge filtering"):
        epsf, sources = calculate_psf(image, sources=None, psf_size=25)



def test_create_epsf_and_save_plot(mock_image_and_sources):
    image, sources = mock_image_and_sources

    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, "epsf_plot.png")
        psf_data, used_sources = create_epsf(image, sources=sources, save_path=out_path)

        assert psf_data.shape == (27, 27)
        assert len(used_sources) > 0
        assert os.path.exists(out_path)


def test_plot_psf_runs_silently(mock_image_and_sources):
    import matplotlib
    matplotlib.use('Agg')  # suppress GUI for CI

    from photutils.psf import EPSFModel
    image, sources = mock_image_and_sources
    epsf, _ = calculate_psf(image, sources=sources, psf_size=25)

    # Should run and not raise errors
    plot_psf(image, epsf, save_path='./tmp')