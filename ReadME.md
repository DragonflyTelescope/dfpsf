# PSF Matching

[![Tests](https://github.com/DragonflyTelescope/dfpsf/actions/workflows/tests.yml/badge.svg)](https://github.com/DragonflyTelescope/dfpsf/actions/workflows/tests.yml)


 In this package, we present a new algorithm that uses Stochastic Gradient Langevin Dynamics
(SGLD) optimization to simultaneously solve for two convolutional kernels that, when applied to the initial images, match their
PSFs while minimizing the overall broadening

## Installation

### Using PyPi

If you want to install using PyPi (which is certainly the easiest way), you can simply run

```bash
pip install dfpsf
```


### Installing from Source

For the latest development version, install directly from the GitHub repository:

```bash
git clone https://github.com/DragonflyTelescope/dfpsf.git
cd dfpsf
pip install -e .
```

For development installation with documentation dependencies:

```bash
pip install -e ".[docs]"
```

# Usage

## Toy Problems
Before solving the problem on real data, we should have an algorithm (or maybe multiple) that can  be used to solve the following toy problems starting with Gaussian sources:

1. Both PSFs are identical and simple circles. The convolutional kernels are points.

2. PSF 2 is a puffier version of PSF 1.

3. PSF 2 is a convolution of PSF 1 with an elliptical Gaussian with non-trivial stretching and position angle

4. PSF 1 and PSF 2 are both puffy versions of the original Gaussian source. PSF 2 is still a convolution of PSF 1 with an elliptical Gaussian with non-trivial streching and position angle

5. PSF 1 and and PSF 2 are convolved by different elliptical Gaussian kernels with non-trivial stretching and position angles.

The results of these tests are in the notebooks starting with `toy` in both solver folders. The results clearly indicate that the SGMC algorithm
is less dependent on the initial conditions and thus better suited for this problem.



## PSF Calculation
In order to use the PSF matching tool in real data, we need a method for extracting the PSF from an image (or a tile of an image).
To do this, we use the `photutils` library.
The code works as follows:
1. Using DAOStarFinder, find all the stars in the image
2. Use `photutils.psf.extract_stars` to extract the psfs from the stars
3. Use `photutils.psf.EPSFBuilder` to create the final ePSF

After running the code `ePSF.create_espf.py`, you will have a psf for a tiled region.

Please note that we assume a constant background over the tiled region when creating the PSFs.


You can find a demo of this functionality in `demo.demo`.

## Notes
- In case the user is interested in solving the classical single PSF convolution problem, we provide the required functionality in `psf_matching.singleKernel`. The function can be called with the following:

```python
from psf_matching.singleKernel.matchingPSF_single import optimize_psf_langevin

best_params, _ = optimize_psf_langevin(source_psf, target_psf, cen=source_psf.shape[1] / 2, n_steps=2000, device='cuda')
```

# Documentation

Comprehensive documentation is available at [https://dfpsf.readthedocs.io/](https://dfpsf.readthedocs.io/)

The documentation includes:

- API reference
- Mathematical details of the reprojection process
- Tutorials and examples
- Performance tips

## Running Tests
The unit tests can be run using the following command:

```shell
pytest
```

The default settings are in the `pytest.ini` file.

# Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

# GenAI Disclosure
We used `Claude.ai` to help construct unit tests. We also conversed with `Claude.ai` on topics related to this code base; however, `Claude.ai` did not provide code for any of the main functionality.
