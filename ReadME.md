# PSF Matching

[![Tests](https://github.com/DragonflyTelescope/dfpsf/actions/workflows/tests.yml/badge.svg)](https://github.com/DragonflyTelescope/dfpsf/actions/workflows/tests.yml)


This repository contains the base code and tests for PSF matching.

The two different solvers (emcee-based and stochastic gradient monte carlo) can be found in the folders 
emcee and SGMC, respectively. Each folder contains the source code for the solver and a series of toy problems.

## Installation
In order to use this code, please do the following after downloading this repo.

1. Create the conda environment
    ```bash 
    conda env create -f environment.yml
    ```
2. Install the package
    ```bash
   pip install -e .
   ```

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

