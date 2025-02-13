# PSF Matching

This repository contains the base code and tests for PSF matching.

The two different solvers (emcee-based and stochastic gradient monte carlo) can be found in the folders 
emcee and SGMC, respectively. Each folder contains the source code for the solver and a series of toy problems.

## Toy Problems
Before solving the problem on real data, we should have an algorithm (or maybe multiple) that can  be used to solve the following toy problems starting with Gaussian sources:

1. Both PSFs are identical and simple circles. The convolutional kernels are points.

2. PSF 2 is a puffier version of PSF 1.

3. PSF 2 is a convolution of PSF 1 with an elliptical Gaussian with non-trivial stretching and position angle

4. PSF 1 and PSF 2 are both puffy versions of the original Gaussian source. PSF 2 is still a convolution of PSF 1 with an elliptical Gaussian with non-trivial streching and position angle

5. PSF 1 and and PSF 2 are convolved by different elliptical Gaussian kernels with non-trivial stretching and position angles.

The results of these tests are in the notebooks starting with `toy` in both solver folders. The results clearly indicate that the SGMC algorithm
is less dependent on the initial conditions and thus better suited for this problem.