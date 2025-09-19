Welcome to Your Project's documentation!
========================================

Standard Point Spread Function (PSF) matching algorithms consider one image as the reference and aim to find a convolutional kernel such that, when applied to the reference image, the PSF of the reference and non-reference image will match.
While this is an appropriate choice for many astrophysical observing strategies, this does not hold for all scenarios since it carries with it the implicit assumption that the non-reference image is a degraded version of the reference image.
However, this is not always the case: often the PSFs of the two images have different orientations or shapes, such that a simple convolution of the reference image does not lead to a satisfactory match.
In this package, we present a new algorithm that uses Stochastic Gradient Langevin Dynamics (SGLD) optimization to simultaneously solve for two convolutional kernels that, when applied to the initial images, match their PSFs while minimizing the overall broadening.

This package also comes with a `single PSF mode` that can be used to calculate a single PSF to match image if one image is known to be the degraded version of the other.



.. toctree::
   :maxdepth: 2
   :caption: Contents:

   installation
   usage
   api
   examples




Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`