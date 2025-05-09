Examples
========


Complete Examples
-----------------

.. toctree::
   :maxdepth: 1
   :glob:

   notebooks/demo1.ipynb


Examples of individual steps
----------------------------


ePSF Creation Examples
^^^^^^^^^^^^^^^^^^^^^^
These examples demonstrate how we create ePSFs for a number of toy problems.

.. toctree::
   :maxdepth: 1
   :glob:

   notebooks/ePSF-Creation/*


Double Kernel Examples
^^^^^^^^^^^^^^^^^^^^^^

These examples demonstrate how we can use the Stochastic Gradient Langevin Dynamic method to solve 5 toy problems with and without noise.

The 5 toy problems are as follows:

1. Both PSFs are identical and simple circles. The convolutional kernels are points.

.. image:: /images/test1.png
   :width: 600px
   :alt: Test 1

2. PSF 2 is a puffier version of PSF 1.

.. image:: /images/test2.png
   :width: 600px
   :alt: Test 2

3. PSF 2 is a convolution of PSF 1 with an elliptical Gaussian with non-trivial stretching and position angle

.. image:: /images/test3.png
   :width: 600px
   :alt: Test 3

4. PSF 1 and PSF 2 are both puffy versions of the original Gaussian source. PSF 2 is still a convolution of PSF 1 with an elliptical Gaussian with non-trivial streching and position angle

.. image:: /images/test4.png
   :width: 600px
   :alt: Test 4

5. PSF 1 and and PSF 2 are convolved by different elliptical Gaussian kernels with non-trivial stretching and position angles.

.. image:: /images/test5.png
   :width: 600px
   :alt: Test 5

.. toctree::
   :maxdepth: 1
   :glob:

   notebooks/doubleKernel/SGLD/*


Single Kernel Examples
^^^^^^^^^^^^^^^^^^^^^^
These examples show how we can use our SGLD optimization algorithm to solve a single kernel convolution.

.. toctree::
   :maxdepth: 1
   :glob:

   notebooks/singleKernel/*

