Usage
=====

Assuming that you have already computed PSFs from two images, you can use dfpsf to find the optimal kernels with the following command:

.. code-block:: python

    from dfpsf.doubleKernel.matchingPSF import optimize_psf_langevin
    best_params, _ = optimize_psf_langevin(source_psf, target_psf, cen=source_psf.shape[1] / 2, n_steps=2000, device='cuda')


This command will return the parameters of the optimal kernels.

For a more indepth demonstration of the standard dfpsf workflow, please see demo/demo1.ipynb.
