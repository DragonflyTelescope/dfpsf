"""Run the demo3 (HST ACS/WFC F814W vs Spitzer IRAC 3.6um) comparison against baselines.

Unlike demo1 this pair uses published instrument PSF models rather than ePSFs
extracted from images: Anderson's STDPSF library for ACS/WFC and the IRAC
high-dynamic-range extended PRF.  Both are matched on IRAC's 0.24"/px grid.
"""

import matplotlib

matplotlib.use("Agg")

from dfpsf.benchmark import run_demo3_comparison


run = run_demo3_comparison(data_dir="demo/data/demo3", output_dir="results/demo3_comparison",
                           seed=42, include_baselines=True)
print(run.metrics.to_string(index=False))
