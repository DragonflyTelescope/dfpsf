"""Run the demo1 comparison benchmark against baseline PSF-matching methods."""

from dfpsf.benchmark import run_demo1_comparison


run = run_demo1_comparison(data_dir="demo/data", output_dir="results/demo1_comparison", seed=42, include_baselines=True)
print(run.metrics.to_string(index=False))
