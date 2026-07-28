"""Run the demo2 (Dragonfly g vs WISE W3) comparison against baseline PSF-matching methods."""

from dfpsf.benchmark import run_demo2_comparison


run = run_demo2_comparison(data_dir="demo/data/demo2", output_dir="results/demo2_comparison", seed=42, include_baselines=True)
print(run.metrics.to_string(index=False))
