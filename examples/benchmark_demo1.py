"""Run the paper-style dfpsf benchmark on the real demo1 PSFs."""

from dfpsf.benchmark import run_paper_demo1


run = run_paper_demo1(data_dir="demo/data", output_dir="results/demo1", seed=42)
print(run.metrics.to_string(index=False))
