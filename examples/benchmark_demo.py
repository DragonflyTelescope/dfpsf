"""Run a small, reproducible PSF-matching benchmark."""

from dfpsf.benchmark import Benchmark, BenchmarkConfig, CommonTargetHomogenization, ExplicitReference, PhotutilsMethod
from dfpsf.benchmark.synthetic import gaussian_psf, gaussian_to_gaussian


case = gaussian_to_gaussian()
reference = gaussian_psf(size=case.source_psf.shape[0], sigma=3.5)
run = Benchmark(
    case.source_psf,
    case.target_psf,
    methods=[PhotutilsMethod(), CommonTargetHomogenization(PhotutilsMethod(), ExplicitReference(reference))],
    config=BenchmarkConfig(output_dir="results/benchmark_demo", seed=42),
).run()
run.write_report()
print(run.metrics.to_string(index=False))
