"""Run a common-target benchmark on a non-nested synthetic PSF pair."""

from dfpsf.benchmark import Benchmark, BenchmarkConfig, PhotutilsMethod, PyPHERMethod
from dfpsf.benchmark.synthetic import crossed_ellipticity, gaussian_psf


case = crossed_ellipticity()
reference = gaussian_psf(size=case.source_psf.shape[0], sigma=4.0)

run = Benchmark(
    case.source_psf,
    case.target_psf,
    methods=[PhotutilsMethod(), PyPHERMethod()],
    config=BenchmarkConfig(output_dir="results/benchmark_common_target_demo", seed=42),
    reference_psf=reference,
).run()
run.write_report()
print(run.metrics.to_string(index=False))
