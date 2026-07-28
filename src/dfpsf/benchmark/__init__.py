"""Reusable PSF-matching benchmarks for dfpsf."""

from .benchmark import Benchmark, BenchmarkConfig, BenchmarkRun
from .methods import BeckerRegularizedMethod, CrossConvolutionMethod, DoubleKernelMethod, LsstDeltaFunctionMethod, PhotutilsMethod, PyPHERMethod, TikhonovMethod
from .models import MatchContext, PSFMatchResult
from .presets import (DEMO2_STAMP_SIZE, DEMO3_SIG_MAX, DEMO3_STAMP_SIZE, benchmark_demo1_methods, benchmark_demo2_methods,
                      benchmark_demo3_methods, demo1_benchmark, demo2_benchmark, demo3_benchmark, load_demo1_psfs, load_demo3_psfs,
                      load_demo2_psfs, paper_demo1_benchmark, paper_demo1_methods, paper_demo2_methods, run_demo1_comparison,
                      paper_demo3_methods, run_demo2_comparison, run_demo3_comparison, run_paper_demo1)
from .reference import CommonTargetHomogenization, ExplicitReference

__all__ = ["Benchmark", "BenchmarkConfig", "BenchmarkRun", "CommonTargetHomogenization",
           "BeckerRegularizedMethod", "CrossConvolutionMethod", "DoubleKernelMethod", "ExplicitReference", "LsstDeltaFunctionMethod", "MatchContext",
           "PhotutilsMethod", "PSFMatchResult", "PyPHERMethod", "TikhonovMethod", "benchmark_demo1_methods",
           "DEMO2_STAMP_SIZE", "DEMO3_SIG_MAX", "DEMO3_STAMP_SIZE", "benchmark_demo2_methods", "benchmark_demo3_methods",
           "demo1_benchmark", "demo2_benchmark", "demo3_benchmark", "load_demo1_psfs", "load_demo2_psfs", "load_demo3_psfs",
           "paper_demo1_benchmark", "paper_demo1_methods", "paper_demo2_methods",
           "paper_demo3_methods", "run_demo1_comparison", "run_demo2_comparison", "run_demo3_comparison", "run_paper_demo1"]
