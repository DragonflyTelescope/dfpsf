"""Run one of the demo benchmarks defined in ``dfpsf/benchmark/demos.toml``.

    python examples/run_demo_benchmark.py demo1                  # dfpsf vs baselines
    python examples/run_demo_benchmark.py demo1 --no-baselines   # manuscript run
    python examples/run_demo_benchmark.py demo3 --demos my.toml  # own definitions
"""

import argparse

import matplotlib

from dfpsf.benchmark import DEMOS, load_demos, run_demo

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("demo", choices=sorted(DEMOS), nargs="?", default="demo1")
parser.add_argument("--demos", help="TOML file of demo definitions (defaults to the packaged one)")
parser.add_argument("--data-dir", help="override the demo's data directory")
parser.add_argument("--output-dir", help="override the report directory (default results/<demo>)")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--no-baselines", dest="include_baselines", action="store_false",
                    help="run dfpsf alone, as the manuscript figures do")
args = parser.parse_args()

matplotlib.use("Agg")
demos = load_demos(args.demos) if args.demos else DEMOS
run = run_demo(demos[args.demo], data_dir=args.data_dir, output_dir=args.output_dir,
               seed=args.seed, include_baselines=args.include_baselines)
print(run.metrics.to_string(index=False))
