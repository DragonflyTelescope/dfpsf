import time
import torch
import numpy as np
import matplotlib.pyplot as plt
from psf_matching.utils import get_device, twodgauss_np

# Import your optimize_psf_langevin function - update this to your actual import path
from psf_matching.doubleKernel.matching_psf_batch import optimize_psf_langevin_batched as optimize_psf_langevin

device = get_device()


def benchmark_batch_size():
    """
    Benchmark different batch sizes by measuring how many PSF optimizations
    can be performed per second on your GPU.
    """
    # Set benchmark parameters
    size = 7  # PSF image size (2*size)
    noise_level = 1e-3
    cen = 7

    # Test a range of batch sizes
    batch_sizes = [1, 2, 4, 8, 16, 32]
    n_steps = 100  # Reduced steps for benchmarking
    repeat_count = 3  # Number of times to repeat each test for stability

    results = []

    print("Starting PSF batch size benchmark...")

    for batch_size in batch_sizes:
        print(f"\nTesting batch size: {batch_size}")
        batch_times = []

        for r in range(repeat_count):
            print(f"  Repetition {r + 1}/{repeat_count}")

            # Create batch of PSFs
            psf1_list = []
            psf2_list = []

            for _ in range(batch_size):
                # Generate sample PSFs - similar to your test code
                psf1 = torch.tensor(twodgauss_np(0, 0, 1, 1, 0, cen=size), dtype=torch.float32)
                psf1 += noise_level * torch.randn_like(psf1)

                psf2 = torch.tensor(twodgauss_np(0, 0, 1, 1, 0, cen=size), dtype=torch.float32)
                psf2 += noise_level * torch.randn_like(psf2)

                psf1_list.append(psf1)
                psf2_list.append(psf2)

            # Start timing
            torch.cuda.synchronize()
            start_time = time.time()

            # Process each PSF in the batch
            for i in range(batch_size):
                try:
                    _ = optimize_psf_langevin(
                        psf1_list[i].to(device),
                        psf2_list[i].to(device),
                        img1_noise=noise_level,
                        img2_noise=noise_level,
                        cen=cen,
                        n_steps=n_steps
                    )
                except Exception as e:
                    print(f"Error processing PSF {i}: {e}")
                    continue

            # End timing
            torch.cuda.synchronize()
            end_time = time.time()

            batch_time = end_time - start_time
            batch_times.append(batch_time)

            print(f"  Completed in {batch_time:.2f} seconds")

            # Free up memory
            torch.cuda.empty_cache()

        # Calculate average time and throughput
        avg_time = np.mean(batch_times)
        throughput = batch_size / avg_time

        results.append({
            'batch_size': batch_size,
            'avg_time': avg_time,
            'throughput': throughput,
        })

        print(f"Batch size {batch_size}: {avg_time:.2f} seconds average, "
              f"Throughput: {throughput:.2f} PSFs/second")

    # Plot the results
    plot_results(results)

    return results


def plot_results(results):
    """Plot the benchmark results"""
    batch_sizes = [r['batch_size'] for r in results]
    throughputs = [r['throughput'] for r in results]

    # Create figure
    plt.figure(figsize=(10, 6))
    plt.plot(batch_sizes, throughputs, 'o-', linewidth=2, markersize=8)
    plt.xlabel('Batch Size', fontsize=12)
    plt.ylabel('Throughput (PSFs/second)', fontsize=12)
    plt.title('PSF Matching Performance vs. Batch Size', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(batch_sizes)

    # Annotate each point
    for i, (x, y) in enumerate(zip(batch_sizes, throughputs)):
        plt.annotate(f"{y:.2f}", (x, y), xytext=(0, 10), textcoords="offset points",
                     ha='center', fontsize=10)

    # Find the optimal batch size
    best_idx = throughputs.index(max(throughputs))
    best_batch_size = batch_sizes[best_idx]
    best_throughput = throughputs[best_idx]

    plt.axvline(x=best_batch_size, color='r', linestyle='--', alpha=0.5)
    plt.annotate(f"Optimal: {best_batch_size}",
                 (best_batch_size, best_throughput),
                 xytext=(10, -20), textcoords="offset points",
                 arrowprops=dict(arrowstyle='->', color='red'))

    plt.tight_layout()
    plt.savefig('psf_batch_benchmark.png')
    plt.show()

    print(f"\nOptimal batch size: {best_batch_size} with throughput of {best_throughput:.2f} PSFs/second")
    print(f"This is {best_throughput / throughputs[0]:.1f}x faster than processing one at a time")

if __name__ == "__main__":
    try:
        # Run the benchmark
        results = benchmark_batch_size()


    except Exception as e:
        print(f"Error during benchmark: {e}")
        import traceback

        traceback.print_exc()