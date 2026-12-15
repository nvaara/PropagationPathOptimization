import slangtorch
import torch
import trainer
import dataset

module = slangtorch.loadModule("impl.slang")

def safe_div_ceil(a, b):
  return int((a + b - 1) // b)

def eval_for_dataset(dataset_path):
    ds_base = torch.load(dataset_path, weights_only=True)
    ds = dataset.slice_interactions(ds_base, 5)
    gt = ds["gt_points"]
    ps = ds["unopt_points"]
    us = ds["gt_us"]
    vs = ds["gt_vs"]
    ns = ds["gt_ns"]

    gt = gt.to(device="cuda")
    ps = ps.to(device="cuda")
    us = us.to(device="cuda")
    vs = vs.to(device="cuda")
    ns = ns.to(device="cuda")

    num_paths = ps.shape[1]
    num_paths_grid = safe_div_ceil(num_paths, 256)
    unopt = ps.clone()

    def run(pts, num_iters):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        module.OptimizePaths(
                        ps=pts,
                        us=us,
                        vs=vs,
                        numIters=num_iters
                    ).launchRaw(
                            blockSize=(256, 1, 1),
                            gridSize=(num_paths_grid, 1, 1)
                    )
        stop.record()
        torch.cuda.synchronize()
        eps_time = start.elapsed_time(stop)
        return eps_time * 1e-3

    def benchmark(func, pts, num_iters, repeats=1):
        timings = torch.zeros(repeats, device=pts.device)
        for i in range(repeats):
            timings[i] = func(pts, num_iters)
        return timings.mean()

    def compute_for_iter(num_iters, warmup=False):
        unopt = ps.clone()
        avg_time = benchmark(run, pts=unopt, num_iters=num_iters, repeats=10000)
        unopt = ps.clone()
        run(unopt, num_iters)
        a, d = trainer.ProposedTrainer(ds).evaluate_current_iteration(gt, unopt, ns)
        if not warmup:
            print(f"Iterations: {num_iters:<6} Avg time: {avg_time:.2e} (s)  Angle error: {a.mean():.2e} (deg)  Dist error: {d.mean():.2e} (m)")

    compute_for_iter(100, warmup=True)

    compute_for_iter(0)
    compute_for_iter(50)
    compute_for_iter(100)
    compute_for_iter(200)
    compute_for_iter(500)
    compute_for_iter(1000)

print("Reflections, 5 interactions, average over 10,000 runs")
eval_for_dataset("refl_dataset.pt")
print("---------------------------------------------------------------------------------------")
print("Diffractions, 5 interactions, average over 10,000 runs")
eval_for_dataset("diff_dataset.pt")