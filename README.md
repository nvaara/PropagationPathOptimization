# Optimization of Propagation Paths for Planar Surface Reflections and Straight Edge Diffractions

N. Vaara, P. Sangi, M. Bordallo López, and J. Heikkilä  
EuCNC & 6G Summit, 2026

### <a href="https://urn.fi/URN:NBN:fi:oulu-202608035281" target="_blank" rel="noopener noreferrer">📄 Paper</a>

This repository contains the code for the paper, which presents a method for refining coarse propagation paths to near exact solutions. At each step, the method uses the local geometry to update where a ray reflects from a plane or diffracts at a straight edge.

Run the scripts from the project directory in your Python environment.

| Script | Purpose | Output |
| --- | --- | --- |
| `reproduce.py` | Compare the proposed method with baseline methods | Quantitative results for reflections and diffractions |
| `performance_eval.py` | Evaluate convergence for different numbers of interactions per path | `performance_refl.pdf` and `performance_diff.pdf` |
| `cuda_impl.py` | Benchmark the custom Slang-based CUDA kernel | Average execution time and errors for each iteration count |

## Requirements
```
The experiments were ran with python 3.10

1. Install GPU version of pytorch
2. pip install numpy, matplotlib
```

## 1. Reproduce the main results

```bash
python reproduce.py
```
Compare reflection and diffraction results separately. The reference experiment uses 1,000 synthetic paths of each type, with ten interactions per path. Each path starts from a randomly perturbed version of a known solution.

Compare the mean and maximum values of three errors after 1,000 refinement iterations. The image method serves as a single-step reference for reflections only.

| Metric | Unit | What it measures |
| --- | --- | --- |
| Angular error | Degrees | How closely the ray directions satisfy the reflection or diffraction law |
| Position error | Meters | Distance between the refined and reference interaction points |
| Relative path length error | Percent | Difference in total path length relative to the reference length |

Lower values indicate better agreement with the reference paths.

### Reflections

| Method | Mean angular error (°) | Max angular error (°) | Mean position error (m) | Max position error (m) | Mean length error (%) | Max length error (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| IM | 1.08e-05 | **6.63e-05** | **1.40e-05** | **2.07e-04** | **5.51e-06** | **2.83e-05** |
| MPT   | 6.76e-01 | 5.51e+00 | 2.41e-01 | 6.98e-01 | 1.23e-02 | 3.37e-01 |
| PLM   | 4.39e-02 | 1.50e+00 | 8.34e-02 | 4.25e-01 | 4.39e-04 | 3.75e-02 |
| Ours  | **8.56e-06** | 6.69e-04 | 7.46e-05 | 7.30e-03 | 6.34e-05 | 1.48e-03 |

### Diffractions

| Method | Mean angular error (°) | Max angular error (°) | Mean position error (m) | Max position error (m) | Mean length error (%) | Max length error (%) |
| ---  | ---: | ---: | ---: | ---: | ---: | ---: |
| MPT  | 8.55e-01 | 7.62e+00 | 1.26e-01 | 5.59e-01 | 2.73e-02 | 2.26e-01 |
| PLM  | 3.77e-02 | 3.98e+00 | 2.38e-03 | 1.23e-01 | 6.98e-04 | 8.03e-02 |
| Ours | **8.08e-06** | **6.37e-05** | **4.92e-06** | **2.34e-04** | **1.24e-05** | **5.68e-04** |


## 2. Plot convergence for different interaction limits

```bash
python performance_eval.py
```

The script varies the number of interactions along each path and plots how the mean angular error changes with each optimization iteration. Each curve represents a different interaction count.

- `performance_refl.pdf` shows convergence for reflection paths.
- `performance_diff.pdf` shows convergence for diffraction paths.

## 3. Benchmark the CUDA kernel

```bash
python cuda_impl.py
```

This benchmark requires a GPU that supports CUDA. It runs the custom CUDA kernel written in Slang with different numbers of optimization iterations. For each iteration count, it reports average execution time, mean angular error, and mean distance error.
