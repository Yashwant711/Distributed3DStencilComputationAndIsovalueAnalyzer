# Distributed 3D Stencil Computation and Isovalue Analyzer

A parallel distributed-memory implementation of 3D stencil computation with MPI (Message Passing Interface) focusing on halo exchange optimization and isovalue crossing detection across process boundaries.

## Overview

This project implements a high-performance, distributed 3D stencil computation algorithm that:
- Decomposes a 3D domain across multiple MPI processes
- Performs efficient halo exchange between neighboring processes
- Computes multi-point stencils on local subdomains
- Detects isovalue crossings in the computed fields
- Optimizes communication and computation overlap

**Project Type:** CS633 Distributed Systems Assignment (Group 45)

## Problem Description

A 3D domain is decomposed across `px × py × pz` MPI processes, where each process owns an `nx × ny × nz` sub-domain with `F` fields per grid point. For `T` timesteps, the algorithm:

1. Exchanges ghost cells (halo) with neighboring processes
2. Computes a `d`-point stencil on the local domain
3. Counts isovalue crossings at the specified threshold
4. Reports results from the root process

## Key Features

### Optimizations

- **Non-blocking Communication:** Uses `MPI_Isend/Irecv` for asynchronous halo exchange
- **Computation-Communication Overlap:** Interior stencil computation overlaps with halo exchange
- **Staged Processing:** Interior cells computed first, boundary shells after halo arrives
- **Dual-Purpose Halo:** Single exchange serves both isovalue counting and next timestep preparation
- **MPI_Ireduce Overlap:** Isovalue sum reduction overlaps with stencil computation
- **Double Buffering:** Pointer swap avoids expensive memcpy operations
- **Manual Packing:** Optimized manual packing/unpacking instead of MPI derived datatypes
- **Loop Optimizations:** Precomputation and loop invariant motion for performance

### Isovalue Detection

The algorithm counts grid cell crossings where the field value crosses a specified isovalue:
- Interior crossings: computed during local stencil phase
- Boundary crossings: computed using ghost cells from halo exchange

## Building and Running

### Compilation

```bash
mpicc -o src src.c -lm
```

### Execution

```bash
mpirun -np <P> ./src <d> <ppn> <px> <py> <pz> <nx> <ny> <nz> <T> <seed> <F> <isovalue>
```

**Parameters:**
- `P`: Total number of processes (should equal `px × py × pz`)
- `d`: Stencil diameter (determines halo thickness: h = (d-1)/6)
- `ppn`: Processes per node (for SLURM binding)
- `px, py, pz`: Process decomposition in each dimension
- `nx, ny, nz`: Local subdomain size per process
- `T`: Number of timesteps
- `seed`: Random seed for initial data
- `F`: Number of fields per grid point
- `isovalue`: Threshold value for crossing detection

### Example Job Scripts

```bash
# For 32 processes
sbatch job_p32.sh

# For 48 processes
sbatch job_p48.sh

# For 64 processes
sbatch job_p64.sh

# For 96 processes
sbatch job_p96.sh
```

## Data Layout

- **Buffer Size:** `(nx+2h) × (ny+2h) × (nz+2h)` per field
- **Real Data:** Indices `[0,nx) × [0,ny) × [0,nz)`
- **Ghost Cells:** Located at boundary indices (negative/overflow)
- **Memory Order:** Z-outermost, X-innermost (row-major)

## Performance Analysis

### Benchmarking Results

Performance data is collected in `timing.txt` with measurements across multiple process counts:
- **P=32, 48, 64, 96** processes
- **Domain sizes:** nx=120, nx=240
- Multiple runs per configuration for statistical analysis

### Visualization

```bash
python3 plot_script.py timing.txt
```

Generates boxplots comparing execution time across different process counts:
- Output files: `plot_nx120.jpg`, `plot_nx240.jpg`
- Shows scaling behavior and variability

## Output

The program outputs to standard output:
- Separator line with parameters: `***P=<P> nx=<nx>***`
- Per-timestep results: `<nx> <P> <T> <time_in_seconds> <isovalue_count>`
- Root process prints total execution time after all timesteps

## Algorithm Flow

```
1. Initialize: Allocate buffers, setup MPI datatypes
2. First halo exchange + stencil (before main loop)
3. For each timestep T:
   a. Post non-blocking halo exchange (Isend/Irecv)
   b. Count interior isovalue crossings (overlaps with comm)
   c. Waitall for halo completion
   d. Count cross-boundary isovalue crossings
   e. Post Ireduce for global count sum
   f. Compute stencil on interior + boundary (overlaps with reduce)
   g. Wait for Ireduce completion (ensures buffer safety)
   h. Reset local counters
4. Root outputs results
5. Cleanup and MPI_Finalize
```

## File Structure

```
.
├── README.md                 # This file
├── src.c                     # Main source code
├── plot_script.py           # Visualization script
├── timing.txt               # Performance measurements
├── job_p32.sh              # SLURM job script for 32 processes
├── job_p48.sh              # SLURM job script for 48 processes
├── job_p64.sh              # SLURM job script for 64 processes
├── job_p96.sh              # SLURM job script for 96 processes
├── plot_nx120.jpg          # Performance plot (nx=120)
├── plot_nx240.jpg          # Performance plot (nx=240)
├── slurm_out/              # SLURM output logs
│   ├── slurm_error_P32.err
│   ├── slurm_error_P48.err
│   ├── slurm_error_P64.err
│   └── slurm_error_P96.err
└── Group45.pdf             # Project report
```

## Requirements

- MPI library (OpenMPI or MPICH)
- C compiler with MPI support (mpicc)
- Python 3 with matplotlib (for visualization)
- SLURM job scheduler (for batch job submission)

## Performance Considerations

### Communication Pattern

The algorithm uses a 3D Cartesian process topology with 6-way communication:
- ±x face exchange: `(ny+2h) × (nz+2h)` elements per face
- ±y face exchange: `(nx+2h) × (nz+2h)` elements per face
- ±z face exchange: `(nx+2h) × (ny+2h)` elements per face

### Scalability

Strong scaling is limited by:
- Communication overhead (halo faces don't shrink with local domain)
- Load balance requirements
- Synchronization points (Waitall, Ireduce)

Weak scaling expected to be more favorable as problem size grows proportionally with processes.

## Notes

- All processes use the same random seed for reproducibility
- Isovalue crossing detection counts cell-level transitions
- Multiple fields `F` are independent; isovalue count is summed across all fields
- Process grid must be rectangular (px × py × pz must equal total processes)

## Authors

Group 45 - CS633 Distributed Systems Course Assignment

## License

Academic use only
