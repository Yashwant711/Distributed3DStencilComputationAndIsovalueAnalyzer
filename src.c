/*
 Assignment 2 - CS633 -Group45
 3D Stencil Computation with MPI Halo Exchange and Isovalue Counting
 
  Compile: mpicc -o src src.c
  Run:     mpirun -np <P> ./src <d> <ppn> <px> <py> <pz> <nx> <ny> <nz> <T> <seed> <F> <isovalue>
 
 Problem:
    A 3D domain is decomposed across px*py*pz MPI processes.
    Each process owns a nx*ny*nz sub-domain with F fields per grid point.
    For T timesteps: exchange halos, compute d-point stencil, count isovalue crossings.
    Root process outputs counts per field per timestep and time.
 
 Data Layout:
    Extended buffer of size (nx+2h)*(ny+2h)*(nz+2h) per field.
    Real data at [0,nx) x [0,ny) x [0,nz), ghost cells at negative/overflow indices.
    z outermost, x innermost (row-major). h = (d-1)/6 = halo thickness.
    Map(i,j,k) maps local coords (including ghost) to flat buffer index.
 
 Approach:
    1. Initialize: allocate buffers, initialize data, create MPI datatypes for halo faces
    2. First halo exchange + stencil before main loop
    3. Post non-blocking halo exchange on updated data (Isend/Irecv)
    4. Count interior isovalue crossings (+x,+y,+z edges, both endpoints local), overlaps with halo communication
    5. Waitall, ghost cells now available, Count cross-boundary isovalue crossings using ghost cells, post Ireduce to sum counts to root
    6. Compute stencil for next timestep (interior + 6 boundary shells), overlaps with Ireduce
    7. Wait for previous Ireduce to complete before resetting local counts for next iteration (ensures buffer safety)
    8. Root outputs counts and time after loop, free resources, finalize MPI
 
 Optimizations:
    - Non-blocking Isend/Irecv for halo exchange
    - Interior isocount overlaps with halo communication
    - Halo exchange serves dual purpose: isocount ghost cells + next stencil
    - MPI_Ireduce overlaps with stencil computation
    - Manual Packing and Unpacking instead of derived datatypes
    - Double buffering with pointer swap to avoid memcpy but at cost of extra memory usage
    - Reduced computations by precomputations, loop invariant motion etc.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>

int main(int argc, char *argv[]) {

    MPI_Init(&argc, &argv);
    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    /* parse command line arguments */
    int d    = atoi(argv[1]);
    int ppn  = atoi(argv[2]);
    int px   = atoi(argv[3]);
    int py   = atoi(argv[4]);
    int pz   = atoi(argv[5]);
    int nx   = atoi(argv[6]);
    int ny   = atoi(argv[7]);
    int nz   = atoi(argv[8]);
    int T    = atoi(argv[9]);
    int seed = atoi(argv[10]);
    int F    = atoi(argv[11]);
    double iso = atof(argv[12]);

    /* halo thickness */
    int h = (d - 1) / 6;

    /* precomputed constants for integer operations */
    int intMVal = 1 + 6 * h;

    /* 3D coordinates of this process in the process grid rank = ix + iy*px + iz*px*py */
    int ix = rank % px;
    int iy = (rank / px) % py;
    int iz = rank / (px * py);

    /* neighbor ranks in all 6 directions, -1 means global boundary */
    int xm = (ix > 0)    ? rank - 1       : -1;  
    int xp = (ix < px-1) ? rank + 1       : -1;  
    int ym = (iy > 0)    ? rank - px      : -1;  
    int yp = (iy < py-1) ? rank + px      : -1;  
    int zm = (iz > 0)    ? rank - px*py   : -1;  
    int zp = (iz < pz-1) ? rank + px*py   : -1;  

    /* extended buffer dimensions including h ghost layers on each side */
    int NX = nx + 2*h;
    int NY = ny + 2*h;
    int NZ = nz + 2*h;
    long arrSize = (long)nx * ny * nz;   /* real points per field */
    long bufSize = (long)NX * NY * NZ;   /* total buffer per field including ghosts */

    long strideY = NX;
    long strideZ = (long)NY * NX;

    /* Map macro maps local (i,j,k) to 1D buffer index
     * z outermost (stride NY*NX), x innermost (stride 1)
     * negative indices valid for ghost cells*/
    #define Map(i,j,k) (((long)(k)+h)*strideZ + ((long)(j)+h)*strideY + ((long)(i)+h))

    /* two buffers per field for double buffering:*/
    double **cur = (double **)malloc(F * sizeof(double *));
    double **nxt = (double **)malloc(F * sizeof(double *));
    for (int f = 0; f < F; f++) {
        cur[f] = (double *)calloc(bufSize, sizeof(double));
        nxt[f] = (double *)calloc(bufSize, sizeof(double));
    }

    /* data initialization*/
    srand(seed);
    for (int f = 0; f < F; f++) {
        double * restrict cf = cur[f];
        long j = 0;
        for (int lk = 0; lk < nz; lk++) {
            for (int lj = 0; lj < ny; lj++) {
                long idx = Map(0, lj, lk); 
                for (int li = 0; li < nx; li++, j++, idx++) {
                    cf[idx] = (double)rand() * (rank+1) / (110426.0 + f + j);
                }
            }
        }
    }

    /* Allocate manual packing buffers instead of derived datatypes */
    long szX = (long)h * ny * nz;
    long szY = (long)nx * h * nz;
    long szZ = (long)nx * ny * h;

    double **sbufXm = (double **)malloc(F * sizeof(double *));
    double **sbufXp = (double **)malloc(F * sizeof(double *));
    double **sbufYm = (double **)malloc(F * sizeof(double *));
    double **sbufYp = (double **)malloc(F * sizeof(double *));
    double **sbufZm = (double **)malloc(F * sizeof(double *));
    double **sbufZp = (double **)malloc(F * sizeof(double *));

    double **rbufXm = (double **)malloc(F * sizeof(double *));
    double **rbufXp = (double **)malloc(F * sizeof(double *));
    double **rbufYm = (double **)malloc(F * sizeof(double *));
    double **rbufYp = (double **)malloc(F * sizeof(double *));
    double **rbufZm = (double **)malloc(F * sizeof(double *));
    double **rbufZp = (double **)malloc(F * sizeof(double *));

    for (int f = 0; f < F; f++) {
        sbufXm[f] = xm >= 0 ? (double *)malloc(szX * sizeof(double)) : NULL;
        rbufXm[f] = xm >= 0 ? (double *)malloc(szX * sizeof(double)) : NULL;
        sbufXp[f] = xp >= 0 ? (double *)malloc(szX * sizeof(double)) : NULL;
        rbufXp[f] = xp >= 0 ? (double *)malloc(szX * sizeof(double)) : NULL;
        sbufYm[f] = ym >= 0 ? (double *)malloc(szY * sizeof(double)) : NULL;
        rbufYm[f] = ym >= 0 ? (double *)malloc(szY * sizeof(double)) : NULL;
        sbufYp[f] = yp >= 0 ? (double *)malloc(szY * sizeof(double)) : NULL;
        rbufYp[f] = yp >= 0 ? (double *)malloc(szY * sizeof(double)) : NULL;
        sbufZm[f] = zm >= 0 ? (double *)malloc(szZ * sizeof(double)) : NULL;
        rbufZm[f] = zm >= 0 ? (double *)malloc(szZ * sizeof(double)) : NULL;
        sbufZp[f] = zp >= 0 ? (double *)malloc(szZ * sizeof(double)) : NULL;
        rbufZp[f] = zp >= 0 ? (double *)malloc(szZ * sizeof(double)) : NULL;
    }

    /* request array for non-blocking send/recv. max 12 requests per field (2 per face, 6 faces) */
    MPI_Request *req = (MPI_Request *)malloc(12 * F * sizeof(MPI_Request));

    /* lcnt: local isovalue crossing count per field this timestep
      gcnt: global sum from Ireduce at rank 0
      res:  stores all T*F results at rank 0 for final output */
    long *lcnt = (long *)calloc(F, sizeof(long));
    long *gcnt = (long *)calloc(F, sizeof(long));
    long *res  = (rank == 0) ? (long *)calloc((long)T*F, sizeof(long)) : NULL;

    /* pipelined Ireduce: rreq tracks in-flight reduce, rt = its timestep */
    MPI_Request rreq = MPI_REQUEST_NULL;
    int rt = -1;

    /* boundary shells for stencil computation after halos arrive. */
    int ranges[6][6] = {
        {0, nx,   0, ny,   0, h     },   /* z-low  */
        {0, nx,   0, ny,   nz-h, nz },   /* z-high */
        {0, nx,   0, h,    h, nz-h  },   /* y-low  */
        {0, nx,   ny-h, ny, h, nz-h },   /* y-high */
        {0, h,    h, ny-h,  h, nz-h },   /* x-low  */
        {nx-h, nx, h, ny-h, h, nz-h }    /* x-high */
    };

    /* start timing */
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    /* Initial halo exchange on t=0 data before first stencil */
    int nr = 0;
    
    /* Manual packing for Isend with precomputed base offsets */
    for (int f = 0; f < F; f++) {
        double *cf = cur[f];

        if (xm >= 0) { 
            double *buf = sbufXm[f]; 
            long p = 0; 
            for (int k = 0; k < nz; k++) { 
                long bK = (k + h) * strideZ + h; 
                for (int j = 0; j < ny; j++) { 
                    long base = bK + (j + h) * strideY; 
                    for (int i = 0; i < h; i++) {
                        buf[p++] = cf[base + i]; 
                    }
                } 
            } 
        }

        if (xp >= 0) { 
            double *buf = sbufXp[f]; 
            long p = 0; 
            for (int k = 0; k < nz; k++) { 
                long bK = (k + h) * strideZ + h; 
                for (int j = 0; j < ny; j++) { 
                    long base = bK + (j + h) * strideY; 
                    for (int i = nx - h; i < nx; i++) {
                        buf[p++] = cf[base + i]; 
                    }
                } 
            } 
        }

        if (ym >= 0) { 
            double *buf = sbufYm[f]; 
            long p = 0; 
            for (int k = 0; k < nz; k++) { 
                long bK = (k + h) * strideZ + h; 
                for (int j = 0; j < h; j++) { 
                    long base = bK + (j + h) * strideY; 
                    for (int i = 0; i < nx; i++) {
                        buf[p++] = cf[base + i]; 
                    }
                } 
            } 
        }

        if (yp >= 0) { 
            double *buf = sbufYp[f]; 
            long p = 0; 
            for (int k = 0; k < nz; k++) { 
                long bK = (k + h) * strideZ + h; 
                for (int j = ny - h; j < ny; j++) { 
                    long base = bK + (j + h) * strideY; 
                    for (int i = 0; i < nx; i++) {
                        buf[p++] = cf[base + i]; 
                    }
                } 
            } 
        }

        if (zm >= 0) { 
            double *buf = sbufZm[f]; 
            long p = 0; 
            for (int k = 0; k < h; k++) { 
                long bK = (k + h) * strideZ + h; 
                for (int j = 0; j < ny; j++) { 
                    long base = bK + (j + h) * strideY; 
                    for (int i = 0; i < nx; i++) {
                        buf[p++] = cf[base + i]; 
                    }
                } 
            } 
        }

        if (zp >= 0) { 
            double *buf = sbufZp[f]; 
            long p = 0; 
            for (int k = nz - h; k < nz; k++) { 
                long bK = (k + h) * strideZ + h; 
                for (int j = 0; j < ny; j++) { 
                    long base = bK + (j + h) * strideY; 
                    for (int i = 0; i < nx; i++) {
                        buf[p++] = cf[base + i]; 
                    }
                } 
            } 
        }
    }

    for (int f = 0; f < F; f++) {
        if (xp >= 0) MPI_Irecv(rbufXp[f], szX, MPI_DOUBLE, xp, 1, MPI_COMM_WORLD, &req[nr++]);
        if (xm >= 0) MPI_Irecv(rbufXm[f], szX, MPI_DOUBLE, xm, 0, MPI_COMM_WORLD, &req[nr++]);
        if (yp >= 0) MPI_Irecv(rbufYp[f], szY, MPI_DOUBLE, yp, 3, MPI_COMM_WORLD, &req[nr++]);
        if (ym >= 0) MPI_Irecv(rbufYm[f], szY, MPI_DOUBLE, ym, 2, MPI_COMM_WORLD, &req[nr++]);
        if (zp >= 0) MPI_Irecv(rbufZp[f], szZ, MPI_DOUBLE, zp, 5, MPI_COMM_WORLD, &req[nr++]);
        if (zm >= 0) MPI_Irecv(rbufZm[f], szZ, MPI_DOUBLE, zm, 4, MPI_COMM_WORLD, &req[nr++]);
    }

    for (int f = 0; f < F; f++) {
        if (xp >= 0) MPI_Isend(sbufXp[f], szX, MPI_DOUBLE, xp, 0, MPI_COMM_WORLD, &req[nr++]);
        if (xm >= 0) MPI_Isend(sbufXm[f], szX, MPI_DOUBLE, xm, 1, MPI_COMM_WORLD, &req[nr++]);
        if (yp >= 0) MPI_Isend(sbufYp[f], szY, MPI_DOUBLE, yp, 2, MPI_COMM_WORLD, &req[nr++]);
        if (ym >= 0) MPI_Isend(sbufYm[f], szY, MPI_DOUBLE, ym, 3, MPI_COMM_WORLD, &req[nr++]);
        if (zp >= 0) MPI_Isend(sbufZp[f], szZ, MPI_DOUBLE, zp, 4, MPI_COMM_WORLD, &req[nr++]);
        if (zm >= 0) MPI_Isend(sbufZm[f], szZ, MPI_DOUBLE, zm, 5, MPI_COMM_WORLD, &req[nr++]);
    }

    /* interior stencil overlaps with initial halo comm. interior points [h,nx-h) x [h,ny-h) x [h,nz-h) need no ghost cells.*/
    for (int f = 0; f < F; f++) {
        double *cf = cur[f];
        double *nf = nxt[f];
        for (int k = h; k < nz - h; k++) {
            long offK = (k + h) * strideZ;
            for (int j = h; j < ny - h; j++) {
                long base = offK + (j + h) * strideY + h;
                for (int i = h; i < nx - h; i++) {
                    long idx = base + i;
                    double sum = cf[idx];
                    for (int s = 1; s <= h; s++) {
                        sum += cf[idx - s] + cf[idx + s] +
                               cf[idx - s * strideY] + cf[idx + s * strideY] +
                               cf[idx - s * strideZ] + cf[idx + s * strideZ];
                    }
                    nf[idx] = sum / intMVal;
                }
            }
        }
    }

    /* wait for ghost cells, then compute boundary stencil shells */
    MPI_Waitall(nr, req, MPI_STATUSES_IGNORE);

    /* Manual unpacking from Irecv with precomputed base offsets */
    for (int f = 0; f < F; f++) {
        double *cf = cur[f];

        if (xm >= 0) { 
            double *buf = rbufXm[f]; 
            long p = 0; 
            for (int k = 0; k < nz; k++) { 
                long bK = (k + h) * strideZ + h; 
                for (int j = 0; j < ny; j++) { 
                    long base = bK + (j + h) * strideY; 
                    for (int i = -h; i < 0; i++) {
                        cf[base + i] = buf[p++]; 
                    }
                } 
            } 
        }

        if (xp >= 0) { 
            double *buf = rbufXp[f]; 
            long p = 0; 
            for (int k = 0; k < nz; k++) { 
                long bK = (k + h) * strideZ + h; 
                for (int j = 0; j < ny; j++) { 
                    long base = bK + (j + h) * strideY; 
                    for (int i = nx; i < nx + h; i++) {
                        cf[base + i] = buf[p++]; 
                    }
                } 
            } 
        }

        if (ym >= 0) { 
            double *buf = rbufYm[f]; 
            long p = 0; 
            for (int k = 0; k < nz; k++) { 
                long bK = (k + h) * strideZ + h; 
                for (int j = -h; j < 0; j++) { 
                    long base = bK + (j + h) * strideY; 
                    for (int i = 0; i < nx; i++) {
                        cf[base + i] = buf[p++]; 
                    }
                } 
            } 
        }

        if (yp >= 0) { 
            double *buf = rbufYp[f]; 
            long p = 0; 
            for (int k = 0; k < nz; k++) { 
                long bK = (k + h) * strideZ + h; 
                for (int j = ny; j < ny + h; j++) { 
                    long base = bK + (j + h) * strideY; 
                    for (int i = 0; i < nx; i++) {
                        cf[base + i] = buf[p++]; 
                    }
                } 
            } 
        }

        if (zm >= 0) { 
            double *buf = rbufZm[f]; 
            long p = 0; 
            for (int k = -h; k < 0; k++) { 
                long bK = (k + h) * strideZ + h; 
                for (int j = 0; j < ny; j++) { 
                    long base = bK + (j + h) * strideY; 
                    for (int i = 0; i < nx; i++) {
                        cf[base + i] = buf[p++]; 
                    }
                } 
            } 
        }

        if (zp >= 0) { 
            double *buf = rbufZp[f]; 
            long p = 0; 
            for (int k = nz; k < nz + h; k++) { 
                long bK = (k + h) * strideZ + h; 
                for (int j = 0; j < ny; j++) { 
                    long base = bK + (j + h) * strideY; 
                    for (int i = 0; i < nx; i++) {
                        cf[base + i] = buf[p++]; 
                    }
                } 
            } 
        }
    }

    for (int r = 0; r < 6; r++) {
        int i0 = ranges[r][0], i1 = ranges[r][1];
        int j0 = ranges[r][2], j1 = ranges[r][3];
        int k0 = ranges[r][4], k1 = ranges[r][5];

        for (int f = 0; f < F; f++) {
            double *cf = cur[f];
            double *nf = nxt[f];
            for (int k = k0; k < k1; k++) {
                int lz = (iz == 0) ? (k < h ? k : h) : h;
                int rz = (iz == pz - 1) ? (nz - 1 - k < h ? nz - 1 - k : h) : h;
                long offK = (k + h) * strideZ;

                for (int j = j0; j < j1; j++) {
                    int ly = (iy == 0) ? (j < h ? j : h) : h;
                    int ry = (iy == py - 1) ? (ny - 1 - j < h ? ny - 1 - j : h) : h;
                    long base = offK + (j + h) * strideY + h;

                    for (int i = i0; i < i1; i++) {
                        int lx = (ix == 0) ? (i < h ? i : h) : h;
                        int rx = (ix == px - 1) ? (nx - 1 - i < h ? nx - 1 - i : h) : h;
                        long idx = base + i;
                        double sum = cf[idx];

                        /* Local valid divisor */
                        int localM = 1 + lx + rx + ly + ry + lz + rz;
                        
                        /* Flattened manual unrolls avoiding m++ on innermost steps */
                        for (int s = 1; s <= lx; s++) sum += cf[idx - s];
                        for (int s = 1; s <= rx; s++) sum += cf[idx + s];
                        for (int s = 1; s <= ly; s++) sum += cf[idx - s * strideY];
                        for (int s = 1; s <= ry; s++) sum += cf[idx + s * strideY];
                        for (int s = 1; s <= lz; s++) sum += cf[idx - s * strideZ];
                        for (int s = 1; s <= rz; s++) sum += cf[idx + s * strideZ];

                        nf[idx] = sum / localM;
                    }
                }
            }
        }
    }

    /* swap pointers: cur now holds timestep 1 result */
    double **tmp = cur; cur = nxt; nxt = tmp;

    /* main time loop: t=1 to T */
    for (int t = 1; t <= T; t++) {

        /* post halo exchange on current data — serves two purposes:
         1. ghost cells for cross-boundary isocount this timestep
         2. ghost cells for next timestep's boundary stencil */
        nr = 0;
        
        /* Manual packing for Isend */
        for (int f = 0; f < F; f++) {
            double *cf = cur[f];

            if (xm >= 0) { 
                double *buf = sbufXm[f]; 
                long p = 0; 
                for (int k = 0; k < nz; k++) { 
                    long bK = (k + h) * strideZ + h; 
                    for (int j = 0; j < ny; j++) { 
                        long base = bK + (j + h) * strideY; 
                        for (int i = 0; i < h; i++) {
                            buf[p++] = cf[base + i]; 
                        }
                    } 
                } 
            }

            if (xp >= 0) { 
                double *buf = sbufXp[f]; 
                long p = 0; 
                for (int k = 0; k < nz; k++) { 
                    long bK = (k + h) * strideZ + h; 
                    for (int j = 0; j < ny; j++) { 
                        long base = bK + (j + h) * strideY; 
                        for (int i = nx - h; i < nx; i++) {
                            buf[p++] = cf[base + i]; 
                        }
                    } 
                } 
            }

            if (ym >= 0) { 
                double *buf = sbufYm[f]; 
                long p = 0; 
                for (int k = 0; k < nz; k++) { 
                    long bK = (k + h) * strideZ + h; 
                    for (int j = 0; j < h; j++) { 
                        long base = bK + (j + h) * strideY; 
                        for (int i = 0; i < nx; i++) {
                            buf[p++] = cf[base + i]; 
                        }
                    } 
                } 
            }

            if (yp >= 0) { 
                double *buf = sbufYp[f]; 
                long p = 0; 
                for (int k = 0; k < nz; k++) { 
                    long bK = (k + h) * strideZ + h; 
                    for (int j = ny - h; j < ny; j++) { 
                        long base = bK + (j + h) * strideY; 
                        for (int i = 0; i < nx; i++) {
                            buf[p++] = cf[base + i]; 
                        }
                    } 
                } 
            }

            if (zm >= 0) { 
                double *buf = sbufZm[f]; 
                long p = 0; 
                for (int k = 0; k < h; k++) { 
                    long bK = (k + h) * strideZ + h; 
                    for (int j = 0; j < ny; j++) { 
                        long base = bK + (j + h) * strideY; 
                        for (int i = 0; i < nx; i++) {
                            buf[p++] = cf[base + i]; 
                        }
                    } 
                } 
            }

            if (zp >= 0) { 
                double *buf = sbufZp[f]; 
                long p = 0; 
                for (int k = nz - h; k < nz; k++) { 
                    long bK = (k + h) * strideZ + h; 
                    for (int j = 0; j < ny; j++) { 
                        long base = bK + (j + h) * strideY; 
                        for (int i = 0; i < nx; i++) {
                            buf[p++] = cf[base + i]; 
                        }
                    } 
                } 
            }
        }

        for (int f = 0; f < F; f++) {
            if (xp >= 0) MPI_Irecv(rbufXp[f], szX, MPI_DOUBLE, xp, 1, MPI_COMM_WORLD, &req[nr++]);
            if (xm >= 0) MPI_Irecv(rbufXm[f], szX, MPI_DOUBLE, xm, 0, MPI_COMM_WORLD, &req[nr++]);
            if (yp >= 0) MPI_Irecv(rbufYp[f], szY, MPI_DOUBLE, yp, 3, MPI_COMM_WORLD, &req[nr++]);
            if (ym >= 0) MPI_Irecv(rbufYm[f], szY, MPI_DOUBLE, ym, 2, MPI_COMM_WORLD, &req[nr++]);
            if (zp >= 0) MPI_Irecv(rbufZp[f], szZ, MPI_DOUBLE, zp, 5, MPI_COMM_WORLD, &req[nr++]);
            if (zm >= 0) MPI_Irecv(rbufZm[f], szZ, MPI_DOUBLE, zm, 4, MPI_COMM_WORLD, &req[nr++]);
        }

        for (int f = 0; f < F; f++) {
            if (xp >= 0) MPI_Isend(sbufXp[f], szX, MPI_DOUBLE, xp, 0, MPI_COMM_WORLD, &req[nr++]);
            if (xm >= 0) MPI_Isend(sbufXm[f], szX, MPI_DOUBLE, xm, 1, MPI_COMM_WORLD, &req[nr++]);
            if (yp >= 0) MPI_Isend(sbufYp[f], szY, MPI_DOUBLE, yp, 2, MPI_COMM_WORLD, &req[nr++]);
            if (ym >= 0) MPI_Isend(sbufYm[f], szY, MPI_DOUBLE, ym, 3, MPI_COMM_WORLD, &req[nr++]);
            if (zp >= 0) MPI_Isend(sbufZp[f], szZ, MPI_DOUBLE, zp, 4, MPI_COMM_WORLD, &req[nr++]);
            if (zm >= 0) MPI_Isend(sbufZm[f], szZ, MPI_DOUBLE, zm, 5, MPI_COMM_WORLD, &req[nr++]);
        }

        /* count interior isovalue edges while halo is in flight.
         only edges where both endpoints are within local domain (no ghost needed).
         crossing: (v1-iso)*(v2-iso) < 0, i.e. one above and one below. */
        for (int f = 0; f < F; f++) lcnt[f] = 0;

        for (int f = 0; f < F; f++) {
            double *cf = cur[f];
            long c = 0;
            for (int k = 0; k < nz; k++) {
                long offK = (k + h) * strideZ;
                for (int j = 0; j < ny; j++) {
                    long base = offK + (j + h) * strideY + h;
                    for (int i = 0; i < nx; i++) {
                        long idx = base + i;
                        double v = cf[idx] - iso;
                        if (i < nx - 1 && v * (cf[idx + 1] - iso) < 0.0) c++;
                        if (j < ny - 1 && v * (cf[idx + strideY] - iso) < 0.0) c++;
                        if (k < nz - 1 && v * (cf[idx + strideZ] - iso) < 0.0) c++;
                    }
                }
            }
            lcnt[f] = c;
        }

        /* wait for ghost cells */
        MPI_Waitall(nr, req, MPI_STATUSES_IGNORE);

        /* Manual unpacking from Irecv */
        for (int f = 0; f < F; f++) {
            double *cf = cur[f];

            if (xm >= 0) { 
                double *buf = rbufXm[f]; 
                long p = 0; 
                for (int k = 0; k < nz; k++) { 
                    long bK = (k + h) * strideZ + h; 
                    for (int j = 0; j < ny; j++) { 
                        long base = bK + (j + h) * strideY; 
                        for (int i = -h; i < 0; i++) {
                            cf[base + i] = buf[p++]; 
                        }
                    } 
                } 
            }

            if (xp >= 0) { 
                double *buf = rbufXp[f]; 
                long p = 0; 
                for (int k = 0; k < nz; k++) { 
                    long bK = (k + h) * strideZ + h; 
                    for (int j = 0; j < ny; j++) { 
                        long base = bK + (j + h) * strideY; 
                        for (int i = nx; i < nx + h; i++) {
                            cf[base + i] = buf[p++]; 
                        }
                    } 
                } 
            }

            if (ym >= 0) { 
                double *buf = rbufYm[f]; 
                long p = 0; 
                for (int k = 0; k < nz; k++) { 
                    long bK = (k + h) * strideZ + h; 
                    for (int j = -h; j < 0; j++) { 
                        long base = bK + (j + h) * strideY; 
                        for (int i = 0; i < nx; i++) {
                            cf[base + i] = buf[p++]; 
                        }
                    } 
                } 
            }

            if (yp >= 0) { 
                double *buf = rbufYp[f]; 
                long p = 0; 
                for (int k = 0; k < nz; k++) { 
                    long bK = (k + h) * strideZ + h; 
                    for (int j = ny; j < ny + h; j++) { 
                        long base = bK + (j + h) * strideY; 
                        for (int i = 0; i < nx; i++) {
                            cf[base + i] = buf[p++]; 
                        }
                    } 
                } 
            }

            if (zm >= 0) { 
                double *buf = rbufZm[f]; 
                long p = 0; 
                for (int k = -h; k < 0; k++) { 
                    long bK = (k + h) * strideZ + h; 
                    for (int j = 0; j < ny; j++) { 
                        long base = bK + (j + h) * strideY; 
                        for (int i = 0; i < nx; i++) {
                            cf[base + i] = buf[p++]; 
                        }
                    } 
                } 
            }

            if (zp >= 0) { 
                double *buf = rbufZp[f]; 
                long p = 0; 
                for (int k = nz; k < nz + h; k++) { 
                    long bK = (k + h) * strideZ + h; 
                    for (int j = 0; j < ny; j++) { 
                        long base = bK + (j + h) * strideY; 
                        for (int i = 0; i < nx; i++) {
                            cf[base + i] = buf[p++]; 
                        }
                    } 
                } 
            }
        }

        /* count cross-boundary edges using ghost cells
         * only the outgoing edge into ghost — interior edges already counted above */
        for (int f = 0; f < F; f++) {
            double *cf = cur[f];
            
            /* +x boundary */
            if (xp >= 0) {
                for (int k = 0; k < nz; k++) {
                    long offK = (k + h) * strideZ;
                    for (int j = 0; j < ny; j++) {
                        long idx = offK + (j + h) * strideY + h + (nx - 1);
                        double v = cf[idx] - iso;
                        if (v * (cf[idx + 1] - iso) < 0.0) lcnt[f]++;
                    }
                }
            }
            /* +y boundary */
            if (yp >= 0) {
                for (int k = 0; k < nz; k++) {
                    long base = (k + h) * strideZ + (ny - 1 + h) * strideY + h;
                    for (int i = 0; i < nx; i++) {
                        long idx = base + i;
                        double v = cf[idx] - iso;
                        if (v * (cf[idx + strideY] - iso) < 0.0) lcnt[f]++;
                    }
                }
            }
            /* +z boundary */
            if (zp >= 0) {
                long offK = (nz - 1 + h) * strideZ;
                for (int j = 0; j < ny; j++) {
                    long base = offK + (j + h) * strideY + h;
                    for (int i = 0; i < nx; i++) {
                        long idx = base + i;
                        double v = cf[idx] - iso;
                        if (v * (cf[idx + strideZ] - iso) < 0.0) lcnt[f]++;
                    }
                }
            }
        }

        /* wait for previous Ireduce before overwriting lcnt/gcnt. lcnt must not be modified while Ireduce is reading it */
        if (rreq != MPI_REQUEST_NULL) {
            MPI_Wait(&rreq, MPI_STATUS_IGNORE);
            if (rank == 0) {
                for (int f = 0; f < F; f++) {
                    res[(long)(rt - 1) * F + f] = gcnt[f];
                }
            }
        }

        /* post non-blocking reduce for this timestep's counts. will overlap with next stencil computation below */
        MPI_Ireduce(lcnt, gcnt, F, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD, &rreq);
        rt = t;

        /* compute next stencil using ghost cells already available from the halo exchange posted at the top of this iteration.
         runs while Ireduce is in progress (different buffers, safe) */
        if (t < T) {
            /* interior stencil — no boundary depth adjustment needed */
            for (int f = 0; f < F; f++) {
                double *cf = cur[f];
                double *nf = nxt[f];
                for (int k = h; k < nz - h; k++) {
                    long offK = (k + h) * strideZ;
                    for (int j = h; j < ny - h; j++) {
                        long base = offK + (j + h) * strideY + h;
                        for (int i = h; i < nx - h; i++) {
                            long idx = base + i;
                            double sum = cf[idx];
                            for (int s = 1; s <= h; s++) {
                                sum += cf[idx - s] + cf[idx + s] +
                                       cf[idx - s * strideY] + cf[idx + s * strideY] +
                                       cf[idx - s * strideZ] + cf[idx + s * strideZ];
                            }
                            nf[idx] = sum / intMVal;
                        }
                    }
                }
            }
            /* boundary shells — depth limited at global boundaries */
            for (int r = 0; r < 6; r++) {
                int i0 = ranges[r][0], i1 = ranges[r][1];
                int j0 = ranges[r][2], j1 = ranges[r][3];
                int k0 = ranges[r][4], k1 = ranges[r][5];

                for (int f = 0; f < F; f++) {
                    double *cf = cur[f];
                    double *nf = nxt[f];
                    for (int k = k0; k < k1; k++) {
                        int lz = (iz == 0) ? (k < h ? k : h) : h;
                        int rz = (iz == pz - 1) ? (nz - 1 - k < h ? nz - 1 - k : h) : h;
                        long offK = (k + h) * strideZ;

                        for (int j = j0; j < j1; j++) {
                            int ly = (iy == 0) ? (j < h ? j : h) : h;
                            int ry = (iy == py - 1) ? (ny - 1 - j < h ? ny - 1 - j : h) : h;
                            long base = offK + (j + h) * strideY + h;

                            for (int i = i0; i < i1; i++) {
                                int lx = (ix == 0) ? (i < h ? i : h) : h;
                                int rx = (ix == px - 1) ? (nx - 1 - i < h ? nx - 1 - i : h) : h;
                                long idx = base + i;
                                double sum = cf[idx];
                                
                                int localM = 1 + lx + rx + ly + ry + lz + rz;
                                
                                for (int s = 1; s <= lx; s++) sum += cf[idx - s];
                                for (int s = 1; s <= rx; s++) sum += cf[idx + s];
                                for (int s = 1; s <= ly; s++) sum += cf[idx - s * strideY];
                                for (int s = 1; s <= ry; s++) sum += cf[idx + s * strideY];
                                for (int s = 1; s <= lz; s++) sum += cf[idx - s * strideZ];
                                for (int s = 1; s <= rz; s++) sum += cf[idx + s * strideZ];
                                
                                nf[idx] = sum / localM;
                            }
                        }
                    }
                }
            }
            /* swap: cur = newly computed stencil result */
            tmp = cur; cur = nxt; nxt = tmp;
        }
    }

    /* collect last Ireduce result */
    MPI_Wait(&rreq, MPI_STATUS_IGNORE);
    if (rank == 0) {
        for (int f = 0; f < F; f++) {
            res[(long)(rt - 1) * F + f] = gcnt[f];
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double elapsed = MPI_Wtime() - t0;

    /* rank 0 prints T lines of F counts then elapsed time */
    if (rank == 0) {
        for (int t = 0; t < T; t++) {
            for (int f = 0; f < F; f++) {
                if (f > 0) printf(" ");
                printf("%ld", res[(long)t * F + f]);
            }
            printf("\n");
        }
        printf("%f\n", elapsed);
    }

    for (int f = 0; f < F; f++) {
        if (xm >= 0) { free(sbufXm[f]); free(rbufXm[f]); }
        if (xp >= 0) { free(sbufXp[f]); free(rbufXp[f]); }
        if (ym >= 0) { free(sbufYm[f]); free(rbufYm[f]); }
        if (yp >= 0) { free(sbufYp[f]); free(rbufYp[f]); }
        if (zm >= 0) { free(sbufZm[f]); free(rbufZm[f]); }
        if (zp >= 0) { free(sbufZp[f]); free(rbufZp[f]); }
    }
    
    free(sbufXm); free(sbufXp); free(sbufYm); free(sbufYp); free(sbufZm); free(sbufZp);
    free(rbufXm); free(rbufXp); free(rbufYm); free(rbufYp); free(rbufZm); free(rbufZp);

    for (int f = 0; f < F; f++) { 
        free(cur[f]); 
        free(nxt[f]); 
    }
    free(cur); free(nxt); free(req);
    free(lcnt); free(gcnt);
    if (rank == 0) free(res);

    MPI_Finalize();
    return 0;
}
