# RXN cloud CPU comparison (2027-01-01)
Source: 3c1187d10d4ecd375f0be38dd7b301becd33929d, production implementation retained from eba7f15. AMD EPYC 9V74 virtual machine, GCC 14.2.0, actual Linux taskset affinity CPUs 0–3; no Windows benchmark. OpenBLAS 0.3.30 ILP64 reported SkylakeX; Debian reference BLAS (Netlib) measured only at one thread. Virtual CPU scheduling is noisy; timings on this instance only, no SOTA claim.

Reproduce: run `taskset -c 0-3 bash cloud-bench/run.sh > cloud-bench/environment.txt 2>&1` from repository root with GCC and NumPy's bundled OpenBLAS library installed, plus libblas. Compiler flags -O2 -DNDEBUG -ffp-contract=off -pthread, identical deterministic float32 row-major input, alpha=1 beta=0, contiguous square M=K=N=128/512/1024, RXN strict mode, one and four workers; OpenBLAS thread count set/read back. Each method warmed once after RXN reference, five rotating rounds of three calls, median-of-round medians. Conversion full path includes F32->F64 A/B and F64->F32 C, all preallocated. Pure DGEMM excludes both conversions, and SGEMM uses different accumulation semantics; neither is a strictly equivalent end-to-end reference. Netlib full uses one thread only. Timers exclude error checks. Workspaces allocated before timing; packing internally incurred by libraries included in timing.

| workers / size | RXN strict F32 ms | OpenBLAS DGEMM full ms | pure DGEMM ms | SGEMM ms | Netlib full ms |
|---|---:|---:|---:|---:|---:|
| 1 / 128 | 0.1159 | 0.1228 | 0.0924 | 0.0478 | 5.4014 |
| 1 / 512 | 6.9343 | 8.2363 | 8.0323 | 3.2156 | 65.4880 |
| 1 / 1024 | 79.9528 | 68.7182 | 72.5602 | 33.4350 | 577.7911 |
| 4 / 128 | 0.2368 | 0.1152 | 0.0602 | 0.0310 | — |
| 4 / 512 | 15.2766 | 12.0246 | 11.8699 | 6.2651 | — |
| 4 / 1024 | 57.7198 | 52.8998 | 51.2819 | 28.1809 | — |

135 round medians/405 timed calls, plus 21 cancellation records. All ordinary-input strict RXN outputs match its warmup exactly; 16 independently computed float-rounded long-double reference entries match per call. DGEMM outputs match RXN element-wise on ordinary inputs; SGEMM differs (max error in summary.csv). Strong cancellation test expects 1; RXN returns 1, OpenBLAS returns 0 at n=1024, confirming different numerical semantics. RXN 1-thread 1024³ is 7.23× faster than serial Netlib, but not faster than OpenBLAS. Large virtualization noise e.g. OpenBLAS full 4-thread 128³ 0.0933–24.9563ms across round medians; no inference of scaling or SOTA. No binaries included. This is a GEMM benchmark, not whole-library performance.
