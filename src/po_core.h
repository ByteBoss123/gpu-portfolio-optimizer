// Long-only mean-variance optimizer core (capped-simplex projection) shared by CPU and CUDA drivers.
#pragma once
#include <math.h>
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

constexpr int MAXA = 32;

// ---------------- (2) long-only mean-variance portfolio optimization ----------------
// minimize  w' S w - lam * mu' w   subject to  sum(w) = 1,  0 <= w_i <= cap
// solved by FISTA (accelerated projected gradient) with step 1/Lip, Lip = 2 * largest eigenvalue of S.
// Projection onto the capped simplex: find tau with sum clip(v_i - tau, 0, cap) = 1 by bisection.
HD inline void project_capped_simplex(const double* v, double* out, int n, double cap) {
    double lo = -1.0, hi = 1.0;
    for (int i = 0; i < n; ++i) { lo = fmin(lo, v[i] - cap); hi = fmax(hi, v[i]); }
    for (int it = 0; it < 100; ++it) {
        double tau = 0.5 * (lo + hi), s = 0;
        for (int i = 0; i < n; ++i) s += fmin(fmax(v[i] - tau, 0.0), cap);
        if (s > 1.0) lo = tau; else hi = tau;
    }
    double tau = 0.5 * (lo + hi);
    for (int i = 0; i < n; ++i) out[i] = fmin(fmax(v[i] - tau, 0.0), cap);
}
