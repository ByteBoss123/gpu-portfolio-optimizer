// OpenMP CPU driver for the batched portfolio optimizer (same algorithm as portfolio_gpu.cu).
// Usage: portfolio_cpu portfolio <po_dir> <out_weights.bin> <iters>
#include <omp.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "po_core.h"

template <class T> static std::vector<T> load(const std::string& p, size_t n) {
    std::vector<T> v(n); FILE* f = fopen(p.c_str(), "rb");
    if (!f || fread(v.data(), sizeof(T), n, f) != n) { fprintf(stderr, "bad read %s\n", p.c_str()); exit(1); }
    fclose(f); return v;
}
static std::vector<int> meta(const std::string& p, int n) {
    std::vector<int> m(n); FILE* f = fopen(p.c_str(), "r");
    for (int i = 0; i < n; ++i) if (fscanf(f, "%d", &m[i]) != 1) { fprintf(stderr, "bad meta\n"); exit(1); }
    fclose(f); return m;
}

static void fista_cpu(const double* S, const double* mu, double lam, double lip, int n, double cap, int iters,
                      double* w) {
    double x[MAXA], y[MAXA], xn[MAXA], g[MAXA], v[MAXA], t = 1.0;
    for (int i = 0; i < n; ++i) x[i] = y[i] = 1.0 / n;
    for (int it = 0; it < iters; ++it) {
        for (int i = 0; i < n; ++i) {
            double s = 0; for (int j = 0; j < n; ++j) s += S[i * n + j] * y[j];
            g[i] = 2.0 * s - lam * mu[i]; v[i] = y[i] - g[i] / lip;
        }
        project_capped_simplex(v, xn, n, cap);
        double tn = 0.5 * (1.0 + sqrt(1.0 + 4.0 * t * t));
        for (int i = 0; i < n; ++i) { y[i] = xn[i] + (t - 1.0) / tn * (xn[i] - x[i]); x[i] = xn[i]; }
        t = tn;
    }
    for (int i = 0; i < n; ++i) w[i] = x[i];
}

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: quant_cpu backtest|portfolio ...\n"); return 1; }
    std::string mode = argv[1], dir = argv[2];
    {
        auto m = meta(dir + "/meta.txt", 3);  // NP n iters_default
        int NP = m[0], n = m[1], iters = argc > 4 ? atoi(argv[4]) : m[2];
        auto S = load<double>(dir + "/cov.bin", (size_t)NP * n * n);
        auto mu = load<double>(dir + "/mu.bin", (size_t)NP * n);
        auto lam = load<double>(dir + "/lam.bin", NP);
        auto lip = load<double>(dir + "/lip.bin", NP);
        std::vector<double> W((size_t)NP * n);
        double t = omp_get_wtime();
#pragma omp parallel for schedule(static)
        for (int p = 0; p < NP; ++p) fista_cpu(&S[(size_t)p * n * n], &mu[(size_t)p * n], lam[p], lip[p], n, 0.2, iters, &W[(size_t)p * n]);
        double sec = omp_get_wtime() - t;
        FILE* f = fopen(argv[3], "wb"); fwrite(W.data(), sizeof(double), W.size(), f); fclose(f);
        printf("{\"engine\":\"cpu_openmp\",\"mode\":\"portfolio\",\"threads\":%d,\"problems\":%d,\"assets\":%d,\"iters\":%d,\"seconds\":%.4f}\n",
               omp_get_max_threads(), NP, n, iters, sec);
    }
    return 0;
}
