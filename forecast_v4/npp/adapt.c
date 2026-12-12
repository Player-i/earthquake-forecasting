/* ETAS with an adaptive (variable-bandwidth) Gaussian background, in the style of Helmstetter, Kagan and Jackson (2007)
 * and Zhuang, Ogata and Vere-Jones (2002): background component i (a fitted target quake) has the Gaussian kernel
 * N(r; bw_i), bw_i = max(distance to its k-th nearest other quake, floor). New file (pre-publication step 4); the
 * frozen pipeline is untouched. Distances: haversine (R = 6378.1 km) through the asin^2 series, as npp.c. */
#include <math.h>
#include <stdlib.h>
#include <stdint.h>
#include <omp.h>

static inline double asin2(double h) {
    return h * (1.0 + h * (1.0 / 3.0 + h * (8.0 / 45.0 + h * (4.0 / 35.0 + h * (0.08126984126984127
           + h * (0.06156806156806157 + h * (0.04871319157033443 + h * 0.03978243978243978)))))));
}

static inline int first_ge(const double *x, int lo_i, int hi_i, double v) {
    while (lo_i < hi_i) { int mid = (lo_i + hi_i) >> 1; if (x[mid] < v) lo_i = mid + 1; else hi_i = mid; }
    return lo_i;
}

/* Leave-one-out neighbour structure, components sorted by latitude (degrees): row i lists the components j != i with
 * r_ij <= cut * bw_i, value N(r_ij; bw_i) = exp(-r^2 / (2 bw_i^2)) / (2 pi bw_i^2). fill = 0: counts into offs[i + 1];
 * fill = 1: entries from offs[i]. */
void bg_pairs(int fill, int n, const double *la, const double *lo, const double *bw, double cut, double R,
              int64_t *offs, int32_t *nbr, double *kv) {
    const double kmdeg = R * M_PI / 180.0, R4 = 4.0 * R * R;
    #pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < n; i++) {
        const double rc = cut * bw[i], rc2 = rc * rc, dlat = rc / kmdeg * 1.000001;
        double cmin = cos((fabs(la[i]) + dlat) * M_PI / 180.0);
        if (cmin < 1e-6) cmin = 1e-6;
        const double dlon = rc / (kmdeg * cmin) * 1.000001;
        const double li = la[i] * M_PI / 180.0, oi = lo[i] * M_PI / 180.0, ci = cos(li);
        const double ib = 0.5 / (bw[i] * bw[i]), nm = 1.0 / (2.0 * M_PI * bw[i] * bw[i]);
        int j0 = first_ge(la, 0, n, la[i] - dlat);
        int64_t k = fill ? offs[i] : 0;
        for (int j = j0; j < n && la[j] <= la[i] + dlat; j++) {
            if (j == i || fabs(lo[j] - lo[i]) > dlon) continue;
            const double lj = la[j] * M_PI / 180.0, oj = lo[j] * M_PI / 180.0;
            const double s1 = sin(0.5 * (lj - li)), s2 = sin(0.5 * (oj - oi));
            const double r2 = R4 * asin2(s1 * s1 + ci * cos(lj) * s2 * s2);
            if (r2 > rc2) continue;
            if (fill) { nbr[k] = j; kv[k] = nm * exp(-r2 * ib); }
            k++;
        }
        if (!fill) offs[i + 1] = k;
    }
}

/* out[orig[j]] = sum over rows i of p[orig[i]] * kv for entries j of row i (NaN or zero p skipped); static schedule and
 * per-thread buffers reduced in a fixed order, so the sums are reproducible for a fixed thread count. */
void bg_scatter(int n, const int64_t *offs, const int32_t *nbr, const double *kv, const int32_t *orig, const double *p,
                double *out) {
    const int nth = omp_get_max_threads();
    double *buf = calloc((size_t)nth * n, sizeof(double));
    #pragma omp parallel
    {
        double *b = buf + (size_t)omp_get_thread_num() * n;
        #pragma omp for schedule(static)
        for (int i = 0; i < n; i++) {
            const double pi = p[orig[i]];
            if (!(pi == pi) || pi == 0.0) continue;
            for (int64_t k = offs[i]; k < offs[i + 1]; k++) b[nbr[k]] += pi * kv[k];
        }
    }
    for (int j = 0; j < n; j++) {
        double s = 0.0;
        for (int t = 0; t < nth; t++) s += buf[(size_t)t * n + j];
        out[orig[j]] = s;
    }
    free(buf);
}

/* Triggering pass of the expectation step (etasfast's pairs): w[p] = g_ij, trig[j] = sum_i g_ij (xi = 1). */
void trig_pass(int ns, const int64_t *offs, const int32_t *tgt, const double *s2, const double *dt, const double *msrc,
               int nt, double logk0, double a, double c, double omega, double tau, double d, double gam, double rho,
               double *w, double *trig) {
    const double inv_tau = 1.0 / tau, op = 1.0 + omega, rp = 1.0 + rho;
    const int nth = omp_get_max_threads();
    double *buf = calloc((size_t)nth * nt, sizeof(double));
    #pragma omp parallel
    {
        double *b = buf + (size_t)omp_get_thread_num() * nt;
        #pragma omp for schedule(static)
        for (int i = 0; i < ns; i++) {
            const double Ai = logk0 + a * msrc[i], Di = d * exp(gam * msrc[i]);
            for (int64_t q = offs[i]; q < offs[i + 1]; q++) {
                const double g = exp(Ai - dt[q] * inv_tau - op * log(dt[q] + c) - rp * log(s2[q] + Di));
                w[q] = g;
                b[tgt[q]] += g;
            }
        }
    }
    for (int j = 0; j < nt; j++) {
        double s = 0.0;
        for (int t = 0; t < nth; t++) s += buf[(size_t)t * nt + j];
        trig[j] = s;
    }
    free(buf);
}

/* Background density sum_i w_i N(r; bw_i) at query points (degrees). Components sorted by (bandwidth group,
 * latitude); group g spans [goff[g], goff[g + 1]) and has largest bandwidth gbw[g]; components beyond cut * bw_i skipped. */
void kde_var_at(int nq, const double *qla, const double *qlo, int ng, const int64_t *goff, const double *gbw,
                const double *la, const double *lo, const double *w, const double *bw, double cut, double R, double *out) {
    const double kmdeg = R * M_PI / 180.0, R4 = 4.0 * R * R;
    #pragma omp parallel for schedule(dynamic, 64)
    for (int k = 0; k < nq; k++) {
        const double lq = qla[k], oq = qlo[k], qlr = lq * M_PI / 180.0, qor = oq * M_PI / 180.0, cq = cos(qlr);
        double s = 0.0;
        for (int g = 0; g < ng; g++) {
            const double rc = cut * gbw[g], dlat = rc / kmdeg * 1.000001;
            double cmin = cos((fabs(lq) + dlat) * M_PI / 180.0);
            if (cmin < 1e-6) cmin = 1e-6;
            const double dlon = rc / (kmdeg * cmin) * 1.000001;
            int i = first_ge(la, (int)goff[g], (int)goff[g + 1], lq - dlat);
            for (; i < goff[g + 1] && la[i] <= lq + dlat; i++) {
                if (fabs(lo[i] - oq) > dlon) continue;
                const double lr = la[i] * M_PI / 180.0, orr = lo[i] * M_PI / 180.0;
                const double s1 = sin(0.5 * (lr - qlr)), s2 = sin(0.5 * (orr - qor));
                const double r2 = R4 * asin2(s1 * s1 + cq * cos(lr) * s2 * s2);
                const double rci = cut * bw[i];
                if (r2 > rci * rci) continue;
                s += w[i] * exp(-0.5 * r2 / (bw[i] * bw[i])) / (2.0 * M_PI * bw[i] * bw[i]);
            }
        }
        out[k] = s;
    }
}

static inline int pip1(double x, double y, int nv, const double *px, const double *py) {
    int in = 0;
    for (int a = 0, b = nv - 1; a < nv; b = a++)
        if (((py[a] > y) != (py[b] > y)) && (x < (px[b] - px[a]) * (y - py[a]) / (py[b] - py[a]) + px[a])) in = !in;
    return in;
}

static inline uint64_t sm64(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline double unif(uint64_t *s) { return (sm64(s) >> 11) * (1.0 / 9007199254740992.0); }

/* In-region fraction of each component's Gaussian (own bandwidth): stratified Rayleigh radii x evenly spaced bearings. */
void fin_gauss_var(int n, const double *la0, const double *lo0, const double *bw, int K_r, int K_th, uint64_t seed,
                   double km_deg, int nv, const double *px, const double *py, double *out) {
    #pragma omp parallel for schedule(dynamic, 64)
    for (int j = 0; j < n; j++) {
        uint64_t s = seed ^ (0x9E3779B97F4A7C15ULL * (uint64_t)(j + 7));
        const double cl = cos(la0[j] * M_PI / 180.0);
        int cnt = 0;
        for (int a = 0; a < K_r; a++) {
            const double u = (a + unif(&s)) / K_r, r = bw[j] * sqrt(-2.0 * log(1.0 - u));
            const double th0 = 2.0 * M_PI * unif(&s) / K_th;
            for (int b = 0; b < K_th; b++) {
                const double th = th0 + 2.0 * M_PI * b / K_th;
                cnt += pip1(la0[j] + r * cos(th) / km_deg, lo0[j] + r * sin(th) / (km_deg * cl), nv, px, py);
            }
        }
        out[j] = (double)cnt / (K_r * K_th);
    }
}
