/* EarthquakeNPP benchmark: exact ETAS terms (ETH kernel, the benchmark's units), rates at any points,
 * point-in-polygon, in-region kernel fractions, cumulative compensators at any times, and catalog features.
 *
 * Units as in etas.evaluation: time in days, distance in km (haversine, R = 6378.1), rates per km^2 per day.
 * Kernel of source j (all quantities precomputed in Python):
 *   A_j  = k0 exp(a (m_j - mc))                 productivity (lnA_j its log)
 *   D_j  = d exp(gamma (m_j - mc))              aftershock-zone size (km^2)
 *   AS_j = A_j * pi / (rho D_j^rho)              productivity times the plane integral of the spatial kernel
 *   ASR_j = AS_j * fin_j                         ... times the in-region fraction of the spatial kernel
 *   rate(t, x) = mu + sum_{j before} A_j h(t - t_j) (r^2 + D_j)^(-1-rho),   h(s) = exp(-s/tau) (s + c)^(-1-omega)
 * Haversine from precomputed half-angle sines and cosines: sin((b - a)/2) = sin(b/2)cos(a/2) - cos(b/2)sin(a/2);
 * r^2 = 4 R^2 asin(sqrt(hv))^2 by the series of asin^2 (hv < 0.05, i.e. r < ~2900 km; error < 1e-12 relative).
 * The time integral I(x) = int_0^x h is tabulated on v = ln(x + c) (values and derivatives, cubic Hermite), so
 * the log of the Omori factor is shared. Sources sorted by time. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

static inline double itab_v(double v, double v0, double idv, int nt, const double *tI, const double *tM) {
    double s = (v - v0) * idv;
    s = fmin(fmax(s, 0.0), nt - 1.000001);
    int k = (int)s;
    double f = s - k, f2 = f * f, f3 = f2 * f;
    return (2 * f3 - 3 * f2 + 1) * tI[k] + (f3 - 2 * f2 + f) * tM[k] + (-2 * f3 + 3 * f2) * tI[k + 1] + (f3 - f2) * tM[k + 1];
}

static inline double asin2(double h) {
    return h * (1.0 + h * (1.0 / 3.0 + h * (8.0 / 45.0 + h * (4.0 / 35.0 + h * (0.08126984126984127
           + h * (0.06156806156806157 + h * (0.04871319157033443 + h * 0.03978243978243978)))))));
}

/* Geometry per point: sl = sin(lat/2), cl = cos(lat/2), so = sin(lon/2), co = cos(lon/2), ca = cos(lat). */
#define PAIR_R2(i_sl, i_cl, i_so, i_co, i_ca, j) ({ \
    double s1_ = sl[j] * (i_cl) - cl[j] * (i_sl); \
    double s2_ = so[j] * (i_co) - co[j] * (i_so); \
    R4 * asin2(s1_ * s1_ + (i_ca) * ca[j] * s2_ * s2_); })

/* For each event i in [i0, i1): sums over sources j < i (by position):
 *   lam  = sum A_j h (r^2 + D_j)^(-1-rho)          (add mu outside)
 *   gP   = sum AS_j h,  gR = sum ASR_j h            (add mu * area outside)
 *   LP   = sum AS_j I(t_i - t_j), LR = sum ASR_j I   (cumulative compensators without background) */
void etas_events(int n, const double *t, const double *sl, const double *cl, const double *so, const double *co,
                 const double *ca, const double *lnA, const double *D, const double *AS, const double *ASR,
                 int i0, int i1, double c, double omega, double tau, double rho, double RE,
                 double v0, double dv, int nt, const double *tI, const double *tM,
                 double *lam, double *gP, double *gR, double *LP, double *LR) {
    const double op = 1.0 + omega, rp = 1.0 + rho, itau = 1.0 / tau, idv = 1.0 / dv, R4 = 4.0 * RE * RE;
    (void)n;
    #pragma omp parallel for schedule(dynamic, 8)
    for (int i = i0; i < i1; i++) {
        const double ti = t[i], isl = sl[i], icl = cl[i], iso = so[i], ico = co[i], ica = ca[i];
        double s_lam = 0, s_gP = 0, s_gR = 0, s_LP = 0, s_LR = 0;
        #pragma omp simd reduction(+:s_lam, s_gP, s_gR, s_LP, s_LR)
        for (int j = 0; j < i; j++) {
            double dt = ti - t[j];
            double v = log(dt + c);
            double e1 = -dt * itau - op * v;
            double r2 = PAIR_R2(isl, icl, iso, ico, ica, j);
            double h = exp(e1);
            s_lam += exp(lnA[j] + e1 - rp * log(r2 + D[j]));
            s_gP += AS[j] * h;
            s_gR += ASR[j] * h;
            double I = itab_v(v, v0, idv, nt, tI, tM);
            s_LP += AS[j] * I;
            s_LR += ASR[j] * I;
        }
        lam[i - i0] = s_lam; gP[i - i0] = s_gP; gR[i - i0] = s_gR; LP[i - i0] = s_LP; LR[i - i0] = s_LR;
    }
}

static inline int n_before(int n, const double *t, double tq) {
    int lo_i = 0, hi_i = n;
    while (lo_i < hi_i) { int mid = (lo_i + hi_i) >> 1; if (t[mid] < tq) lo_i = mid + 1; else hi_i = mid; }
    return lo_i;
}

/* Triggered rate at query points (radians) from sources with t_j < qt (add mu outside); also gR = sum ASR_j h. */
void rate_at(int nq, const double *qt, const double *qla, const double *qlo,
             int n, const double *t, const double *sl, const double *cl, const double *so, const double *co,
             const double *ca, const double *lnA, const double *D, const double *ASR,
             double c, double omega, double tau, double rho, double RE, double *out, double *outg) {
    const double op = 1.0 + omega, rp = 1.0 + rho, itau = 1.0 / tau, R4 = 4.0 * RE * RE;
    #pragma omp parallel for schedule(dynamic, 16)
    for (int k = 0; k < nq; k++) {
        const double tq = qt[k];
        const double isl = sin(0.5 * qla[k]), icl = cos(0.5 * qla[k]), iso = sin(0.5 * qlo[k]), ico = cos(0.5 * qlo[k]);
        const double ica = cos(qla[k]);
        int m = n_before(n, t, tq);
        double s = 0, g = 0;
        #pragma omp simd reduction(+:s, g)
        for (int j = 0; j < m; j++) {
            double dt = tq - t[j];
            double e1 = -dt * itau - op * log(dt + c);
            double r2 = PAIR_R2(isl, icl, iso, ico, ica, j);
            s += exp(lnA[j] + e1 - rp * log(r2 + D[j]));
            g += ASR[j] * exp(e1);
        }
        out[k] = s;
        outg[k] = g;
    }
}

/* Cumulative compensators (without background) at times Tq: sum over t_j < Tq of W_j I(Tq - t_j), two weight sets. */
void cum_at(int nq, const double *Tq, int n, const double *t, const double *W1, const double *W2, double c,
            double v0, double dv, int nt, const double *tI, const double *tM, double *o1, double *o2) {
    const double idv = 1.0 / dv;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int k = 0; k < nq; k++) {
        int m = n_before(n, t, Tq[k]);
        double s1 = 0, s2 = 0;
        #pragma omp simd reduction(+:s1, s2)
        for (int j = 0; j < m; j++) {
            double I = itab_v(log(Tq[k] - t[j] + c), v0, idv, nt, tI, tM);
            s1 += W1[j] * I;
            s2 += W2[j] * I;
        }
        o1[k] = s1; o2[k] = s2;
    }
}

/* Point in polygon (crossing number), polygon vertices (px, py) in degrees, points (x, y) in degrees. */
static inline int pip1(double x, double y, int nv, const double *px, const double *py) {
    int in = 0;
    for (int a = 0, b = nv - 1; a < nv; b = a++) {
        if (((py[a] > y) != (py[b] > y)) && (x < (px[b] - px[a]) * (y - py[a]) / (py[b] - py[a]) + px[a])) in = !in;
    }
    return in;
}

void pip(int np, const double *x, const double *y, int nv, const double *px, const double *py, int8_t *out) {
    #pragma omp parallel for schedule(static)
    for (int k = 0; k < np; k++) out[k] = (int8_t)pip1(x[k], y[k], nv, px, py);
}

/* splitmix64 */
static inline uint64_t sm64(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline double unif(uint64_t *s) { return (sm64(s) >> 11) * (1.0 / 9007199254740992.0); }

/* In-region fraction of each source's spatial kernel (r^2 + D)^(-1-rho): stratified radial quantiles (K_r) times
 * evenly spaced bearings with a random offset (K_th). Source position in degrees (la0, lo0). km_deg: km per degree. */
void fin_kernel(int n, const double *la0, const double *lo0, const double *D, double rho, int K_r, int K_th,
                uint64_t seed, double km_deg, int nv, const double *px, const double *py, double *out) {
    #pragma omp parallel for schedule(dynamic, 64)
    for (int j = 0; j < n; j++) {
        uint64_t s = seed ^ (0x9E3779B97F4A7C15ULL * (uint64_t)(j + 1));
        double cl = cos(la0[j] * M_PI / 180.0);
        int cnt = 0;
        for (int a = 0; a < K_r; a++) {
            double u = (a + unif(&s)) / K_r;
            double r = sqrt(D[j] * (pow(1.0 - u, -1.0 / rho) - 1.0));
            double th0 = 2.0 * M_PI * unif(&s) / K_th;
            for (int b = 0; b < K_th; b++) {
                double th = th0 + 2.0 * M_PI * b / K_th;
                double la = la0[j] + r * cos(th) / km_deg;
                double lo = lo0[j] + r * sin(th) / (km_deg * cl);
                cnt += pip1(la, lo, nv, px, py);
            }
        }
        out[j] = (double)cnt / (K_r * K_th);
    }
}

/* Catalog features at query points: only quakes with t_j < qt count; windows measured back from qt.
 * Coordinates in degrees here (equirectangular distances at the query's latitude; km_deg km per degree).
 * Radii R[0..nr) ascending, windows T[0..nw) ascending (T[nw-1] is the lookback); nr, nw <= 16.
 * out per query (NF = 3 nr nw + nr + nw):
 *   cnt[a][b]  number within R[a] and T[b]
 *   mmax[a][b] largest magnitude within R[a] and T[b] (-9 if none)
 *   last[a]    days since the last quake within R[a] (T[nw-1] if none)
 *   near[b]    distance (km) to the nearest quake of the last T[b] days (anywhere; 999 if none)
 *   mom[a][b]  sum of 10^(1.5 (m - mref)) within R[a] and T[b] */
int feat_size(int nr, int nw) { return 3 * nr * nw + nr + nw; }

void feats(int nq, const double *qt, const double *qla, const double *qlo,
           int n, const double *t, const double *la, const double *lo, const double *m, double mref,
           int nr, const double *R, int nw, const double *T, double km_deg, double *out) {
    const int NF = 3 * nr * nw + nr + nw;
    const double Rmax = R[nr - 1], Tmax = T[nw - 1];
    #pragma omp parallel for schedule(dynamic, 32)
    for (int k = 0; k < nq; k++) {
        double *o = out + (size_t)k * NF;
        double cnt[256], mmax[256], mom[256], last[16], near2[16];
        for (int f = 0; f < nr * nw; f++) { cnt[f] = 0; mmax[f] = -9.0; mom[f] = 0; }
        for (int a = 0; a < nr; a++) last[a] = -1.0;
        for (int b = 0; b < nw; b++) near2[b] = 1e300;
        const double tq = qt[k], laq = qla[k], loq = qlo[k];
        const double ky = km_deg, kx = km_deg * cos(laq * M_PI / 180.0);
        const double R2max = Rmax * Rmax;
        int j0 = n_before(n, t, tq);
        for (int j = j0 - 1; j >= 0; j--) {
            double e = tq - t[j];
            if (e > Tmax) break;
            double dy = (la[j] - laq) * ky, dx = (lo[j] - loq) * kx;
            double r2 = dx * dx + dy * dy;
            int b = 0;
            while (b < nw && e > T[b]) b++;
            if (r2 < near2[b]) near2[b] = r2;
            if (r2 > R2max) continue;
            int a = 0;
            while (a < nr && r2 > R[a] * R[a]) a++;
            int f = a * nw + b;
            cnt[f] += 1.0;
            if (m[j] > mmax[f]) mmax[f] = m[j];
            mom[f] += pow(10.0, 1.5 * (m[j] - mref));
            if (last[a] < 0) last[a] = e;
        }
        for (int a = 0; a < nr; a++)
            for (int b = 1; b < nw; b++) {
                int f = a * nw + b, g = f - 1;
                cnt[f] += cnt[g]; mom[f] += mom[g]; if (mmax[g] > mmax[f]) mmax[f] = mmax[g];
            }
        for (int a = 1; a < nr; a++)
            for (int b = 0; b < nw; b++) {
                int f = a * nw + b, g = f - nw;
                cnt[f] += cnt[g]; mom[f] += mom[g]; if (mmax[g] > mmax[f]) mmax[f] = mmax[g];
            }
        for (int a = 1; a < nr; a++)
            if (last[a - 1] >= 0 && (last[a] < 0 || last[a - 1] < last[a])) last[a] = last[a - 1];
        for (int b = 1; b < nw; b++) if (near2[b - 1] < near2[b]) near2[b] = near2[b - 1];
        int p = 0;
        for (int f = 0; f < nr * nw; f++) o[p++] = cnt[f];
        for (int f = 0; f < nr * nw; f++) o[p++] = mmax[f];
        for (int a = 0; a < nr; a++) o[p++] = last[a] < 0 ? Tmax : last[a];
        for (int b = 0; b < nw; b++) o[p++] = near2[b] > 1e299 ? 999.0 : sqrt(near2[b]);
        for (int f = 0; f < nr * nw; f++) o[p++] = mom[f];
    }
}

/* ---------------- free (Gaussian-kernel) background ----------------
 * kde_at: sum_i w_i exp(-r^2 / (2 bw2)) / (2 pi bw2) at query points (degrees); components sorted by latitude
 * (degrees); haversine distances (R); components beyond ncut * bw are skipped (relative error < exp(-ncut^2/2)). */
void kde_at(int nq, const double *qla, const double *qlo, int n, const double *la, const double *lo,
            const double *w, double bw2, double R, double ncut, double *out) {
    const double bw = sqrt(bw2), rcut = ncut * bw, rcut2 = rcut * rcut, kmdeg = R * M_PI / 180.0;
    const double dlat = rcut / kmdeg * 1.000001, inv2 = 0.5 / bw2, norm = 1.0 / (2.0 * M_PI * bw2), R4 = 4.0 * R * R;
    #pragma omp parallel for schedule(dynamic, 64)
    for (int k = 0; k < nq; k++) {
        const double lq = qla[k], oq = qlo[k];
        const double qlr = lq * M_PI / 180.0, qor = oq * M_PI / 180.0, cq = cos(qlr);
        double cmin = cos((fabs(lq) + dlat) * M_PI / 180.0);
        if (cmin < 1e-6) cmin = 1e-6;
        const double dlon = rcut / (kmdeg * cmin) * 1.000001;
        int lo_i = 0, hi_i = n;
        while (lo_i < hi_i) { int mid = (lo_i + hi_i) >> 1; if (la[mid] < lq - dlat) lo_i = mid + 1; else hi_i = mid; }
        double s = 0;
        for (int i = lo_i; i < n && la[i] <= lq + dlat; i++) {
            if (fabs(lo[i] - oq) > dlon) continue;
            double lr = la[i] * M_PI / 180.0, orr = lo[i] * M_PI / 180.0;
            double s1 = sin(0.5 * (lr - qlr)), s2 = sin(0.5 * (orr - qor));
            double r2 = R4 * asin2(s1 * s1 + cq * cos(lr) * s2 * s2);
            if (r2 > rcut2) continue;
            s += w[i] * exp(-r2 * inv2);
        }
        out[k] = s * norm;
    }
}

/* In-region fraction of each Gaussian component N(0, bw^2 I) (km): stratified Rayleigh radii (K_r) times evenly spaced
 * bearings with a random offset (K_th). */
void fin_gauss(int n, const double *la0, const double *lo0, double bw, int K_r, int K_th, uint64_t seed, double km_deg,
               int nv, const double *px, const double *py, double *out) {
    #pragma omp parallel for schedule(dynamic, 64)
    for (int j = 0; j < n; j++) {
        uint64_t s = seed ^ (0x9E3779B97F4A7C15ULL * (uint64_t)(j + 7));
        double cl = cos(la0[j] * M_PI / 180.0);
        int cnt = 0;
        for (int a = 0; a < K_r; a++) {
            double u = (a + unif(&s)) / K_r;
            double r = bw * sqrt(-2.0 * log(1.0 - u));
            double th0 = 2.0 * M_PI * unif(&s) / K_th;
            for (int b = 0; b < K_th; b++) {
                double th = th0 + 2.0 * M_PI * b / K_th;
                cnt += pip1(la0[j] + r * cos(th) / km_deg, lo0[j] + r * sin(th) / (km_deg * cl), nv, px, py);
            }
        }
        out[j] = (double)cnt / (K_r * K_th);
    }
}
