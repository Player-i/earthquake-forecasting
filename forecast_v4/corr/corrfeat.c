/* Forecast v4 corr: short-window catalog counts at query points.
 * Only quakes reported before the query time count (t_j < qt - delay); windows are measured back from the
 * query time itself (elapsed = qt - t_j <= T), as in forecast_v3/featc.c.
 * Coordinates in radians, times in days, distances in km; catalogue sorted by time.
 * out (nq x nr*nt): count within R[a] (outer) and T[b] (inner). */
#include <math.h>
#include <stddef.h>

static inline double hav_km(double la1, double lo1, double la2, double lo2) {
    double s1 = sin(0.5 * (la2 - la1)), s2 = sin(0.5 * (lo2 - lo1));
    double h = s1 * s1 + cos(la1) * cos(la2) * s2 * s2;
    if (h > 1.0) h = 1.0;
    return 2.0 * 6378.1 * asin(sqrt(h));
}

void win_counts(int nq, const double *qt, const double *qla, const double *qlo, double delay,
                int n, const double *t, const double *la, const double *lo,
                int nr, const double *R, int nt, const double *T, double *out) {
    double Tmax = 0.0, Rmax = 0.0;
    for (int b = 0; b < nt; b++) if (T[b] > Tmax) Tmax = T[b];
    for (int a = 0; a < nr; a++) if (R[a] > Rmax) Rmax = R[a];
    int nf = nr * nt;
    #pragma omp parallel for schedule(dynamic, 64)
    for (int k = 0; k < nq; k++) {
        double *o = out + (size_t)k * nf;
        for (int f = 0; f < nf; f++) o[f] = 0.0;
        double tq = qt[k] - delay;
        int lo_i = 0, hi_i = n;
        while (lo_i < hi_i) { int mid = (lo_i + hi_i) / 2; if (t[mid] < tq) lo_i = mid + 1; else hi_i = mid; }
        for (int j = lo_i - 1; j >= 0; j--) {
            double e = qt[k] - t[j];
            if (e > Tmax) break;
            if (fabs(la[j] - qla[k]) * 6378.1 > Rmax) continue;
            double r = hav_km(qla[k], qlo[k], la[j], lo[j]);
            for (int a = 0; a < nr; a++) {
                if (r <= R[a]) {
                    for (int b = 0; b < nt; b++) if (e <= T[b]) o[a * nt + b] += 1.0;
                }
            }
        }
    }
}
