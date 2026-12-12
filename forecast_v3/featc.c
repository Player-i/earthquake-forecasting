/* Catalog features at query points (time, place) for the forecast v3 ceiling and learned correction.
 * Only quakes reported by the query time count: t_j < qt - delay. Windows are measured back from the
 * query time itself (elapsed = qt - t_j), so a forecaster with a reporting delay sees the same numbers.
 * Coordinates in radians, times in days, distances in km. Catalogue sorted by time.
 * Output per query (NF = 38), in this order:
 *   0-14  counts of quakes within R = 25, 75, 200 km (outer loop) and T = 1, 7, 30, 365, 3650 days (inner)
 *  15-22  largest magnitude within R = 75, 200 km (outer) and T = 1, 30, 365, 3650 days (inner); 0 if none
 *  23-25  days since the last quake within 25, 75, 200 km (3650 if none in 3650 days)
 *  26-27  days since the last M6+ within 75, 200 km (3650 if none)
 *  28     days since the last M7+ within 500 km (3650 if none)
 *  29     largest magnitude within 500 km in the last 730 days (0 if none)
 *  30-31  distance to the nearest quake of the last 1 day, last 30 days (5000 if none)
 *  32-33  sum of (m - 4.45) and count, within 150 km in 3650 days (b-value proxy: mean excess magnitude)
 *  34-35  sum of depths and count, within 75 km in 3650 days
 *  36-37  sum of 10^(1.5 (m - 6)) within 200 km in 30 days, in 365 days (moment release)
 */
#include <math.h>
#include <stdlib.h>

#define NF 38
#define LOOKBACK 3650.0

static inline double hav_km(double la1, double lo1, double la2, double lo2) {
    double s1 = sin(0.5 * (la2 - la1)), s2 = sin(0.5 * (lo2 - lo1));
    double h = s1 * s1 + cos(la1) * cos(la2) * s2 * s2;
    if (h > 1.0) h = 1.0;
    return 2.0 * 6378.1 * asin(sqrt(h));
}

int feat_count(void) { return NF; }

void feats(int nq, const double *qt, const double *qla, const double *qlo, double delay,
           int n, const double *t, const double *la, const double *lo, const double *m, const double *dep,
           double *out) {
    const double RC[3] = {25.0, 75.0, 200.0};
    const double TC[5] = {1.0, 7.0, 30.0, 365.0, 3650.0};
    const double RM[2] = {75.0, 200.0};
    const double TM[4] = {1.0, 30.0, 365.0, 3650.0};
    #pragma omp parallel for schedule(dynamic, 64)
    for (int k = 0; k < nq; k++) {
        double *o = out + (size_t)k * NF;
        for (int f = 0; f < NF; f++) o[f] = 0.0;
        for (int f = 23; f <= 28; f++) o[f] = LOOKBACK;
        o[30] = 5000.0; o[31] = 5000.0;
        double tq = qt[k] - delay;
        /* last index with t < tq */
        int lo_i = 0, hi_i = n;
        while (lo_i < hi_i) { int mid = (lo_i + hi_i) / 2; if (t[mid] < tq) lo_i = mid + 1; else hi_i = mid; }
        int seen_r[3] = {0, 0, 0}, seen6[2] = {0, 0}, seen7 = 0;
        double cla = cos(qla[k]);
        for (int j = lo_i - 1; j >= 0; j--) {
            double e = qt[k] - t[j];
            if (e > LOOKBACK) break;
            /* cheap latitude screen: beyond 500 km nothing is used */
            double dla = fabs(la[j] - qla[k]) * 6378.1;
            if (dla > 500.0) continue;
            double r = hav_km(qla[k], qlo[k], la[j], lo[j]);
            if (r > 500.0) continue;
            double mj = m[j];
            for (int a = 0; a < 3; a++) {
                if (r <= RC[a]) {
                    for (int b = 0; b < 5; b++) if (e <= TC[b]) o[a * 5 + b] += 1.0;
                    if (!seen_r[a]) { o[23 + a] = e; seen_r[a] = 1; }
                }
            }
            for (int a = 0; a < 2; a++) {
                if (r <= RM[a]) {
                    for (int b = 0; b < 4; b++) if (e <= TM[b] && mj > o[15 + a * 4 + b]) o[15 + a * 4 + b] = mj;
                    if (mj >= 5.95 && !seen6[a]) { o[26 + a] = e; seen6[a] = 1; }
                }
            }
            if (mj >= 6.95 && !seen7) { o[28] = e; seen7 = 1; }
            if (e <= 730.0 && mj > o[29]) o[29] = mj;
            if (e <= 1.0 && r < o[30]) o[30] = r;
            if (e <= 30.0 && r < o[31]) o[31] = r;
            if (r <= 150.0) { o[32] += mj - 4.45; o[33] += 1.0; }
            if (r <= 75.0 && dep[j] == dep[j]) { o[34] += dep[j]; o[35] += 1.0; }
            if (r <= 200.0) {
                double mo = pow(10.0, 1.5 * (mj - 6.0));
                if (e <= 30.0) o[36] += mo;
                if (e <= 365.0) o[37] += mo;
            }
            (void)cla;
        }
    }
}
