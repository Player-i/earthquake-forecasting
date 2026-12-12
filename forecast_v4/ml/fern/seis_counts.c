/* Seismicity-rate counts of FERN's SeismicityRateDataSet.prepare_features (google-research earthquakes_fern,
   FERN.ipynb, cell "Data sets"), before its feature functions are applied:

     out[q, m, s, l] = #{ e : te[e] <= ts[q] and te[e] >= ts[q] - T[l]       (searchsorted right / left)
                              and me[e] >= M[m]
                              and |xq[q] - xe[e]| <= half[s] and |yq[q] - ye[e]| <= half[s] }   (square of side 2 half[s])

   Events sorted by time; half[] and T[] ascending. One pass over the events of the longest lookback per query,
   then 2-d prefix sums over (square, lookback). Single-threaded. */
#include <math.h>
#include <string.h>

static long lower_bound(const double *a, long n, double v) {      /* first i with a[i] >= v */
    long lo = 0, hi = n;
    while (lo < hi) { long mid = (lo + hi) >> 1; if (a[mid] < v) lo = mid + 1; else hi = mid; }
    return lo;
}

static long upper_bound(const double *a, long n, double v) {      /* first i with a[i] > v */
    long lo = 0, hi = n;
    while (lo < hi) { long mid = (lo + hi) >> 1; if (a[mid] <= v) lo = mid + 1; else hi = mid; }
    return lo;
}

void seis_counts(long nq, const double *ts, const double *xq, const double *yq,
                 long ne, const double *te, const double *xe, const double *ye, const double *me,
                 int nm, const double *M, int ns, const double *half, int nl, const double *T, int *out) {
    const int stride = nm * ns * nl;
    const double hmax = half[ns - 1], Tmax = T[nl - 1];
    for (long q = 0; q < nq; q++) {
        int *o = out + q * (long)stride;
        memset(o, 0, sizeof(int) * (size_t)stride);
        const long hi = upper_bound(te, ne, ts[q]);
        const long lo = lower_bound(te, ne, ts[q] - Tmax);
        for (long e = lo; e < hi; e++) {
            const double dx = fabs(xq[q] - xe[e]), dy = fabs(yq[q] - ye[e]);
            const double d = dx > dy ? dx : dy;
            if (d > hmax) continue;
            int s0 = 0;
            while (half[s0] < d) s0++;
            int l0 = 0;
            while (te[e] < ts[q] - T[l0]) l0++;
            for (int m = 0; m < nm; m++)
                if (me[e] >= M[m]) o[(m * ns + s0) * nl + l0] += 1;
        }
        for (int m = 0; m < nm; m++)
            for (int s = 0; s < ns; s++)
                for (int l = 0; l < nl; l++) {
                    int v = o[(m * ns + s) * nl + l];
                    if (s > 0) v += o[(m * ns + s - 1) * nl + l];
                    if (l > 0) v += o[(m * ns + s) * nl + l - 1];
                    if (s > 0 && l > 0) v -= o[(m * ns + s - 1) * nl + l - 1];
                    o[(m * ns + s) * nl + l] = v;
                }
    }
}
