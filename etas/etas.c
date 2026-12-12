
#include <math.h>
/* For each event i >= i0: sums over earlier events j of g_ij = w_j (t_i - t_j + c)^-p and its derivatives. */
void etas_sums(int n, int i0, const double *t, const double *m, const double *w, double c, double p,
               double *S0, double *S1, double *S2, double *S3) {
    #pragma omp parallel for schedule(dynamic, 32)
    for (int i = i0; i < n; i++) {
        double ti = t[i], s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int j = i - 1; j >= 0; j--) {
            double d = ti - t[j];
            if (d <= 0) continue;
            double x = d + c, L = log(x), g = w[j] * exp(-p * L);
            s0 += g; s1 += m[j] * g; s2 += g / x; s3 += g * L;
        }
        S0[i - i0] = s0; S1[i - i0] = s1; S2[i - i0] = s2; S3[i - i0] = s3;
    }
}
static double Fq(double x, double c, double p) {
    double q = p - 1.0;
    if (fabs(q) < 1e-9) return log((x + c) / c);
    return (pow(c, -q) - pow(x + c, -q)) / q;
}
/* expected triggered count in [a_k, a_k + h) from events before a_k */
void etas_window(int nq, const double *a, double h, int n, const double *t, const double *w, double c, double p, double *out) {
    #pragma omp parallel for schedule(dynamic, 16)
    for (int k = 0; k < nq; k++) {
        double s = 0, ak = a[k];
        for (int j = 0; j < n && t[j] < ak; j++) { double d = ak - t[j]; s += w[j] * (Fq(d + h, c, p) - Fq(d, c, p)); }
        out[k] = s;
    }
}
/* triggered intensity at query times from events strictly before */
void etas_rate(int nq, const double *a, int n, const double *t, const double *w, double c, double p, double *out) {
    #pragma omp parallel for schedule(dynamic, 16)
    for (int k = 0; k < nq; k++) {
        double s = 0, ak = a[k];
        for (int j = 0; j < n && t[j] < ak; j++) s += w[j] * pow(ak - t[j] + c, -p);
        out[k] = s;
    }
}
