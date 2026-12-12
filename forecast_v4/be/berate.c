/* Strong-ETAS triggered density with per-parent Omori exponent and per-parent weight (forecast v3 steps 3-4).
 * rate(q) = k0 * sum over parents j with t_j < qt - delay of
 *           w_j e^{a mp_j} e^{-dt/tau} (dt + c)^{-1-om_j} (r^2 + d e^{gam mp_j})^{-1-rho},  dt = qt - t_j.
 * Coordinates in radians, times in days, parents sorted by time. */
#include <math.h>

static inline double hav_km(double la1, double lo1, double la2, double lo2, double R) {
    double s1 = sin(0.5 * (la2 - la1)), s2 = sin(0.5 * (lo2 - lo1));
    double h = s1 * s1 + cos(la1) * cos(la2) * s2 * s2;
    if (h > 1.0) h = 1.0;
    return 2.0 * R * asin(sqrt(h));
}

void rate_var(int nq, const double *qt, const double *qla, const double *qlo,
              int n, const double *t, const double *la, const double *lo, const double *mp,
              const double *om, const double *w,
              double k0, double a, double c, double tau, double d, double gam, double rho,
              double delay, double R, double *out) {
    #pragma omp parallel for schedule(dynamic, 16)
    for (int k = 0; k < nq; k++) {
        double s = 0.0, tq = qt[k] - delay;
        for (int j = 0; j < n && t[j] < tq; j++) {
            if (w[j] == 0.0) continue;
            double dt = qt[k] - t[j];
            double r = hav_km(la[j], lo[j], qla[k], qlo[k], R);
            double D2 = d * exp(gam * mp[j]);
            s += w[j] * exp(a * mp[j] - dt / tau) * pow(dt + c, -(1.0 + om[j])) * pow(r * r + D2, -(1.0 + rho));
        }
        out[k] = k0 * s;
    }
}

/* Same density without a delay cut but with per-parent start times: parent j counts for query k when
 * t_j < qt_k - delay; returns, per query, also the sum split in two parent classes (cls[j] = 0 or 1). */
void rate_var2(int nq, const double *qt, const double *qla, const double *qlo,
               int n, const double *t, const double *la, const double *lo, const double *mp,
               const double *om, const double *w, const int *cls,
               double k0, double a, double c, double tau, double d, double gam, double rho,
               double delay, double R, double *out0, double *out1) {
    #pragma omp parallel for schedule(dynamic, 16)
    for (int k = 0; k < nq; k++) {
        double s0 = 0.0, s1 = 0.0, tq = qt[k] - delay;
        for (int j = 0; j < n && t[j] < tq; j++) {
            if (w[j] == 0.0) continue;
            double dt = qt[k] - t[j];
            double r = hav_km(la[j], lo[j], qla[k], qlo[k], R);
            double D2 = d * exp(gam * mp[j]);
            double v = w[j] * exp(a * mp[j] - dt / tau) * pow(dt + c, -(1.0 + om[j])) * pow(r * r + D2, -(1.0 + rho));
            if (cls[j]) s1 += v; else s0 += v;
        }
        out0[k] = k0 * s0; out1[k] = k0 * s1;
    }
}
