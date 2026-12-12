/* Space-time ETAS sums matching the kernel of the ETH `etas` package (v4.1.0):
   g(m', r, dt) = k0 exp(a m') exp(-dt/tau) (dt + c)^-(1+omega) (r^2 + d exp(gamma m'))^-(1+rho),
   with m' = m - (m_ref - delta_m/2), r the haversine distance in km (earth radius R). */
#include <math.h>

static inline double hav_km(double la1, double lo1, double la2, double lo2, double R) {
    double s1 = sin(0.5 * (la2 - la1)), s2 = sin(0.5 * (lo2 - lo1));
    double h = s1 * s1 + cos(la1) * cos(la2) * s2 * s2;
    if (h > 1.0) h = 1.0;
    return 2.0 * R * asin(sqrt(h));
}

/* triggered rate density (per km^2 per day) at query points, from events strictly before each query time.
   lat/lon in radians. events sorted by time. */
void st_rate(int nq, const double *qt, const double *qla, const double *qlo,
             int n, const double *t, const double *la, const double *lo, const double *mp,
             double k0, double a, double c, double omega, double tau, double d, double gam, double rho,
             double R, double *out) {
    #pragma omp parallel for schedule(dynamic, 8)
    for (int k = 0; k < nq; k++) {
        double s = 0.0;
        for (int j = 0; j < n && t[j] < qt[k]; j++) {
            double dt = qt[k] - t[j];
            double r = hav_km(la[j], lo[j], qla[k], qlo[k], R);
            double D2 = d * exp(gam * mp[j]);
            s += exp(a * mp[j]) * exp(-dt / tau) * pow(dt + c, -(1.0 + omega)) * pow(r * r + D2, -(1.0 + rho));
        }
        out[k] = k0 * s;
    }
}

/* triggered density integrated over [t0_k, t0_k + h) from events before t0_k (16-point Gauss-Legendre in log(s + c)). */
static const double GLX[16] = {-0.9894009349916499, -0.9445750230732326, -0.8656312023878318, -0.7554044083550030,
    -0.6178762444026438, -0.4580167776572274, -0.2816035507792589, -0.0950125098376374, 0.0950125098376374,
    0.2816035507792589, 0.4580167776572274, 0.6178762444026438, 0.7554044083550030, 0.8656312023878318,
    0.9445750230732326, 0.9894009349916499};
static const double GLW[16] = {0.0271524594117541, 0.0622535239386479, 0.0951585116824928, 0.1246289712555339,
    0.1495959888165767, 0.1691565193950025, 0.1826034150449236, 0.1894506104550685, 0.1894506104550685,
    0.1826034150449236, 0.1691565193950025, 0.1495959888165767, 0.1246289712555339, 0.0951585116824928,
    0.0622535239386479, 0.0271524594117541};
static double time_int(double s0, double s1, double c, double omega, double tau) {
    /* int_{s0}^{s1} exp(-s/tau) (s+c)^-(1+omega) ds, substitution u = log(s+c) */
    double u0 = log(s0 + c), u1 = log(s1 + c), hm = 0.5 * (u1 - u0), mid = 0.5 * (u1 + u0), acc = 0.0;
    for (int i = 0; i < 16; i++) {
        double u = mid + hm * GLX[i], x = exp(u);
        acc += GLW[i] * exp(-(x - c) / tau) * pow(x, -omega);
    }
    return acc * hm;
}
void st_window(int nq, const double *t0, double h, const double *qla, const double *qlo,
               int n, const double *t, const double *la, const double *lo, const double *mp,
               double k0, double a, double c, double omega, double tau, double d, double gam, double rho,
               double R, double *out) {
    #pragma omp parallel for schedule(dynamic, 8)
    for (int k = 0; k < nq; k++) {
        double s = 0.0;
        for (int j = 0; j < n && t[j] < t0[k]; j++) {
            double dt = t0[k] - t[j];
            double r = hav_km(la[j], lo[j], qla[k], qlo[k], R);
            double D2 = d * exp(gam * mp[j]);
            s += exp(a * mp[j]) * time_int(dt, dt + h, c, omega, tau) * pow(r * r + D2, -(1.0 + rho));
        }
        out[k] = k0 * s;
    }
}

/* Gaussian-kernel background density (per km^2) at query points: sum_i w_i N(r; bw) */
void gauss_density(int nq, const double *qla, const double *qlo, int n, const double *la, const double *lo,
                   const double *w, double bw_sq, double R, double *out) {
    #pragma omp parallel for schedule(dynamic, 8)
    for (int k = 0; k < nq; k++) {
        double s = 0.0;
        for (int j = 0; j < n; j++) {
            double r = hav_km(la[j], lo[j], qla[k], qlo[k], R);
            double e = r * r / (2.0 * bw_sq);
            if (e < 40.0) s += w[j] * exp(-e);
        }
        out[k] = s / (2.0 * M_PI * bw_sq);
    }
}
