/* fetas.c: flexible ETAS pieces for BE (forecast_v4/be).
 *  - fe_estep: expectation step with per-source kernel parameters (log prefactor A_i, Omori c_i and 1 + omega_i,
 *    distance scale D_i, triggering factor xi_i), the package's free background, and the maximization step's
 *    sufficient statistics binned by source magnitude x log time lag and x log squared distance;
 *  - fe_tail: tail integrals of the time kernel and their derivatives (etasfast's tail_derivs, copied);
 *  - fe_rate: triggered density at query points from parents with per-parent kernels and a reporting delay.
 * The incomplete gamma and time-integral helpers are copied unchanged from etasfast/csrc/etasfast.c. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define LN10 2.302585092994045684
#define TWO_PI 6.283185307179586477

/* =============================================================== incomplete gamma */
/* Gamma(a, x) = int_x^inf t^(a-1) e^-t dt for real a and x > 0, as etas.inversion.upper_gamma_ext
   (gammaincc * gamma for a > 0, E1 for a = 0, the downward recurrence for a < 0), computed so
   that it stays accurate when a is near 0, where Gamma(a) and the lower part both blow up. */

/* continued fraction (modified Lentz); valid for any real a once x is not small */
static double ug_cf(double a, double x) {
    const double FPMIN = 1e-300;
    double b = x + 1.0 - a, cc = 1.0 / FPMIN, dd = 1.0 / b, h = dd;
    for (int i = 1; i < 10000; i++) {
        double an = -i * (i - a);
        b += 2.0;
        dd = an * dd + b; if (fabs(dd) < FPMIN) dd = FPMIN;
        cc = b + an / cc; if (fabs(cc) < FPMIN) cc = FPMIN;
        dd = 1.0 / dd;
        double del = dd * cc; h *= del;
        if (fabs(del - 1.0) < 1e-17) break;
    }
    return exp(-x + a * log(x)) * h;
}

/* (Gamma(1+a) - 1) / a for |a| < 0.1, from ln Gamma(1+a) = -gamma_E a + sum_k (-1)^k zeta(k) a^k / k */
static double gamma1p_m1_over_a(double a) {
    static const double z[] = {0, 0, 1.6449340668482264365, 1.2020569031595942854, 1.0823232337111381915,
        1.0369277551433699263, 1.0173430619844491397, 1.0083492773819228268, 1.0040773561979443394,
        1.0020083928260822144, 1.0009945751278180853, 1.0004941886041194646, 1.0002460865533080483,
        1.0001227133475784891, 1.0000612481350587048, 1.0000305882363070205, 1.0000152822594086519,
        1.0000076371976378998, 1.0000038172932649998, 1.0000019082127165539};
    double L = -0.5772156649015328606 * a, ak = a;
    for (int k = 2; k < 20; k++) { ak *= a; L += ((k % 2) ? -1.0 : 1.0) * z[k] * ak / k; }
    if (a == 0) return -0.5772156649015328606;
    return expm1(L) / a;
}

double upper_gamma_ext(double a, double x) {
    if (x >= 1.5 + fabs(a)) return ug_cf(a, x);
    if (fabs(a) < 0.1) {
        /* Gamma(a, x) = (Gamma(1+a) - 1)/a - (x^a - 1)/a - x^a sum_{n>=1} (-x)^n / (n! (n + a)) */
        double lx = log(x), xa = exp(a * lx);
        double first = gamma1p_m1_over_a(a);
        double second = (a == 0) ? lx : expm1(a * lx) / a;
        double term = 1.0, sum = 0.0;
        for (int n = 1; n < 1000; n++) {
            term *= -x / n;
            double add = term / (n + a);
            sum += add;
            if (fabs(add) < 1e-17 * fabs(sum) + 1e-300) break;
        }
        return first - second - xa * sum;
    }
    if (a > 0) {
        /* Gamma(a) - lower gamma(a, x), lower gamma = x^a e^-x sum_n x^n / (a (a+1) ... (a+n)) */
        double ap = a, del = 1.0 / a, sum = del;
        for (int n = 0; n < 10000; n++) {
            ap += 1.0; del *= x / ap; sum += del;
            if (fabs(del) < fabs(sum) * 1e-17) break;
        }
        return tgamma(a) - sum * exp(-x + a * log(x));
    }
    return (upper_gamma_ext(a + 1.0, x) - exp(a * log(x) - x)) / a;
}

/* integral of e^{-t/tau} (t+c)^{-1-omega} from start to end (end < 0 means infinity) */
static double time_integral(double c, double omega, double tau, double start, double end) {
    double up = end < 0 ? 0.0 : upper_gamma_ext(-omega, (end + c) / tau);
    return exp(c / tau) * pow(tau, -omega) * (upper_gamma_ext(-omega, (start + c) / tau) - up);
}

/* T and its derivatives by c, omega (central difference, h = 1e-6, as the package) and tau,
   for the tail from `start` to infinity */
static void tail_derivs(double c, double omega, double tau, double start, double *T, double *Tc, double *Tw, double *Tt) {
    const double h = 1e-6, x = (start + c) / tau, a = -omega;
    const double ga = upper_gamma_ext(a, x);
    const double pre = exp(c / tau) * pow(tau, -omega);
    double t = pre * ga;
    double bstart = pow(start + c, -1.0 - omega) * exp(-start / tau);
    *T = t;
    *Tc = (0.0 - bstart) + t / tau;
    /* time_integral(c, omega - 1, ...) = e^{c/tau} tau^{1-omega} Gamma(1 - omega, x), with
       Gamma(a + 1, x) = a Gamma(a, x) + x^a e^{-x} (exact; no cancellation for a > 0, at most ~2x for small a < 0) */
    const double ga1 = a * ga + exp(a * log(x) - x);
    *Tt = (pre * tau * ga1 - c * t) / (tau * tau);
    *Tw = (time_integral(c, omega + h, tau, start, -1.0) - time_integral(c, omega - h, tau, start, -1.0)) / (2 * h);
}


void fe_tail(int n, const double *c, const double *om, double tau, const double *x, double *F, double *Fc, double *Fw, double *Ft) {
    for (int i = 0; i < n; i++) tail_derivs(c[i], om[i], tau, x[i], F + i, Fc + i, Fw + i, Ft + i);
}

void fe_tint(int n, const double *c, const double *om, double tau, const double *lo, const double *hi, double *out) {
    for (int i = 0; i < n; i++) out[i] = time_integral(c[i], om[i], tau, lo[i], hi[i]);
}

/* E-step. Pairs ordered by source; kdt/ks2: bin of each pair's time lag / squared distance; sbin: magnitude bin
   of each source. Returns n_hat = sum_j pbg_j zeta_j. Tables (nbin x nkd, nbin x nks) are overwritten. */
double fe_estep(int ns, const int64_t *offs, const int32_t *tgt, const double *s2, const double *dt,
                const int16_t *kdt, const int16_t *ks2, const int32_t *sbin, int nbin, int nkd, int nks,
                const double *A, const double *c, const double *op, const double *D, const double *xi,
                double inv_tau, double rp,
                const int32_t *src_tgt, int nt, const double *zeta, const double *pbg_prev, const char *has,
                int free_bg, double bw_sq, double Twin, double mu_const,
                double *g, double *lhat, double *mu, double *pbg, double *ptrig,
                double *TW, double *TWd, double *SW, double *SWs) {
    double *tot = calloc((size_t)(nt > 0 ? nt : 1), sizeof(double));
    double *acc = calloc((size_t)(nt > 0 ? nt : 1), sizeof(double));
    const double gnorm = 1.0 / (TWO_PI * bw_sq), hib = 0.5 / bw_sq;
    for (int i = 0; i < ns; i++) {
        const double sbg = (free_bg && src_tgt[i] >= 0) ? pbg_prev[src_tgt[i]] : NAN;
        const int use = free_bg && !isnan(sbg);
        const double Ai = A[i], ci = c[i], opi = op[i], Di = D[i], xii = xi[i];
        for (int64_t p = offs[i]; p < offs[i + 1]; p++) {
            const int j = tgt[p];
            const double gp = exp(Ai - dt[p] * inv_tau - opi * log(dt[p] + ci) - rp * log(s2[p] + Di));
            g[p] = gp;
            tot[j] += gp * xii;
            if (use) acc[j] += sbg * exp(-s2[p] * hib) * gnorm;
        }
    }
    double n_hat = 0.0;
    for (int j = 0; j < nt; j++) {
        double m;
        if (free_bg) m = (has[j] && !isnan(pbg_prev[j])) ? (acc[j] + pbg_prev[j] * gnorm) / Twin : 0.0;
        else m = mu_const;
        const double t = (has[j] ? tot[j] + m : m);
        mu[j] = m;
        pbg[j] = m / t;
        tot[j] = t;
        ptrig[j] = 0.0;
        if (!isnan(pbg[j])) n_hat += pbg[j] * zeta[j];
    }
    memset(TW, 0, sizeof(double) * (size_t)nbin * nkd); memset(TWd, 0, sizeof(double) * (size_t)nbin * nkd);
    memset(SW, 0, sizeof(double) * (size_t)nbin * nks); memset(SWs, 0, sizeof(double) * (size_t)nbin * nks);
    for (int i = 0; i < ns; i++) {
        double s = 0.0;
        const int b = sbin[i];
        for (int64_t p = offs[i]; p < offs[i + 1]; p++) {
            const int j = tgt[p];
            const double P = g[p] / tot[j];
            const double w = P * zeta[j];
            ptrig[j] += P;
            s += w;
            const size_t kt = (size_t)b * nkd + kdt[p], kq = (size_t)b * nks + ks2[p];
            TW[kt] += w; TWd[kt] += w * dt[p];
            SW[kq] += w; SWs[kq] += w * s2[p];
        }
        lhat[i] = s;
    }
    free(tot); free(acc);
    return n_hat;
}

static inline double hav_km(double la1, double lo1, double la2, double lo2, double R) {
    double s1 = sin(0.5 * (la2 - la1)), s2 = sin(0.5 * (lo2 - lo1));
    double h = s1 * s1 + cos(la1) * cos(la2) * s2 * s2;
    if (h > 1.0) h = 1.0;
    return 2.0 * R * asin(sqrt(h));
}

/* rate(q) = sum over parents j with t_j < qt - delay of exp(A_j - dt/tau) (dt + c_j)^-op_j (r^2 + D_j)^-rp;
   coordinates in radians, parents sorted by time */
void fe_rate(int nq, const double *qt, const double *qla, const double *qlo, int n, const double *t, const double *la,
             const double *lo, const double *A, const double *c, const double *op, const double *D, double inv_tau, double rp,
             double delay, double R, double *out) {
    for (int k = 0; k < nq; k++) {
        double s = 0.0, tq = qt[k] - delay;
        for (int j = 0; j < n && t[j] < tq; j++) {
            const double dt = qt[k] - t[j];
            const double r = hav_km(la[j], lo[j], qla[k], qlo[k], R);
            s += exp(A[j] - dt * inv_tau - op[j] * log(dt + c[j]) - rp * log(r * r + D[j]));
        }
        out[k] = s;
    }
}
