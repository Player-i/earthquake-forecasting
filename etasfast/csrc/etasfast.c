/*
 * etasfast.c: the hot loops of space-time ETAS fitting, forecasting and simulation in C.
 *
 * The fitting pieces reproduce the EM inversion of the ETH Zurich `etas` package (4.1.0,
 * Mizrahi et al.) term by term: the same source-target pairs and distance cutoffs, the same
 * triggering kernel, the same place-dependent ("free") background estimate, and the same
 * maximization-step objective with its gradient. What differs is speed: compact arrays
 * ordered by source, both cores, and second derivatives of the pair sums so that the
 * maximization step can take Newton steps instead of ~40 objective calls.
 *
 * Kernel (magnitudes m above mc_min = m_ref - delta_m / 2):
 *   g_ij = k0 e^{a m_i} e^{-dt/tau} (dt + c)^{-(1+omega)} (r^2 + d e^{gamma m_i})^{-(1+rho)}
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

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

double ef_time_integral(double c, double omega, double tau, double start, double end) {
    return time_integral(c, omega, tau, start, end);
}

void ef_time_integral_vec(int n, double c, double omega, double tau, const double *start, const double *end, double *out) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) out[i] = time_integral(c, omega, tau, start[i], end[i]);
}

/* ======================================================================= pairs */
static inline double hav(double x) { double s = sin(x / 2); return s * s; }
static inline double dist_sq_km(double la1, double lo1, double la2, double lo2, double R) {
    double d = 2 * R * asin(sqrt(hav(la1 - la2) + cos(la1) * cos(la2) * hav(lo1 - lo2)));
    return d * d;
}

/* For each source (sorted by time), the targets after it (strictly later) within its
   distance range. Times are int64 nanoseconds; coordinates in radians.
   Pass 1 (fill = 0) writes counts into offs[1..ns]; pass 2 (fill = 1) fills the arrays. */
void ef_build_pairs(int fill, int ns, const int64_t *ts, const double *slat, const double *slon, const double *range_sq,
                    int nt, const int64_t *tt, const double *tlat, const double *tlon, double R,
                    int64_t *offs, int32_t *tgt, double *s2, double *dt) {
    #pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < ns; i++) {
        /* first target with time > ts[i] */
        int lo = 0, hi = nt;
        while (lo < hi) { int mid = (lo + hi) >> 1; if (tt[mid] <= ts[i]) lo = mid + 1; else hi = mid; }
        int64_t k = fill ? offs[i] : 0;
        /* exact pre-filter: the great-circle distance is at least R |dlat|, so a latitude gap beyond the
           range (with a 1e-9 margin for rounding) cannot pass the test below */
        const double rlim = sqrt(range_sq[i]) * (1.0 + 1e-9) / R;
        for (int j = lo; j < nt; j++) {
            if (fabs(tlat[j] - slat[i]) > rlim) continue;
            double d2 = dist_sq_km(slat[i], slon[i], tlat[j], tlon[j], R);
            if (d2 <= range_sq[i]) {
                if (fill) { tgt[k] = j; s2[k] = d2; dt[k] = (double)(tt[j] - ts[i]) / 86400e9; }
                k++;
            }
        }
        if (!fill) offs[i + 1] = k;
    }
}

/* =================================================================== E-step */
/* theta: log10_k0, a, log10_c, omega, log10_tau, log10_d, gamma, rho
   Outputs: w (per pair) = P_ij * zeta_j; lhat (per source); per target: mu, tot, pbg, pind, ptrig.
   free_bg: mu_j = (sum over earlier target-sources i of pbg_prev_i * N(r; bw) + pbg_prev_j / (2 pi bw^2)) / T
            for targets with at least one pair and a finite pbg_prev_j, else 0 (the package's NaN handling).
   Returns n_hat; *i_hat out. */
double ef_estep(int ns, const int64_t *offs, const int32_t *tgt, const double *s2, const double *dt,
                const double *msrc, const double *xi, const int32_t *src_tgt,
                int nt, const double *zeta, const double *pbg_prev, int free_bg, double bw_sq, double Twin,
                double mu_const, const double *bgterm, double iota, const double *theta,
                double *w, double *lhat, double *mu, double *tot, double *pbg, double *pind, double *ptrig, double *i_hat) {
    const double logk0 = theta[0] * LN10, a = theta[1], c = pow(10.0, theta[2]), omega = theta[3];
    const double tau = pow(10.0, theta[4]), d = pow(10.0, theta[5]), gam = theta[6], rho = theta[7];
    const double inv_tau = 1.0 / tau, gnorm = 1.0 / (TWO_PI * bw_sq), half_inv_bw = 0.5 / bw_sq;
    int nth = omp_get_max_threads();
    double *tot_t = calloc((size_t)nth * nt, sizeof(double));
    double *acc_t = calloc((size_t)nth * nt, sizeof(double));
    double *ptr_t = calloc((size_t)nth * nt, sizeof(double));
    char *has_t = calloc((size_t)nth * nt, 1);
    #pragma omp parallel
    {
        int th = omp_get_thread_num();
        double *tt_ = tot_t + (size_t)th * nt, *at_ = acc_t + (size_t)th * nt; char *ht_ = has_t + (size_t)th * nt;
        #pragma omp for schedule(dynamic, 32)
        for (int i = 0; i < ns; i++) {
            double Ai = logk0 + a * msrc[i], Di = d * exp(gam * msrc[i]), xii = xi[i];
            double sbg = (free_bg && src_tgt[i] >= 0) ? pbg_prev[src_tgt[i]] : NAN;
            int use_bg = free_bg && !isnan(sbg);
            for (int64_t p = offs[i]; p < offs[i + 1]; p++) {
                int j = tgt[p];
                double g = exp(Ai - dt[p] * inv_tau - (1.0 + omega) * log(dt[p] + c) - (1.0 + rho) * log(s2[p] + Di));
                w[p] = g;
                tt_[j] += g * xii; ht_[j] = 1;
                if (use_bg) at_[j] += sbg * exp(-s2[p] * half_inv_bw) * gnorm;
            }
        }
    }
    for (int j = 0; j < nt; j++) {
        double s = 0, sa = 0; int h = 0;
        for (int th = 0; th < nth; th++) { s += tot_t[(size_t)th * nt + j]; sa += acc_t[(size_t)th * nt + j]; h |= has_t[(size_t)th * nt + j]; }
        double m;
        if (free_bg) m = (h && !isnan(pbg_prev[j])) ? (sa + pbg_prev[j] * gnorm) / Twin : 0.0;
        else m = mu_const;
        double ind = bgterm ? iota * bgterm[j] : 0.0;
        double t = (h ? s + m : m) + ind;
        mu[j] = m; tot[j] = t;
        pbg[j] = m / t;                      /* NaN for 0/0, as the package */
        pind[j] = bgterm ? ind / t : 0.0;
    }
    #pragma omp parallel
    {
        int th = omp_get_thread_num(); double *pt_ = ptr_t + (size_t)th * nt;
        #pragma omp for schedule(dynamic, 32)
        for (int i = 0; i < ns; i++) {
            double s = 0;
            for (int64_t p = offs[i]; p < offs[i + 1]; p++) {
                int j = tgt[p];
                double P = w[p] / tot[j];
                pt_[j] += P;
                w[p] = P * zeta[j];
                s += w[p];
            }
            lhat[i] = s;
        }
    }
    double n_hat = 0, ih = 0;
    for (int j = 0; j < nt; j++) {
        double s = 0;
        for (int th = 0; th < nth; th++) s += ptr_t[(size_t)th * nt + j];
        ptrig[j] = s;
        if (!isnan(pbg[j])) n_hat += pbg[j] * zeta[j];
        if (bgterm && !isnan(pind[j])) ih += pind[j] * zeta[j];
    }
    *i_hat = ih;
    free(tot_t); free(acc_t); free(ptr_t); free(has_t);
    return n_hat;
}

/* ============================================================ M-step, pair sums */
/* acc[0..8] = sum w log q, sum w r, sum w m r, sum w r(1-r), sum w m r(1-r), sum w m^2 r(1-r),
               sum w log(t+c), sum w / (t+c), sum w / (t+c)^2,
   with q = s2 + u_i, u_i = d e^{gamma m_i}, r = u_i / q. Also acc[9..11] = W, Wm, Wt. */
void ef_pair_sums(int ns, const int64_t *offs, const double *s2, const double *dt, const double *w, const double *msrc,
                  double d, double gam, double c, double *acc) {
    double A0 = 0, A1 = 0, A2 = 0, A3 = 0, A4 = 0, A5 = 0, A6 = 0, A7 = 0, A8 = 0, A9 = 0, A10 = 0, A11 = 0;
    #pragma omp parallel for schedule(dynamic, 32) reduction(+:A0,A1,A2,A3,A4,A5,A6,A7,A8,A9,A10,A11)
    for (int i = 0; i < ns; i++) {
        double m = msrc[i], u = d * exp(gam * m);
        double s_lq = 0, s_r = 0, s_rr = 0, s_ltc = 0, s_itc = 0, s_itc2 = 0, s_w = 0, s_wt = 0;
        for (int64_t p = offs[i]; p < offs[i + 1]; p++) {
            double wk = w[p], q = s2[p] + u, r = u / q, tc = dt[p] + c, itc = 1.0 / tc;
            s_lq += wk * log(q); s_r += wk * r; s_rr += wk * r * (1.0 - r);
            s_ltc += wk * log(tc); s_itc += wk * itc; s_itc2 += wk * itc * itc;
            s_w += wk; s_wt += wk * dt[p];
        }
        A0 += s_lq; A1 += s_r; A2 += m * s_r; A3 += s_rr; A4 += m * s_rr; A5 += m * m * s_rr;
        A6 += s_ltc; A7 += s_itc; A8 += s_itc2; A9 += s_w; A10 += m * s_w; A11 += s_wt;
    }
    acc[0] = A0; acc[1] = A1; acc[2] = A2; acc[3] = A3; acc[4] = A4; acc[5] = A5;
    acc[6] = A6; acc[7] = A7; acc[8] = A8; acc[9] = A9; acc[10] = A10; acc[11] = A11;
}

/* ========================================================== M-step, the rest */
/* Everything in the package's _MStepObjective except the pair sums: the Poisson likelihood of
   lhat given G_i, and the scalar terms of the space-time density. Value and gradient (by the
   8 parameters, log10 forms) of the quantity to MAXIMIZE. Also the outer-product sums needed
   for the analytic Hessian of the non-time block (out6: A, Am, Amm, Aq, Amq, Aqq, E, Em).
   start/end values are deduplicated: T_i = F(start_u[start_inv[i]]) - F(end_u[end_inv[i]]). */
static void rest_core(const double *x, int ns, const double *sm, const double *lhat, double gammaln_sum,
                      int nus, const double *start_u, const int32_t *start_inv, int nue, const double *end_u, const int32_t *end_inv,
                      double W, double Wm, double Wt, double *val, double *grad, double *out8);
void ef_rest(const double *x, int ns, const double *sm, const double *lhat, double gammaln_sum,
             int nus, const double *start_u, const int32_t *start_inv, int nue, const double *end_u, const int32_t *end_inv,
             double W, double Wm, double Wt, double *val, double *grad, double *out8) {
    rest_core(x, ns, sm, lhat, gammaln_sum, nus, start_u, start_inv, nue, end_u, end_inv, W, Wm, Wt, val, grad, out8);
}
static void rest_core(const double *x, int ns, const double *sm, const double *lhat, double gammaln_sum,
                      int nus, const double *start_u, const int32_t *start_inv, int nue, const double *end_u, const int32_t *end_inv,
                      double W, double Wm, double Wt, double *val, double *grad, double *out8) {
    const double log10_k0 = x[0], a = x[1], c = pow(10.0, x[2]), omega = x[3], tau = pow(10.0, x[4]);
    const double log_d = x[5] * LN10, gam = x[6], rho = x[7], k0 = pow(10.0, log10_k0);
    double *Fs = malloc(sizeof(double) * 4 * (size_t)(nus + nue)), *Fe = Fs + 4 * (size_t)nus;
    #pragma omp parallel for schedule(dynamic, 16)
    for (int k = 0; k < nus + nue; k++) {
        double *o = k < nus ? Fs + 4 * (size_t)k : Fe + 4 * (size_t)(k - nus);
        double s = k < nus ? start_u[k] : end_u[k - nus];
        tail_derivs(c, omega, tau, s, o, o + 1, o + 2, o + 3);
    }
    double T0, T0c, T0w, T0t;
    tail_derivs(c, omega, tau, 0.0, &T0, &T0c, &T0w, &T0t);
    double aft = 0, sumG = 0, E = 0, Em = 0, Ec = 0, Ew = 0, Et = 0;
    double A = 0, Am = 0, Amm = 0, Aq = 0, Amq = 0, Aqq = 0;
    const double base = log(k0) + log(M_PI) - rho * log_d - log(rho);
    #pragma omp parallel for schedule(static) reduction(+:aft,sumG,E,Em,Ec,Ew,Et,A,Am,Amm,Aq,Amq,Aqq)
    for (int i = 0; i < ns; i++) {
        const double *fs = Fs + 4 * (size_t)start_inv[i], *fe = Fe + 4 * (size_t)end_inv[i];
        double T = fs[0] - fe[0], Tc = fs[1] - fe[1], Tw = fs[2] - fe[2], Tt = fs[3] - fe[3];
        double m = sm[i];
        double logG = base + (a - rho * gam) * m + log(T);
        double G = exp(logG);
        double e;
        if (G != 0) {
            aft += lhat[i] * logG - G;
            e = lhat[i] - G;
            Ec += e * Tc / T; Ew += e * Tw / T; Et += e * Tt / T;
        } else {
            aft += lhat[i] * (-300.0);
            e = 0.0;
        }
        sumG += G; E += e; Em += e * m;
        double q = -(log_d + gam * m) - 1.0 / rho;
        A += G; Am += G * m; Amm += G * m * m; Aq += G * q; Amq += G * m * q; Aqq += G * q * q;
    }
    aft -= gammaln_sum;
    free(Fs);
    double dist_rest = W * (-log(T0) + log(rho) - log(M_PI)) + rho * (W * log_d + gam * Wm) - Wt / tau;
    *val = aft + dist_rest;
    /* gradient by natural parameters, then chain to log10 forms */
    double g_logk0 = E, g_a = Em;
    double g_c = Ec - W * T0c / T0;
    double g_w = Ew - W * T0w / T0;
    double g_t = Et - W * T0t / T0 + Wt / (tau * tau);
    double g_logd = -rho * E + rho * W;
    double g_gam = -rho * Em + rho * Wm;
    double g_rho = -(log_d * E + gam * Em) - E / rho + W / rho + W * log_d + gam * Wm;
    grad[0] = g_logk0 * LN10; grad[1] = g_a; grad[2] = g_c * LN10 * c; grad[3] = g_w;
    grad[4] = g_t * LN10 * tau; grad[5] = g_logd * LN10; grad[6] = g_gam; grad[7] = g_rho;
    out8[0] = A; out8[1] = Am; out8[2] = Amm; out8[3] = Aq; out8[4] = Amq; out8[5] = Aqq; out8[6] = E; out8[7] = Em;
}

/* ================================================================ forecasts */
/* The window and background-density sums below are the ones already checked against the
   package (kernel to 1.6e-15, time integral to 5.6e-14), copied unchanged. */
static inline double hav_km(double la1, double lo1, double la2, double lo2, double R) {
    double s1 = sin(0.5 * (la2 - la1)), s2 = sin(0.5 * (lo2 - lo1));
    double h = s1 * s1 + cos(la1) * cos(la2) * s2 * s2;
    if (h > 1.0) h = 1.0;
    return 2.0 * R * asin(sqrt(h));
}
static const double GLX16[16] = {-0.9894009349916499, -0.9445750230732326, -0.8656312023878318, -0.7554044083550030,
    -0.6178762444026438, -0.4580167776572274, -0.2816035507792589, -0.0950125098376374, 0.0950125098376374,
    0.2816035507792589, 0.4580167776572274, 0.6178762444026438, 0.7554044083550030, 0.8656312023878318,
    0.9445750230732326, 0.9894009349916499};
static const double GLW16[16] = {0.0271524594117541, 0.0622535239386479, 0.0951585116824928, 0.1246289712555339,
    0.1495959888165767, 0.1691565193950025, 0.1826034150449236, 0.1894506104550685, 0.1894506104550685,
    0.1826034150449236, 0.1691565193950025, 0.1495959888165767, 0.1246289712555339, 0.0951585116824928,
    0.0622535239386479, 0.0271524594117541};
static double time_int_gl16(double s0, double s1, double c, double omega, double tau) {
    double u0 = log(s0 + c), u1 = log(s1 + c), hm = 0.5 * (u1 - u0), mid = 0.5 * (u1 + u0), acc = 0.0;
    for (int i = 0; i < 16; i++) {
        double u = mid + hm * GLX16[i], x = exp(u);
        acc += GLW16[i] * exp(-(x - c) / tau) * pow(x, -omega);
    }
    return acc * hm;
}

/* triggered density integrated over [t0_k, t0_k + h) at query points, from events before t0_k */
void ef_window(int nq, const double *t0, double h, const double *qla, const double *qlo,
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
            s += exp(a * mp[j]) * time_int_gl16(dt, dt + h, c, omega, tau) * pow(r * r + D2, -(1.0 + rho));
        }
        out[k] = k0 * s;
    }
}

/* Gaussian-kernel density (per km^2) at query points: sum_i w_i N(r; bw) */
void ef_gauss_density(int nq, const double *qla, const double *qlo, int n, const double *la, const double *lo,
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

static const double GLX8[8] = {-0.9602898564975363, -0.7966664774136267, -0.5255324099163290, -0.1834346424956498,
    0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363};
static const double GLW8[8] = {0.1012285362903763, 0.2223810344533745, 0.3137066458778873, 0.3626837833783620,
    0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763};

/* Direct (first-generation) expected counts in NB sub-bins of each week, per the strong model:
   Dd[w][b] = bg_day * delta + old_w / NB + sum over events of the last `recent` days of prod_j * TI(bin b).
   old_w: events older than `recent` days, integrated exactly over the whole week (8-point Gauss-Legendre
   in log(t + c), accurate to ~1e-15 there); recent events: the incomplete-gamma formula per bin. */
void hot_strong_old(int W, const double *s0, int n, const double *tj, const double *prod, double c, double omega, double tau,
                    double recent, double week, double *out);
void hot_basic_old(int W, const double *s0, int n, const double *tj, const double *wj, double c, double p,
                   double recent, double week, double *out);
void ef_strong_weeks(int W, const double *s0, int n, const double *tj, const double *prod,
                     double c, double omega, double tau, double bg_day, int NB, double delta, double recent, double week,
                     double *Dd) {
    const double pre = exp(c / tau) * pow(tau, -omega), a = -omega;
    double *olds = malloc(sizeof(double) * (W > 0 ? W : 1));
    hot_strong_old(W, s0, n, tj, prod, c, omega, tau, recent, week, olds);   /* same formula, vectorized (hot.c) */
    #pragma omp parallel for schedule(dynamic, 4)
    for (int w = 0; w < W; w++) {
        double s = s0[w];
        int lo = 0, hi = n;                      /* r0 = first j with tj >= s - recent */
        while (lo < hi) { int mid = (lo + hi) >> 1; if (tj[mid] < s - recent) lo = mid + 1; else hi = mid; }
        int r0 = lo;
        lo = r0; hi = n;                         /* nn = first j with tj >= s */
        while (lo < hi) { int mid = (lo + hi) >> 1; if (tj[mid] < s) lo = mid + 1; else hi = mid; }
        int nn = lo;
        const double old = olds[w];
        double *row = Dd + (size_t)w * NB;
        for (int b = 0; b < NB; b++) row[b] = bg_day * delta + old / NB;
        for (int j = r0; j < nn; j++) {
            double dt = s - tj[j];
            double Fprev = upper_gamma_ext(a, (dt + c) / tau);
            for (int b = 0; b < NB; b++) {
                double Fn = upper_gamma_ext(a, (dt + (b + 1) * delta + c) / tau);
                row[b] += prod[j] * pre * (Fprev - Fn);
                Fprev = Fn;
            }
        }
    }
    free(olds);
}

/* The same for the basic temporal ETAS: kernel K w_j (t + c)^-p, background mu per day. */
static inline double omori_F(double x, double c, double p) {     /* int_0^x (t + c)^-p dt */
    double q = p - 1.0, L1 = log(x + c), L0 = log(c);
    if (fabs(q) < 1e-6) return L1 - L0;
    return (exp(-q * L0) - exp(-q * L1)) / q;
}
void ef_basic_weeks(int W, const double *s0, int n, const double *tj, const double *wj, double K,
                    double c, double p, double mu, int NB, double delta, double recent, double week, double *Dd) {
    double *olds = malloc(sizeof(double) * (W > 0 ? W : 1));
    hot_basic_old(W, s0, n, tj, wj, c, p, recent, week, olds);              /* same formula, vectorized (hot.c) */
    #pragma omp parallel for schedule(dynamic, 4)
    for (int w = 0; w < W; w++) {
        double s = s0[w];
        int lo = 0, hi = n;
        while (lo < hi) { int mid = (lo + hi) >> 1; if (tj[mid] < s - recent) lo = mid + 1; else hi = mid; }
        int r0 = lo;
        lo = r0; hi = n;
        while (lo < hi) { int mid = (lo + hi) >> 1; if (tj[mid] < s) lo = mid + 1; else hi = mid; }
        int nn = lo;
        double old = olds[w] * K;
        double *row = Dd + (size_t)w * NB;
        for (int b = 0; b < NB; b++) row[b] = mu * delta + old / NB;
        for (int j = r0; j < nn; j++) {
            double dt = s - tj[j], Fprev = omori_F(dt, c, p);
            for (int b = 0; b < NB; b++) {
                double Fn = omori_F(dt + (b + 1) * delta, c, p);
                row[b] += K * wj[j] * (Fn - Fprev);
                Fprev = Fn;
            }
        }
    }
    free(olds);
}

/* =============================================================== simulation */
/* Weekly catalogue simulation with the same sampling rules as etas.simulation.simulate_catalog_continuation
   (background from candidate points kept with probability p, one keep-set per simulated week, Gaussian
   offsets in degrees, rejection to the region; aftershock generations with the space-time kernel; GR
   magnitudes up to m_max). Aftershocks of new events are drawn directly inside the remaining window
   (Poisson thinning), which gives the same distribution as drawing all and discarding late ones. */
typedef struct { uint64_t s[4]; } rng_t;
static inline uint64_t rotl(const uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rng_next(rng_t *r) {
    uint64_t *s = r->s, res = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
    return res;
}
static inline double runif(rng_t *r) { return ((rng_next(r) >> 11) + 0.5) * 0x1.0p-53; }
static void rng_seed(rng_t *r, uint64_t seed) {
    uint64_t z = seed;
    for (int i = 0; i < 4; i++) {
        z += 0x9e3779b97f4a7c15ULL; uint64_t x = z;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL; x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; r->s[i] = x ^ (x >> 31);
    }
}
static double rnorm(rng_t *r) {
    double u1 = runif(r), u2 = runif(r);
    return sqrt(-2.0 * log(u1)) * cos(TWO_PI * u2);
}
static long rpois(rng_t *r, double lam) {
    if (lam <= 0) return 0;
    if (lam < 30) {                                    /* inversion */
        double L = exp(-lam), p = 1.0; long k = 0;
        do { k++; p *= runif(r); } while (p > L);
        return k - 1;
    }
    /* PTRS (Hormann 1993) */
    double slam = sqrt(lam), loglam = log(lam), b = 0.931 + 2.53 * slam, a = -0.059 + 0.02483 * b;
    double invalpha = 1.1239 + 1.1328 / (b - 3.4), vr = 0.9277 - 3.6224 / (b - 2);
    for (;;) {
        double U = runif(r) - 0.5, V = runif(r), us = 0.5 - fabs(U);
        long k = (long)floor((2 * a / us + b) * U + lam + 0.43);
        if (us >= 0.07 && V <= vr) return k;
        if (k < 0 || (us < 0.013 && V > us)) continue;
        if (log(V) + log(invalpha) - log(a / (us * us) + b) <= -lam + k * loglam - lgamma(k + 1.0)) return k;
    }
}
/* point in polygon (vertices lat, lon; ray casting) */
static int in_poly(double la, double lo, int nv, const double *pla, const double *plo) {
    int c = 0;
    for (int i = 0, j = nv - 1; i < nv; j = i++) {
        if (((pla[i] > la) != (pla[j] > la)) && (lo < (plo[j] - plo[i]) * (la - pla[i]) / (pla[j] - pla[i]) + plo[i])) c = !c;
    }
    return c;
}
/* delay in [L, U] (U < 0: infinity) from the density e^{-t/tau}(t+c)^{-1-omega}, by inverting the tail */
static double sample_delay(rng_t *r, double c, double omega, double tau, double L, double U) {
    double a = -omega, sL = (L + c) / tau, sU = U < 0 ? INFINITY : (U + c) / tau;
    double FL = upper_gamma_ext(a, sL), FU = U < 0 ? 0.0 : upper_gamma_ext(a, sU);
    double v = FL - runif(r) * (FL - FU);
    double lo = log(sL), hi = isinf(sU) ? log(sL) + 50.0 : log(sU), x = 0.5 * (lo + hi);
    if (isinf(sU)) { while (upper_gamma_ext(a, exp(hi)) > v) hi += 10.0; }
    for (int it = 0; it < 100; it++) {
        double s = exp(x), g = upper_gamma_ext(a, s) - v;   /* decreasing in x */
        if (g > 0) lo = x; else hi = x;
        double dg = -exp(a * x - s);                        /* d Gamma / d log s */
        double xn = x - g / dg;
        if (!(xn > lo && xn < hi)) xn = 0.5 * (lo + hi);
        if (fabs(xn - x) < 1e-13 * (1.0 + fabs(x))) { x = xn; break; }
        x = xn;
    }
    return exp(x) * tau - c;
}

typedef struct { double t, la, lo, m; int bg; } ev_t;

/* One call simulates nsim catalogues of the window [t0, t1] (days) and returns counts:
   out[s * (3 + nd) + 0..2] = events in the region in the window: all, background, triggered;
   then the count of events (in the region) within each disk (centre lat/lon deg, radius km).
   hist: events before t0 (days, deg, magnitude) with their expected aftershocks in the window (hexp).
   Background: n ~ Poisson(bg_rate * (t1 - t0)) placed from candidates (cla, clo, cp) as the package does,
   with rect_ratio = (bounding-box area / region area) for its candidate budget. */
void ef_simulate(int nsim, uint64_t seed, double t0, double t1,
                 int nh, const double *ht, const double *hla, const double *hlo, const double *hm, const double *hexp,
                 const double *theta /* log10_k0, a, log10_c, omega, log10_tau, log10_d, gamma, rho */,
                 double mc_min, double beta, double m_max,
                 double bg_rate, int ncand, const double *cla, const double *clo, const double *cp, double scale_deg, double rect_ratio,
                 int nv, const double *pla, const double *plo,
                 int nd, const double *dla, const double *dlo, const double *drad, double R, double *out) {
    const double k0 = pow(10.0, theta[0]), a = theta[1], c = pow(10.0, theta[2]), omega = theta[3];
    const double tau = pow(10.0, theta[4]), d = pow(10.0, theta[5]), gam = theta[6], rho = theta[7];
    const double T_all = time_integral(c, omega, tau, 0.0, -1.0);
    const double gnorm = 1.0 - exp(-beta * (m_max - mc_min));
    double pmin_la = 1e9, pmax_la = -1e9, pmin_lo = 1e9, pmax_lo = -1e9;
    for (int i = 0; i < nv; i++) { if (pla[i] < pmin_la) pmin_la = pla[i]; if (pla[i] > pmax_la) pmax_la = pla[i];
                                   if (plo[i] < pmin_lo) pmin_lo = plo[i]; if (plo[i] > pmax_lo) pmax_lo = plo[i]; }
    #pragma omp parallel
    {
        size_t cap = 4096; ev_t *E = malloc(cap * sizeof(ev_t));
        int *kept = malloc(sizeof(int) * (ncand > 0 ? ncand : 1));
        #pragma omp for schedule(dynamic, 1)
        for (int s = 0; s < nsim; s++) {
            rng_t rg; rng_seed(&rg, seed * 1000003ULL + (uint64_t)s * 7919ULL + 17ULL);
            size_t n = 0;
            /* background */
            long nb = rpois(&rg, bg_rate * (t1 - t0));
            if (nb > 0 && ncand > 0) {
                long budget = (long)llround(nb * rect_ratio * 1.2);
                long got = 0;
                while (got < nb) {
                    int nk = 0;
                    while (nk == 0) { nk = 0; for (int j = 0; j < ncand; j++) if (cp[j] >= runif(&rg)) kept[nk++] = j; }
                    got = 0; size_t n0 = n;
                    for (long g = 0; g < budget && got < nb; g++) {
                        int j = kept[(int)floor(runif(&rg) * nk)];
                        double la = cla[j] + scale_deg * rnorm(&rg), lo = clo[j] + scale_deg * rnorm(&rg);
                        if (!(la >= pmin_la && la <= pmax_la && lo >= pmin_lo && lo <= pmax_lo)) continue;
                        if (!in_poly(la, lo, nv, pla, plo)) continue;
                        if (n >= cap) { cap *= 2; E = realloc(E, cap * sizeof(ev_t)); }
                        E[n].t = t0 + runif(&rg) * (t1 - t0); E[n].la = la; E[n].lo = lo;
                        E[n].m = mc_min - log(1.0 - gnorm * runif(&rg)) / beta; E[n].bg = 1; n++; got++;
                    }
                    if (got < nb) n = n0;                    /* not enough: retry with a new keep-set */
                }
            }
            /* first generation from the history */
            for (int h = 0; h < nh; h++) {
                long k = rpois(&rg, hexp[h]);
                double D = d * exp(gam * (hm[h] - mc_min));
                double L = t0 - ht[h] > 0 ? t0 - ht[h] : 0.0, U = t1 - ht[h];
                double dlat = 2 * R * asin(sqrt(hav(1.0 * M_PI / 180)))    /* km per degree latitude */;
                double dlon = 2 * R * asin(sqrt(cos(hla[h] * M_PI / 180) * cos(hla[h] * M_PI / 180) * hav(M_PI / 180)));
                for (long q = 0; q < k; q++) {
                    if (n >= cap) { cap *= 2; E = realloc(E, cap * sizeof(ev_t)); }
                    double dt = sample_delay(&rg, c, omega, tau, L, U);
                    double rr = sqrt(D * (pow(1.0 - runif(&rg), -1.0 / rho) - 1.0)), ang = TWO_PI * runif(&rg);
                    E[n].t = ht[h] + dt; E[n].la = hla[h] + rr * cos(ang) / dlat; E[n].lo = hlo[h] + rr * sin(ang) / dlon;
                    E[n].m = mc_min - log(1.0 - gnorm * runif(&rg)) / beta; E[n].bg = 0; n++;
                }
            }
            /* later generations: every simulated event's aftershocks within the rest of the window */
            for (size_t p = 0; p < n; p++) {
                double mp = E[p].m - mc_min, D = d * exp(gam * mp);
                double Gall = k0 * exp(a * mp) * M_PI * pow(D, -rho) / rho * T_all;
                double frac = time_integral(c, omega, tau, 0.0, t1 - E[p].t) / T_all;
                long k = rpois(&rg, Gall * frac);
                if (k == 0) continue;
                double plat = E[p].la, plon = E[p].lo, pt = E[p].t;
                double dlat = 2 * R * asin(sqrt(hav(M_PI / 180)));
                double dlon = 2 * R * asin(sqrt(cos(plat * M_PI / 180) * cos(plat * M_PI / 180) * hav(M_PI / 180)));
                for (long q = 0; q < k; q++) {
                    if (n >= cap) { cap *= 2; E = realloc(E, cap * sizeof(ev_t)); }
                    double dt = sample_delay(&rg, c, omega, tau, 0.0, t1 - pt);
                    double rr = sqrt(D * (pow(1.0 - runif(&rg), -1.0 / rho) - 1.0)), ang = TWO_PI * runif(&rg);
                    E[n].t = pt + dt; E[n].la = plat + rr * cos(ang) / dlat; E[n].lo = plon + rr * sin(ang) / dlon;
                    E[n].m = mc_min - log(1.0 - gnorm * runif(&rg)) / beta; E[n].bg = 0; n++;
                }
            }
            double *o = out + (size_t)s * (3 + nd);
            for (int q = 0; q < 3 + nd; q++) o[q] = 0;
            for (size_t p = 0; p < n; p++) {
                if (!(E[p].t >= t0 && E[p].t < t1)) continue;
                if (!(E[p].la >= pmin_la && E[p].la <= pmax_la && E[p].lo >= pmin_lo && E[p].lo <= pmax_lo)) continue;
                if (!in_poly(E[p].la, E[p].lo, nv, pla, plo)) continue;
                o[0] += 1; if (E[p].bg) o[1] += 1; else o[2] += 1;
                for (int q = 0; q < nd; q++) {
                    double dk = hav_km(dla[q] * M_PI / 180, dlo[q] * M_PI / 180, E[p].la * M_PI / 180, E[p].lo * M_PI / 180, R);
                    if (dk <= drad[q]) o[3 + q] += 1;
                }
            }
        }
        free(E); free(kept);
    }
}

/* ======================================================== E-step, fast version */
void hot_estep1(int ns, const int64_t *offs, const int32_t *tgt, const double *s2, const double *dt,
                const double *msrc, const double *xi, const char *use_bg, const double *sbg, int nt,
                double logk0, double a, double c, double omega, double tau, double d, double gam, double rho, double bw_sq,
                double *w, double *ta_t);
void hot_estep2(int ns, const int64_t *offs, const int32_t *tgt, const double *dt, const double *msrc, const double *inv_tot,
                const double *zeta, int nt, double *w, double *lhat, double *ptr_t, double *sums3, int do_ptrig);
void hot_estep2m(int ns, const int64_t *offs, const int32_t *tgt, const double *s2, const double *dt, const double *msrc,
                 const double *invz, double *w, double *lhat, double *sums3, double d, double gam, double c,
                 double *ms, double *mt);

/* Same outputs as ef_estep, plus sums3 = (W, Wm, Wt) of the weights; pair loops vectorized (hot.c).
   has[j]: target j has at least one pair (fixed by the pairs). xi_one: every xi is 1, so P_triggered
   comes from the pass-1 totals. ms, mt (or NULL): also the maximization step's moments at theta
   (hot_moments), from the same pass (xi_one only; otherwise left untouched and the function returns
   with mt[0] = NaN so the caller knows). */
double ef_estep_fast(int ns, const int64_t *offs, const int32_t *tgt, const double *s2, const double *dt,
                     const double *msrc, const double *xi, const int32_t *src_tgt,
                     int nt, const double *zeta, const double *pbg_prev, int free_bg, double bw_sq, double Twin,
                     double mu_const, const double *bgterm, double iota, const double *theta,
                     double *w, double *lhat, double *mu, double *tot, double *pbg, double *pind, double *ptrig, double *i_hat,
                     double *sums3, const char *has, int xi_one, double *ms, double *mt) {
    const double logk0 = theta[0] * LN10, a = theta[1], c = pow(10.0, theta[2]), omega = theta[3];
    const double tau = pow(10.0, theta[4]), d = pow(10.0, theta[5]), gam = theta[6], rho = theta[7];
    const double gnorm = 1.0 / (TWO_PI * bw_sq);
    int nth = omp_get_max_threads();
    char *use_bg = calloc(ns, 1); double *sbg = calloc(ns, sizeof(double));
    for (int i = 0; i < ns; i++) {
        if (free_bg && src_tgt[i] >= 0 && !isnan(pbg_prev[src_tgt[i]])) { use_bg[i] = 1; sbg[i] = pbg_prev[src_tgt[i]]; }
    }
    double *ta_t = calloc((size_t)nth * 2 * nt, sizeof(double));
    double *ptr_t = xi_one ? NULL : calloc((size_t)nth * nt, sizeof(double));
    double *inv = malloc(sizeof(double) * (nt > 0 ? nt : 1)), *trig = malloc(sizeof(double) * (nt > 0 ? nt : 1));
    hot_estep1(ns, offs, tgt, s2, dt, msrc, xi, use_bg, sbg, nt, logk0, a, c, omega, tau, d, gam, rho, bw_sq, w, ta_t);
    for (int j = 0; j < nt; j++) {
        double s = 0, sa = 0; const int h = has[j];
        for (int th = 0; th < nth; th++) { s += ta_t[(size_t)th * 2 * nt + 2 * j]; sa += ta_t[(size_t)th * 2 * nt + 2 * j + 1]; }
        double m;
        if (free_bg) m = (h && !isnan(pbg_prev[j])) ? (sa + pbg_prev[j] * gnorm) / Twin : 0.0;
        else m = mu_const;
        double ind = bgterm ? iota * bgterm[j] : 0.0;
        double t = (h ? s + m : m) + ind;
        mu[j] = m; tot[j] = t; pbg[j] = m / t; pind[j] = bgterm ? ind / t : 0.0;
        inv[j] = 1.0 / t;
        trig[j] = s;
    }
    if (ms && mt) {
        if (xi_one) {
            double *invz = malloc(sizeof(double) * (nt > 0 ? nt : 1));
            for (int j = 0; j < nt; j++) invz[j] = inv[j] * zeta[j];
            hot_estep2m(ns, offs, tgt, s2, dt, msrc, invz, w, lhat, sums3, d, gam, c, ms, mt);
            free(invz);
        } else {
            hot_estep2(ns, offs, tgt, dt, msrc, inv, zeta, nt, w, lhat, ptr_t, sums3, 1);
            mt[0] = NAN;
        }
    } else {
        hot_estep2(ns, offs, tgt, dt, msrc, inv, zeta, nt, w, lhat, ptr_t ? ptr_t : trig, sums3, !xi_one);
    }
    double n_hat = 0, ih = 0;
    for (int j = 0; j < nt; j++) {
        double s = 0;
        if (xi_one) s = has[j] ? trig[j] * inv[j] : 0.0;
        else for (int th = 0; th < nth; th++) s += ptr_t[(size_t)th * nt + j];
        ptrig[j] = s;
        if (!isnan(pbg[j])) n_hat += pbg[j] * zeta[j];
        if (bgterm && !isnan(pind[j])) ih += pind[j] * zeta[j];
    }
    *i_hat = ih;
    free(use_bg); free(sbg); free(ta_t); free(ptr_t); free(inv); free(trig);
    return n_hat;
}

/* ========================================== M-step in C: series pair sums + Newton */
#define KM 10                 /* moments kept per source (hot.c) */
#define RMAX 0.025            /* series used while |shift| <= RMAX * nearest distance: tail < 1e-16 */
void hot_moments(int ns, const int64_t *offs, const double *s2, const double *dt, const double *w, const double *msrc,
                 double d, double gam, double c, double *ms, double *mt);

typedef struct {
    int ns; const int64_t *offs; const double *s2, *dt, *w, *sm, *lhat, *mins2; double mindt;
    int nus, nue; const double *start_u, *end_u; const int32_t *start_inv, *end_inv;
    double gl, W, Wm, Wt;
    double *ms, *D0, mt[KM + 1], d0, gam0, c0; int have, n_pass, n_eval, n_hess;
    /* cache of the last evaluation */
    double x[8], acc[9], vr, gr[8], o8[8];
} mctx;

/* F(x) = sum_j w_j log(q_j + x) and its first two derivatives from the moments M[0] = F(0),
   M[k] = sum_j w_j q_j^-k: log(q + x) = log q + sum_k (-1)^(k+1) (x/q)^k / k, so
   F = M0 + sum_k (-1)^(k+1) x^k M_k / k,  F' = sum_k (-1)^(k+1) x^(k-1) M_k,  F'' = sum_{k>=2} (-1)^(k+1) (k-1) x^(k-2) M_k */
static void taylor_log(const double *M, double x, double *F, double *F1, double *F2) {
    double f = M[0], f1 = 0, f2 = 0, pkm2 = 0, pkm1 = 1.0, sg = 1.0;     /* pkm1 = x^(k-1), pkm2 = x^(k-2) */
    for (int k = 1; k <= KM; k++) {
        const double pk = pkm1 * x;
        f1 += sg * pkm1 * M[k];
        if (k >= 2) f2 += sg * (k - 1) * pkm2 * M[k];
        f += sg * pk * M[k] / k;
        pkm2 = pkm1; pkm1 = pk; sg = -sg;
    }
    *F = f; *F1 = f1; *F2 = f2;
}

/* the 9 pair sums of ef_pair_sums (acc[0..8]) at (d, gam, c) from the moments; 0 if out of range */
static int series_sums(mctx *C, double d, double gam, double c, double *acc) {
    const double dc = c - C->c0;
    if (fabs(dc) > RMAX * (C->mindt + C->c0)) return 0;
    double A0 = 0, A1 = 0, A2 = 0, A3 = 0, A4 = 0, A5 = 0;
    for (int i = 0; i < C->ns; i++) {
        if (C->offs[i + 1] == C->offs[i]) continue;
        const double m = C->sm[i], D = d * exp(gam * m), D0 = C->D0[i], dl = D - D0;
        if (fabs(dl) > RMAX * (C->mins2[i] + D0)) return 0;
        double f, f1, f2;
        taylor_log(C->ms + (size_t)i * (KM + 1), dl, &f, &f1, &f2);
        const double s_lq = f, s_r = D * f1, s_rr = D * f1 + D * D * f2;
        A0 += s_lq; A1 += s_r; A2 += m * s_r; A3 += s_rr; A4 += m * s_rr; A5 += m * m * s_rr;
    }
    double h, h1, h2;
    taylor_log(C->mt, dc, &h, &h1, &h2);
    acc[0] = A0; acc[1] = A1; acc[2] = A2; acc[3] = A3; acc[4] = A4; acc[5] = A5;
    acc[6] = h; acc[7] = h1; acc[8] = -h2;
    return 1;
}

static void expand_at(mctx *C, double d, double gam, double c) {
    hot_moments(C->ns, C->offs, C->s2, C->dt, C->w, C->sm, d, gam, c, C->ms, C->mt);
    for (int i = 0; i < C->ns; i++) C->D0[i] = d * exp(gam * C->sm[i]);
    C->d0 = d; C->gam0 = gam; C->c0 = c; C->have = 1; C->n_pass++;
}

static void rest_core(const double *x, int ns, const double *sm, const double *lhat, double gammaln_sum,
                      int nus, const double *start_u, const int32_t *start_inv, int nue, const double *end_u, const int32_t *end_inv,
                      double W, double Wm, double Wt, double *val, double *grad, double *out8);

/* value and gradient (to maximize) at x; caches what the Hessian needs */
static void meval(mctx *C, const double *x, double *val, double *g) {
    const double c = pow(10.0, x[2]), om = x[3], d = pow(10.0, x[5]), gam = x[6], rho = x[7];
    C->n_eval++;
    if (!C->have || !series_sums(C, d, gam, c, C->acc)) {
        expand_at(C, d, gam, c);
        series_sums(C, d, gam, c, C->acc);
    }
    rest_core(x, C->ns, C->sm, C->lhat, C->gl, C->nus, C->start_u, C->start_inv, C->nue, C->end_u, C->end_inv,
              C->W, C->Wm, C->Wt, &C->vr, C->gr, C->o8);
    memcpy(C->x, x, sizeof(double) * 8);
    const double *S = C->acc;   /* S_lq, S_r, S_mr, S_rr, S_mrr, S_m2rr, S_ltc, S_itc, S_itc2 */
    *val = C->vr - (1 + rho) * S[0] - (1 + om) * S[6];
    for (int k = 0; k < 8; k++) g[k] = C->gr[k];
    g[2] += -(1 + om) * S[7] * LN10 * c;
    g[3] += -S[6];
    g[5] += -(1 + rho) * S[1] * LN10;
    g[6] += -(1 + rho) * S[2];
    g[7] += -S[0];
}

/* Hessian at the last evaluated point (same terms as etasfast/fit.py, _MStep.__call__) */
static void mhess(mctx *C, double *H) {
    static const double HFD[3] = {1e-4, 1e-4, 1e-4};
    const double *x = C->x, *S = C->acc;
    const double c = pow(10.0, x[2]), om = x[3], rho = x[7];
    C->n_hess++;
    memset(H, 0, sizeof(double) * 64);
    #define ADD(p, q, v) do { H[(p) * 8 + (q)] += (v); if ((p) != (q)) H[(q) * 8 + (p)] += (v); } while (0)
    ADD(5, 5, -(1 + rho) * S[3] * LN10 * LN10);
    ADD(5, 6, -(1 + rho) * S[4] * LN10);
    ADD(6, 6, -(1 + rho) * S[5]);
    ADD(5, 7, -S[1] * LN10);
    ADD(6, 7, -S[2]);
    const double d1 = -(1 + om) * S[7], d2 = (1 + om) * S[8];
    ADD(2, 2, LN10 * LN10 * (c * d1 + c * c * d2));
    ADD(2, 3, LN10 * c * (-S[7]));
    const double A = C->o8[0], Am = C->o8[1], Amm = C->o8[2], Aq = C->o8[3], Amq = C->o8[4], Aqq = C->o8[5], E = C->o8[6], Em = C->o8[7];
    const double W = C->W, Wm = C->Wm;
    const int idx[5] = {0, 1, 5, 6, 7};
    const double sc[5] = {LN10, 1.0, LN10, 1.0, 1.0};
    const double Hn[5][5] = {
        {-A, -Am, rho * A, rho * Am, -Aq},
        {-Am, -Amm, rho * Am, rho * Amm, -Amq},
        {rho * A, rho * Am, -rho * rho * A, -rho * rho * Am, rho * Aq - E + W},
        {rho * Am, rho * Amm, -rho * rho * Am, -rho * rho * Amm, rho * Amq - Em + Wm},
        {-Aq, -Amq, rho * Aq - E + W, rho * Amq - Em + Wm, -Aqq + E / (rho * rho) - W / (rho * rho)}};
    for (int ii = 0; ii < 5; ii++)
        for (int jj = ii; jj < 5; jj++) ADD(idx[ii], idx[jj], Hn[ii][jj] * sc[ii] * sc[jj]);
    double cols[3][8];
    for (int k = 0; k < 3; k++) {
        double xp[8], v, gp[8], o[8];
        memcpy(xp, x, sizeof(double) * 8);
        xp[2 + k] += HFD[k];
        rest_core(xp, C->ns, C->sm, C->lhat, C->gl, C->nus, C->start_u, C->start_inv, C->nue, C->end_u, C->end_inv,
                  C->W, C->Wm, C->Wt, &v, gp, o);
        for (int p = 0; p < 8; p++) cols[k][p] = (gp[p] - C->gr[p]) / HFD[k];
    }
    for (int k = 0; k < 3; k++)
        for (int ii = 0; ii < 5; ii++) ADD(idx[ii], 2 + k, cols[k][idx[ii]]);
    for (int p = 0; p < 3; p++)
        for (int q = p; q < 3; q++) ADD(2 + p, 2 + q, 0.5 * (cols[q][2 + p] + cols[p][2 + q]));
    #undef ADD
}

static int chol(int n, const double *M, double *L) {          /* M = L L^T, row-major n x n */
    for (int i = 0; i < n; i++)
        for (int j = 0; j <= i; j++) {
            double s = M[i * n + j];
            for (int k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
            if (i == j) { if (!(s > 0)) return 0; L[i * n + i] = sqrt(s); }
            else L[i * n + j] = s / L[j * n + j];
        }
    return 1;
}
static void chol_solve(int n, const double *L, const double *b, double *x) {
    double y[8];
    for (int i = 0; i < n; i++) { double s = b[i]; for (int k = 0; k < i; k++) s -= L[i * n + k] * y[k]; y[i] = s / L[i * n + i]; }
    for (int i = n - 1; i >= 0; i--) { double s = y[i]; for (int k = i + 1; k < n; k++) s -= L[k * n + i] * x[k]; x[i] = s / L[i * n + i]; }
}

/* Newton step from (x, g, H) with damping lam over the free set; returns 0 if no free parameter,
   -1 if no factorization, else 1 with step p (full length 8, zeros on fixed ones) and pred */
static int newton_dir(const double *x, const double *g, const double *H, const double *lo, const double *hi, double lam,
                      double *p, double *pred, double *dscale_out, int *nf_out) {
    int fr[8], nf = 0;
    for (int k = 0; k < 8; k++) {
        int at_lo = (x[k] <= lo[k] + 1e-12) && (g[k] < 0), at_hi = (x[k] >= hi[k] - 1e-12) && (g[k] > 0);
        if (!(at_lo || at_hi)) fr[nf++] = k;
    }
    *nf_out = nf;
    if (nf == 0) return 0;
    double Hf[64], M[64], L[64], gf[8], pf[8];
    for (int a = 0; a < nf; a++) {
        gf[a] = g[fr[a]];
        for (int b = 0; b < nf; b++) Hf[a * nf + b] = -H[fr[a] * 8 + fr[b]];
    }
    for (int a = 0; a < nf; a++) { double ds = fabs(Hf[a * nf + a]); dscale_out[a] = ds > 1e-12 ? ds : 1e-12; }
    memcpy(M, Hf, sizeof(double) * nf * nf);
    for (int a = 0; a < nf; a++) M[a * nf + a] += lam * dscale_out[a];
    if (!chol(nf, M, L)) return -1;
    chol_solve(nf, L, gf, pf);
    double gp = 0, pHp = 0;
    for (int a = 0; a < nf; a++) {
        gp += gf[a] * pf[a];
        double s = 0; for (int b = 0; b < nf; b++) s += Hf[a * nf + b] * pf[b];
        pHp += pf[a] * s;
    }
    *pred = gp - 0.5 * pHp;
    for (int k = 0; k < 8; k++) p[k] = 0.0;
    for (int a = 0; a < nf; a++) p[fr[a]] = pf[a];
    return 1;
}

/* The maximization step: same objective, bounds and stopping rule as fit.py's _newton (damped Newton
   with an active set, stop when the predicted gain is below max(1e-13 |value|, 1e-10)). Pair sums come
   from the series (one pass over the pairs per expansion); after an accepted step the stopping test
   is first made with the previous Hessian, so the last point needs no new Hessian.
   ms_io, mt_io: the moments at x0 from the expansion step (ef_estep_fast), or mt_io[0] = NaN if there are
   none; used as scratch for later expansions.
   info: n_eval, n_hess, n_pass, n_iter. Returns the value at x. */
double ef_mstep(int ns, const int64_t *offs, const double *s2, const double *dt, const double *w, const double *sm,
                const double *lhat, double gammaln_sum, int nus, const double *start_u, const int32_t *start_inv,
                int nue, const double *end_u, const int32_t *end_inv, double W, double Wm, double Wt,
                const double *mins2, double mindt, const double *x0, const double *lo, const double *hi,
                double *x_out, int *info, double *ms_io, double *mt_io) {
    mctx C;
    memset(&C, 0, sizeof C);
    C.ns = ns; C.offs = offs; C.s2 = s2; C.dt = dt; C.w = w; C.sm = sm; C.lhat = lhat; C.mins2 = mins2; C.mindt = mindt;
    C.nus = nus; C.nue = nue; C.start_u = start_u; C.end_u = end_u; C.start_inv = start_inv; C.end_inv = end_inv;
    C.gl = gammaln_sum; C.W = W; C.Wm = Wm; C.Wt = Wt;
    C.ms = ms_io;
    C.D0 = malloc(sizeof(double) * (size_t)(ns > 0 ? ns : 1));
    if (!isnan(mt_io[0])) {          /* moments at x0 from the expectation step's pass */
        memcpy(C.mt, mt_io, sizeof(double) * (KM + 1));
        C.d0 = pow(10.0, x0[5]); C.gam0 = x0[6]; C.c0 = pow(10.0, x0[2]);
        for (int i = 0; i < ns; i++) C.D0[i] = C.d0 * exp(C.gam0 * sm[i]);
        C.have = 1;
    }
    double x[8], g[8], H[64], val, p[8], pred, ds[8];
    int nf, it = 0;
    for (int k = 0; k < 8; k++) x[k] = fmin(fmax(x0[k], lo[k]), hi[k]);
    meval(&C, x, &val, g);
    mhess(&C, H);
    double lam = 0.0;
    for (it = 0; it < 200; it++) {
        int accepted = 0, done = 0;
        for (int tr = 0; tr < 60; tr++) {
            int r = newton_dir(x, g, H, lo, hi, lam, p, &pred, ds, &nf);
            if (r == 0) { done = 1; break; }
            if (r < 0) { lam = fmax(4 * lam, 1e-8); continue; }
            if (pred < fmax(1e-13 * fabs(val), 1e-10)) { done = 1; break; }
            double xn[8], gn[8], vn;
            for (int k = 0; k < 8; k++) xn[k] = p[k] != 0.0 ? fmin(fmax(x[k] + p[k], lo[k]), hi[k]) : x[k];
            meval(&C, xn, &vn, gn);
            const double gain = vn - val;
            if (isfinite(vn) && (gain >= 1e-4 * pred || (pred < 1e-9 * fabs(val) && gain >= -1e-12 * fabs(val)))) {
                memcpy(x, xn, sizeof x); memcpy(g, gn, sizeof g); val = vn;
                lam = lam > 1e-10 ? lam / 4 : 0.0;
                accepted = 1;
                break;
            }
            lam = fmax(4 * lam, 1e-6);
        }
        if (done || !accepted) break;
        /* stopping test at the new point with the previous Hessian; a new Hessian only if it fails */
        double p2[8], pred2;
        int r2 = newton_dir(x, g, H, lo, hi, lam, p2, &pred2, ds, &nf);
        if (r2 == 0 || (r2 > 0 && pred2 < fmax(1e-13 * fabs(val), 1e-10))) break;
        if (memcmp(C.x, x, sizeof x) != 0) meval(&C, x, &val, g);   /* (never: the cache holds the accepted point) */
        mhess(&C, H);
    }
    memcpy(x_out, x, sizeof x);
    info[0] = C.n_eval; info[1] = C.n_hess; info[2] = C.n_pass; info[3] = it;
    free(C.D0);
    return val;
}
