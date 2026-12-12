/*
 * hot.c: the pair loops of the fitter, compiled with -ffast-math so that GCC vectorizes exp/log
 * (glibc libmvec). No NaN logic here: the caller passes plain numbers (NaN handling stays in etasfast.c,
 * compiled without fast-math). Results differ from the scalar version only at the 1e-15 level.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <omp.h>

#define TWO_PI 6.283185307179586477

/* pass 1 of the expectation step: g_ij into w; per-thread sums, interleaved per target in ta_t
   (ta[2j] += g*xi, ta[2j+1] += background kernel, the latter only for sources with use_bg[i] != 0,
   weight sbg[i]). One scatter loop per source; which targets have a pair is fixed, so the caller
   knows it already. */
void hot_estep1(int ns, const int64_t *offs, const int32_t *tgt, const double *s2, const double *dt,
                const double *msrc, const double *xi, const char *use_bg, const double *sbg, int nt,
                double logk0, double a, double c, double omega, double tau, double d, double gam, double rho, double bw_sq,
                double *w, double *ta_t) {
    const double inv_tau = 1.0 / tau, gnorm = 1.0 / (TWO_PI * bw_sq), half_inv_bw = 0.5 / bw_sq, op = 1.0 + omega, rp = 1.0 + rho;
    #pragma omp parallel
    {
        int th = omp_get_thread_num();
        double *ta_ = ta_t + (size_t)th * 2 * nt;
        double buf[256];
        #pragma omp for schedule(dynamic, 32)
        for (int i = 0; i < ns; i++) {
            const double Ai = logk0 + a * msrc[i], Di = d * exp(gam * msrc[i]), xii = xi[i];
            const int64_t p0 = offs[i], p1 = offs[i + 1];
            double *wp = w + p0; const double *dp = dt + p0, *sp = s2 + p0; const int32_t *jp = tgt + p0;
            const int64_t m = p1 - p0;
            #pragma omp simd
            for (int64_t k = 0; k < m; k++)
                wp[k] = exp(Ai - dp[k] * inv_tau - op * log(dp[k] + c) - rp * log(sp[k] + Di));
            if (use_bg[i]) {
                const double sb = sbg[i] * gnorm;
                for (int64_t k0 = 0; k0 < m; k0 += 256) {
                    const int64_t nb = m - k0 < 256 ? m - k0 : 256;
                    #pragma omp simd
                    for (int64_t k = 0; k < nb; k++) buf[k] = exp(-sp[k0 + k] * half_inv_bw);
                    for (int64_t k = 0; k < nb; k++) {
                        const int j = jp[k0 + k];
                        ta_[2 * j] += wp[k0 + k] * xii; ta_[2 * j + 1] += sb * buf[k];
                    }
                }
            } else {
                for (int64_t k = 0; k < m; k++) ta_[2 * jp[k]] += wp[k] * xii;
            }
        }
    }
}

/* pass 2: w <- g / tot_j * zeta_j, lhat per source, and the totals W, Wm, Wt. P_triggered per target
   is sum_i g_ij / tot_j; when every xi is 1 the caller has it from pass 1 already (do_ptrig = 0),
   otherwise it is summed here into per-thread ptr_t. */
void hot_estep2(int ns, const int64_t *offs, const int32_t *tgt, const double *dt, const double *msrc, const double *inv_tot,
                const double *zeta, int nt, double *w, double *lhat, double *ptr_t, double *sums3, int do_ptrig) {
    double W = 0, Wm = 0, Wt = 0;
    #pragma omp parallel reduction(+:W,Wm,Wt)
    {
        int th = omp_get_thread_num(); double *pt_ = ptr_t + (size_t)th * nt;
        #pragma omp for schedule(dynamic, 32)
        for (int i = 0; i < ns; i++) {
            const int64_t p0 = offs[i], p1 = offs[i + 1];
            double s = 0, st = 0;
            if (do_ptrig) {
                for (int64_t p = p0; p < p1; p++) {
                    const int j = tgt[p];
                    const double P = w[p] * inv_tot[j];
                    pt_[j] += P;
                    const double wz = P * zeta[j];
                    w[p] = wz; s += wz; st += wz * dt[p];
                }
            } else {
                for (int64_t p = p0; p < p1; p++) {
                    const int j = tgt[p];
                    const double wz = w[p] * inv_tot[j] * zeta[j];
                    w[p] = wz; s += wz; st += wz * dt[p];
                }
            }
            lhat[i] = s; W += s; Wm += msrc[i] * s; Wt += st;
        }
    }
    sums3[0] = W; sums3[1] = Wm; sums3[2] = Wt;
}

/* Moments for the maximization step's pair sums, at the expansion point (d, gam, c):
     ms[i*(KM+1)]     = sum_j w_ij log(s2_ij + D_i),  ms[i*(KM+1)+k] = sum_j w_ij (s2_ij + D_i)^-k   (k = 1..KM)
     mt[0]            = sum_ij w_ij log(dt_ij + c),   mt[k]          = sum_ij w_ij (dt_ij + c)^-k,
   with D_i = d e^{gam m_i}. From them the sums at any nearby (d, gam, c) follow by Taylor series in
   D - D_i and c - c0 (etasfast.c, series_sums), so a Newton step costs a loop over sources, not pairs.
   Logs go into a buffer first so that no vector register is live across the library call. */
#define KM 10
#define ACC11(X) double X##0 = 0, X##1 = 0, X##2 = 0, X##3 = 0, X##4 = 0, X##5 = 0, X##6 = 0, X##7 = 0, X##8 = 0, X##9 = 0, X##10 = 0
#define RED11(X) X##0, X##1, X##2, X##3, X##4, X##5, X##6, X##7, X##8, X##9, X##10
#define POW11(X, P, IQ) X##1 += P; P *= IQ; X##2 += P; P *= IQ; X##3 += P; P *= IQ; X##4 += P; P *= IQ; X##5 += P; P *= IQ; \
                        X##6 += P; P *= IQ; X##7 += P; P *= IQ; X##8 += P; P *= IQ; X##9 += P; P *= IQ; X##10 += P
void hot_moments(int ns, const int64_t *offs, const double *s2, const double *dt, const double *w, const double *msrc,
                 double d, double gam, double c, double *ms, double *mt) {
    double T[KM + 1] = {0};
    #pragma omp parallel
    {
        double tl[KM + 1] = {0};
        double lb[256];
        #pragma omp for schedule(dynamic, 16)
        for (int i = 0; i < ns; i++) {
            const double u = d * exp(gam * msrc[i]);
            const int64_t p0 = offs[i], m_ = offs[i + 1] - p0;
            const double *wp = w + p0, *sp = s2 + p0, *dp = dt + p0;
            ACC11(a);
            ACC11(b);
            for (int64_t k0 = 0; k0 < m_; k0 += 256) {
                const int64_t nb = m_ - k0 < 256 ? m_ - k0 : 256;
                #pragma omp simd
                for (int64_t k = 0; k < nb; k++) lb[k] = log(sp[k0 + k] + u);
                #pragma omp simd reduction(+:RED11(a))
                for (int64_t k = 0; k < nb; k++) {
                    const double iq = 1.0 / (sp[k0 + k] + u);
                    double p = wp[k0 + k];
                    a0 += p * lb[k];
                    p *= iq;
                    POW11(a, p, iq);
                }
                #pragma omp simd
                for (int64_t k = 0; k < nb; k++) lb[k] = log(dp[k0 + k] + c);
                #pragma omp simd reduction(+:RED11(b))
                for (int64_t k = 0; k < nb; k++) {
                    const double iq = 1.0 / (dp[k0 + k] + c);
                    double p = wp[k0 + k];
                    b0 += p * lb[k];
                    p *= iq;
                    POW11(b, p, iq);
                }
            }
            double *o = ms + (size_t)i * (KM + 1);
            o[0] = a0; o[1] = a1; o[2] = a2; o[3] = a3; o[4] = a4; o[5] = a5; o[6] = a6; o[7] = a7; o[8] = a8; o[9] = a9; o[10] = a10;
            tl[0] += b0; tl[1] += b1; tl[2] += b2; tl[3] += b3; tl[4] += b4; tl[5] += b5; tl[6] += b6; tl[7] += b7; tl[8] += b8;
            tl[9] += b9; tl[10] += b10;
        }
        #pragma omp critical
        for (int k = 0; k <= KM; k++) T[k] += tl[k];
    }
    for (int k = 0; k <= KM; k++) mt[k] = T[k];
}

/* pass 2 of the expectation step fused with the moment pass at the same parameters (d, gam, c), for the
   case xi = 1: w <- g * invz_j (invz = zeta / tot), lhat, W, Wm, Wt as hot_estep2, and ms, mt as
   hot_moments with the new w. One read of the pairs instead of two. */
void hot_estep2m(int ns, const int64_t *offs, const int32_t *tgt, const double *s2, const double *dt, const double *msrc,
                 const double *invz, double *w, double *lhat, double *sums3, double d, double gam, double c,
                 double *ms, double *mt) {
    double W = 0, Wm = 0, Wt = 0;
    double T[KM + 1] = {0};
    #pragma omp parallel reduction(+:W,Wm,Wt)
    {
        double tl[KM + 1] = {0};
        double lb[256], pb[256];
        #pragma omp for schedule(dynamic, 16)
        for (int i = 0; i < ns; i++) {
            const double u = d * exp(gam * msrc[i]);
            const int64_t p0 = offs[i], m_ = offs[i + 1] - p0;
            double *wp = w + p0; const double *sp = s2 + p0, *dp = dt + p0; const int32_t *jp = tgt + p0;
            double s = 0, st = 0;
            ACC11(a);
            ACC11(b);
            for (int64_t k0 = 0; k0 < m_; k0 += 256) {
                const int64_t nb = m_ - k0 < 256 ? m_ - k0 : 256;
                #pragma omp simd reduction(+:s,st)
                for (int64_t k = 0; k < nb; k++) {
                    const double P = wp[k0 + k] * invz[jp[k0 + k]];
                    wp[k0 + k] = P; pb[k] = P; s += P; st += P * dp[k0 + k];
                }
                #pragma omp simd
                for (int64_t k = 0; k < nb; k++) lb[k] = log(sp[k0 + k] + u);
                #pragma omp simd reduction(+:RED11(a))
                for (int64_t k = 0; k < nb; k++) {
                    const double iq = 1.0 / (sp[k0 + k] + u);
                    double p = pb[k];
                    a0 += p * lb[k];
                    p *= iq;
                    POW11(a, p, iq);
                }
                #pragma omp simd
                for (int64_t k = 0; k < nb; k++) lb[k] = log(dp[k0 + k] + c);
                #pragma omp simd reduction(+:RED11(b))
                for (int64_t k = 0; k < nb; k++) {
                    const double iq = 1.0 / (dp[k0 + k] + c);
                    double p = pb[k];
                    b0 += p * lb[k];
                    p *= iq;
                    POW11(b, p, iq);
                }
            }
            lhat[i] = s; W += s; Wm += msrc[i] * s; Wt += st;
            double *o = ms + (size_t)i * (KM + 1);
            o[0] = a0; o[1] = a1; o[2] = a2; o[3] = a3; o[4] = a4; o[5] = a5; o[6] = a6; o[7] = a7; o[8] = a8; o[9] = a9; o[10] = a10;
            tl[0] += b0; tl[1] += b1; tl[2] += b2; tl[3] += b3; tl[4] += b4; tl[5] += b5; tl[6] += b6; tl[7] += b7; tl[8] += b8;
            tl[9] += b9; tl[10] += b10;
        }
        #pragma omp critical
        for (int k = 0; k <= KM; k++) T[k] += tl[k];
    }
    for (int k = 0; k <= KM; k++) mt[k] = T[k];
    sums3[0] = W; sums3[1] = Wm; sums3[2] = Wt;
}

/* pair sums of the maximization step (see ef_pair_sums in etasfast.c), vectorized */
void hot_pair_sums(int ns, const int64_t *offs, const double *s2, const double *dt, const double *w, const double *msrc,
                   double d, double gam, double c, double *acc) {
    double A0 = 0, A1 = 0, A2 = 0, A3 = 0, A4 = 0, A5 = 0, A6 = 0, A7 = 0, A8 = 0;
    #pragma omp parallel for schedule(dynamic, 32) reduction(+:A0,A1,A2,A3,A4,A5,A6,A7,A8)
    for (int i = 0; i < ns; i++) {
        const double m = msrc[i], u = d * exp(gam * m);
        const int64_t p0 = offs[i], m_ = offs[i + 1] - p0;
        const double *wp = w + p0, *sp = s2 + p0, *dp = dt + p0;
        double s_lq = 0, s_r = 0, s_rr = 0, s_ltc = 0, s_itc = 0, s_itc2 = 0;
        #pragma omp simd reduction(+:s_lq,s_r,s_rr,s_ltc,s_itc,s_itc2)
        for (int64_t k = 0; k < m_; k++) {
            const double wk = wp[k], q = sp[k] + u, r = u / q, tc = dp[k] + c, itc = 1.0 / tc;
            s_lq += wk * log(q); s_r += wk * r; s_rr += wk * r * (1.0 - r);
            s_ltc += wk * log(tc); s_itc += wk * itc; s_itc2 += wk * itc * itc;
        }
        A0 += s_lq; A1 += s_r; A2 += m * s_r; A3 += s_rr; A4 += m * s_rr; A5 += m * m * s_rr;
        A6 += s_ltc; A7 += s_itc; A8 += s_itc2;
    }
    acc[0] = A0; acc[1] = A1; acc[2] = A2; acc[3] = A3; acc[4] = A4; acc[5] = A5; acc[6] = A6; acc[7] = A7; acc[8] = A8;
}

/* ===================================================== forecasts, vectorized over events */
static const double HX8[8] = {-0.9602898564975363, -0.7966664774136267, -0.5255324099163290, -0.1834346424956498,
    0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363};
static const double HW8[8] = {0.1012285362903763, 0.2223810344533745, 0.3137066458778873, 0.3626837833783620,
    0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763};
static const double HX16[16] = {-0.9894009349916499, -0.9445750230732326, -0.8656312023878318, -0.7554044083550030,
    -0.6178762444026438, -0.4580167776572274, -0.2816035507792589, -0.0950125098376374, 0.0950125098376374,
    0.2816035507792589, 0.4580167776572274, 0.6178762444026438, 0.7554044083550030, 0.8656312023878318,
    0.9445750230732326, 0.9894009349916499};
static const double HW16[16] = {0.0271524594117541, 0.0622535239386479, 0.0951585116824928, 0.1246289712555339,
    0.1495959888165767, 0.1691565193950025, 0.1826034150449236, 0.1894506104550685, 0.1894506104550685,
    0.1826034150449236, 0.1691565193950025, 0.1495959888165767, 0.1246289712555339, 0.0951585116824928,
    0.0622535239386479, 0.0271524594117541};

static int first_ge(const double *t, int n, double v) {            /* first index with t >= v (t sorted) */
    int lo = 0, hi = n;
    while (lo < hi) { int mid = (lo + hi) >> 1; if (t[mid] < v) lo = mid + 1; else hi = mid; }
    return lo;
}

/* strong model, events older than `recent` days: out[w] = sum_j prod_j int over [s-tj, s-tj+week] of
   e^{-t/tau} (t+c)^{-1-omega}, 8-point Gauss-Legendre in log(t + c) (the formula of ef_strong_weeks) */
void hot_strong_old(int W, const double *s0, int n, const double *tj, const double *prod, double c, double omega, double tau,
                    double recent, double week, double *out) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int w = 0; w < W; w++) {
        const double s = s0[w];
        const int r0 = first_ge(tj, n, s - recent);
        double old = 0.0;
        #pragma omp simd reduction(+:old)
        for (int j = 0; j < r0; j++) {
            const double x0 = s - tj[j], u0 = log(x0 + c), u1 = log(x0 + week + c), hm = 0.5 * (u1 - u0), mid = 0.5 * (u1 + u0);
            double acc = 0.0;
            for (int i = 0; i < 8; i++) {
                const double u = mid + hm * HX8[i], x = exp(u);
                acc += HW8[i] * exp(-(x - c) / tau - omega * u);
            }
            old += prod[j] * acc * hm;
        }
        out[w] = old;
    }
}

/* basic model, old events: out[w] = sum_j w_j (F(x0 + week) - F(x0)), F(x) = int_0^x (t + c)^-p dt */
void hot_basic_old(int W, const double *s0, int n, const double *tj, const double *wj, double c, double p,
                   double recent, double week, double *out) {
    const double q = p - 1.0, L0 = log(c), e0 = exp(-q * L0);
    const int flat = fabs(q) < 1e-6;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int w = 0; w < W; w++) {
        const double s = s0[w];
        const int r0 = first_ge(tj, n, s - recent);
        double old = 0.0;
        if (flat) {
            #pragma omp simd reduction(+:old)
            for (int j = 0; j < r0; j++) {
                const double x0 = s - tj[j];
                old += wj[j] * ((log(x0 + week + c) - L0) - (log(x0 + c) - L0));
            }
        } else {
            #pragma omp simd reduction(+:old)
            for (int j = 0; j < r0; j++) {
                const double x0 = s - tj[j];
                old += wj[j] * ((e0 - exp(-q * log(x0 + week + c))) / q - (e0 - exp(-q * log(x0 + c))) / q);
            }
        }
        out[w] = old;
    }
}

/* triggered density integrated over [t0_k, t0_k + h) at query points (radians), from events before t0_k
   (t sorted): the formula of ef_window (haversine distance, 16-point Gauss-Legendre in log(t + c)) */
void hot_window(int nq, const double *t0, double h, const double *qla, const double *qlo,
                int n, const double *t, const double *la, const double *lo, const double *mp,
                double k0, double a, double c, double omega, double tau, double d, double gam, double rho,
                double R, double *out) {
    #pragma omp parallel for schedule(dynamic, 8)
    for (int k = 0; k < nq; k++) {
        const int nk = first_ge(t, n, t0[k]);
        const double cq = cos(qla[k]), tk = t0[k], qa = qla[k], qo = qlo[k];
        double s = 0.0;
        #pragma omp simd reduction(+:s)
        for (int j = 0; j < nk; j++) {
            const double dt = tk - t[j];
            const double s1 = sin(0.5 * (qa - la[j])), s2 = sin(0.5 * (qo - lo[j]));
            double hv = s1 * s1 + cos(la[j]) * cq * s2 * s2;
            hv = hv > 1.0 ? 1.0 : hv;
            const double r = 2.0 * R * asin(sqrt(hv));
            const double D2 = d * exp(gam * mp[j]);
            const double u0 = log(dt + c), u1 = log(dt + h + c), hm = 0.5 * (u1 - u0), mid = 0.5 * (u1 + u0);
            double acc = 0.0;
            for (int i = 0; i < 16; i++) {
                const double u = mid + hm * HX16[i], x = exp(u);
                acc += HW16[i] * exp(-(x - c) / tau - omega * u);
            }
            s += exp(a * mp[j]) * acc * hm * exp(-(1.0 + rho) * log(r * r + D2));
        }
        out[k] = k0 * s;
    }
}
