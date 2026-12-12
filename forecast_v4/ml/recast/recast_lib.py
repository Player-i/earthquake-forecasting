"""RECAST (Dascher-Cousineau, Shchur, Brodsky, Gunnemann 2023, GRL 50:e2023GL103909; official code
github.com/keliankaz/recast, UC Santa Cruz Noncommercial License) on the study's 57 subduction zones.

The official `eq` package (RecurrentTPP: GRU encoder plus a 32-component Weibull mixture for the next
inter-event time) is imported unchanged from the cloned repository (appended to the end of sys.path).
This module adds only: our catalogs as eq.data.Sequence objects, the authors' training protocol
(experiments/train_model/train_model.py, re-implemented without sacred/seml/wandb, same settings), and a
float64 evaluator of the trained model's conditional intensity with a reporting delay, wrapped as a
head-to-head (h2h) model object.

Conventions
- Times t: days since 1990-01-01, as the rest of the study. A RECAST sequence has its own origin t_origin
  (days since 1990-01-01) so that its times are >= 0, as eq.data.Sequence requires.
- Events: quakes at or above the zone's completeness, M >= mc - 0.05 (the study's rule). Mark: magnitude above
  completeness, m - mc_z: the authors' single-catalog input (m minus the mean magnitude) generalised to zones
  whose completeness differs (4.7 to 4.9); the model subtracts the training mean of the mark itself.
- One shared model for all zones: the 57 zone sequences form one batch (the authors' multi-sequence setting).
- Forecast with delay d at time T: RECAST's intensity given the events before T - d and no event after them,
  i.e. the hazard of the current inter-event-time distribution, h_k(T - t_{k-1}), with k the number of events
  before T - d. This is the exact analogue of the strong-ETAS forecast, which sums over parents before T - d
  only. Integrals of this piecewise intensity are exact (differences of the mixture's log survival).
"""
import copy
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

W = os.environ["QUAKE_WORKDIR"]
REPO = f"{W}/.cache/forecast_v4/ml/recast_repo"
if REPO not in sys.path:
    sys.path.append(REPO)            # appended at the end: nothing in the repo shadows other modules
import eq  # noqa: E402

D0 = pd.Timestamp("1990-01-01")
DL = 1.0 / 24.0
CACHE = f"{W}/.cache/forecast_v4/ml/recast"
# the authors' configuration (experiments/train_model/train_model.py defaults and config_ntpp.yaml)
AUTHORS = dict(context_size=32, num_components=32, dropout_proba=0.1, learning_rate=5e-2, max_epochs=1500,
               patience=200, min_delta=1e-3, mag_roundoff_error=0.1)


def td(s):
    """Days since 1990-01-01."""
    return (pd.Timestamp(s) - D0) / pd.Timedelta(days=1)


# ------------------------------------------------------------------------------------------------- catalogs
def events_study(g, z):
    """The study catalog of the zone (st_lib.zone_events: M >= mc, from 1990): the parents and targets of the
    development B and S."""
    ev = g["zone_events"](z)
    return ev.t.to_numpy(float), ev.magnitude.to_numpy(float)


def events_m40(A, g, z):
    """ComCat M >= mc - 0.05 quakes of the zone from 1973 (zone_m40): the parents of forecast_v3's final B
    (final.parents_from)."""
    a = A[z]
    a = a[a.magnitude >= g["ZMC"][z] - 0.05].sort_values("t", kind="stable")
    return a.t.to_numpy(float), a.magnitude.to_numpy(float)


def make_sequence(t, m, mc, t_origin, t_end, t_nll_start, dtype=torch.float32):
    """eq.data.Sequence of the events in [t_origin, t_end), times relative to t_origin, NLL from t_nll_start."""
    k = (t >= t_origin) & (t < t_end)
    tt = t[k] - t_origin
    inter = np.diff(tt, prepend=[0.0], append=[t_end - t_origin])
    return eq.data.Sequence(inter_times=torch.as_tensor(inter, dtype=dtype), t_start=0.0,
                            t_nll_start=float(t_nll_start - t_origin), mag=torch.as_tensor(m[k] - mc, dtype=dtype))


def split_sequences(cats, mcs, t_origin, train_start, val_start, val_end):
    """The authors' time split (eq/catalogs/utils.train_val_test_split_sequence), per zone: train = events in
    [origin, val_start) with NLL from train_start; val = events in [origin, val_end) with NLL from val_start."""
    tr, va = [], []
    for (t, m), mc in zip(cats, mcs):
        tr.append(make_sequence(t, m, mc, t_origin, val_start, train_start))
        va.append(make_sequence(t, m, mc, t_origin, val_end, val_start))
    return tr, va


# ------------------------------------------------------------------------------------------------- training
def train_recast(train_seqs, val_seqs, ckpt_dir, seed=0, learning_rate=None, batch_size=None, max_epochs=None,
                 log_every=50, verbose=True):
    """Train eq.models.RecurrentTPP as experiments/train_model/train_model.py does for the NTPP: seed_everything,
    tau_mean and mag_mean from the training sequences, b by maximum likelihood (unused by the likelihood),
    Adam, float32, ModelCheckpoint on val_loss, EarlyStopping(patience 200, min_delta 1e-3), max 1500 epochs,
    then the checkpoint with the best validation loss. All zone sequences go in one batch."""
    import pytorch_lightning as pl
    import pytorch_lightning.callbacks as plc
    cfg = dict(AUTHORS)
    if learning_rate is not None:
        cfg["learning_rate"] = float(learning_rate)
    if max_epochs is not None:
        cfg["max_epochs"] = int(max_epochs)
    pl.seed_everything(seed, workers=True)
    tau_mean = torch.cat([s.inter_times[:-1] for s in train_seqs]).mean().item()
    mag_mean = torch.cat([s.mag for s in train_seqs]).mean().item()
    richter_b = math.log10(math.e) / (mag_mean - 0.0 + 0.5 * cfg["mag_roundoff_error"])
    model = eq.models.RecurrentTPP(context_size=cfg["context_size"], num_components=cfg["num_components"],
                                   dropout_proba=cfg["dropout_proba"], learning_rate=cfg["learning_rate"],
                                   tau_mean=tau_mean, mag_mean=mag_mean, richter_b=richter_b, mag_completeness=0.0)
    bs = len(train_seqs) if batch_size is None else int(batch_size)
    dl_train = eq.data.InMemoryDataset(train_seqs).get_dataloader(batch_size=bs, shuffle=True)
    dl_val = eq.data.InMemoryDataset(val_seqs).get_dataloader(batch_size=len(val_seqs))
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt = plc.ModelCheckpoint(monitor="val_loss", dirpath=ckpt_dir)
    stop = plc.EarlyStopping(monitor="val_loss", patience=cfg["patience"], min_delta=cfg["min_delta"])

    class History(pl.Callback):
        def __init__(self):
            self.rows, self.t0 = [], time.time()

        def on_train_epoch_end(self, trainer, module):
            cm = trainer.callback_metrics
            r = dict(epoch=int(trainer.current_epoch), train_loss=float(cm.get("train_loss", np.nan)),
                     val_loss=float(cm.get("val_loss", np.nan)), sec=time.time() - self.t0)
            self.rows.append(r)
            if verbose and (r["epoch"] % log_every == 0):
                print(f"  epoch {r['epoch']:5d}  train {r['train_loss']:.5f}  val {r['val_loss']:.5f}  "
                      f"best {float(ckpt.best_model_score) if ckpt.best_model_score is not None else np.nan:.5f}  "
                      f"{r['sec']:.0f} s", flush=True)

    hist = History()
    trainer = pl.Trainer(logger=False, accelerator="cpu", devices=1, max_epochs=cfg["max_epochs"],
                         callbacks=[ckpt, stop, hist], enable_progress_bar=False, enable_model_summary=False,
                         precision="32-true", num_sanity_val_steps=0, deterministic=False)
    t0 = time.time()
    trainer.fit(model, dl_train, val_dataloaders=dl_val)
    secs = time.time() - t0
    best = eq.models.RecurrentTPP.load_from_checkpoint(ckpt.best_model_path, map_location="cpu")
    best.eval()
    info = dict(seed=seed, best_val_loss=float(ckpt.best_model_score), best_path=ckpt.best_model_path,
                epochs_run=len(hist.rows), stopped_epoch=int(stop.stopped_epoch), train_seconds=secs,
                tau_mean=tau_mean, mag_mean=mag_mean, richter_b=richter_b, batch_size=bs, **cfg)
    return best, info, pd.DataFrame(hist.rows)


def nll_eq(model, seqs):
    """The authors' NLL (model.nll_loss: per sequence, per day of the NLL window), float32 as in training."""
    model.eval()
    with torch.no_grad():
        b = eq.data.Batch.from_list(seqs)
        return model.nll_loss(b).numpy()


# ------------------------------------------------------------------------------------------------- forecaster
def _logsumexp(a, axis=-1):
    mx = np.max(a, axis=axis, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0.0)
    return (mx + np.log(np.sum(np.exp(a - mx), axis=axis, keepdims=True))).squeeze(axis)


class Forecaster:
    """RECAST's conditional intensity in one zone, float64, from the trained model and the zone's events.

    Contexts come from the model's own get_context (eval mode, so no dropout) on the zone's whole sequence:
    context[k] is the GRU state after events 0..k-1 (context[0] = 0), and the mixture it parameterises is the
    distribution of the time from event k-1 to event k. Everything below reads those mixtures."""

    def __init__(self, model, t, m, mc, t_origin, t_stop):
        k = (t >= t_origin) & (t < t_stop)
        self.t = np.asarray(t[k], float)
        self.m = np.asarray(m[k], float)
        self.t_origin = float(t_origin)
        if self.t.size and np.any(np.diff(self.t) < 0):
            raise ValueError("events must be sorted by time")
        md = copy.deepcopy(model).double().eval()
        seq = make_sequence(self.t, self.m, mc, t_origin, max(t_stop, self.t[-1] + 1.0 if self.t.size else t_stop),
                            t_origin, dtype=torch.float64)
        with torch.no_grad():
            ctx = md.get_context(eq.data.Batch.from_list([seq]))[0]            # (N + 1, C)
            d = md.get_inter_time_dist(ctx)
            self.ctx = ctx.numpy().copy()                                     # GRU state after events 0..k-1
            self.scale = d.component_distribution.scale.numpy().copy()        # (N + 1, K)
            self.shape = d.component_distribution.shape.numpy().copy()
            self.logw = torch.log_softmax(d.mixture_distribution.logits, -1).numpy().copy()
        del md
        self.eps = 1e-10
        self._full = None

    # mixture of Weibulls: S(x) = sum_j w_j exp(-scale_j x^shape_j), hazard = pdf / S (eq.distributions)
    def log_surv(self, k, x):
        x = np.maximum(np.asarray(x, float), self.eps)[..., None]
        return _logsumexp(self.logw[k] - self.scale[k] * x ** self.shape[k])

    def log_haz(self, k, x):
        x = np.maximum(np.asarray(x, float), self.eps)[..., None]
        lp = _logsumexp(self.logw[k] + np.log(self.scale[k]) + np.log(self.shape[k]) + (self.shape[k] - 1.0) * np.log(x)
                        - self.scale[k] * x ** self.shape[k])
        return lp - self.log_surv(k, x[..., 0])

    def index(self, T, delay):
        """k = number of events before T - delay (the current interval's index)."""
        k = np.searchsorted(self.t, np.asarray(T, float) - delay, side="left")
        if np.any(k < 1):
            raise ValueError("a forecast time has no event in its history")
        return k

    def log_intensity(self, T, delay):
        T = np.asarray(T, float)
        k = self.index(T, delay)
        return self.log_haz(k, T - self.t[k - 1])

    def _ls0(self, k, delay):
        """log S_k(delay); exactly 0 at delay 0 (the model's likelihood takes S(0) = 1, not S(1e-10))."""
        if delay <= 0:
            return np.zeros(np.shape(k))
        return self.log_surv(k, np.full(np.shape(k), float(delay)))

    def cumulative(self, T, delay):
        """C(T): integral of the delayed forecast intensity from t_0 + delay to T (exact, piecewise)."""
        T = np.asarray(T, float)
        if self._full is None or self._full[0] != delay:
            n = self.t.size
            kk = np.arange(1, n)
            full = -self.log_surv(kk, self.t[1:] - self.t[:-1] + delay) + self._ls0(kk, delay)
            self._full = (delay, np.r_[0.0, np.cumsum(full)])
        F = self._full[1]
        k = self.index(T, delay)
        part = -self.log_surv(k, T - self.t[k - 1]) + self._ls0(k, delay)
        return F[k - 1] + part


# ------------------------------------------------------------------------------------------------- blind window
class MCPredictor:
    """E[lambda(T) | H(T - delay)] under RECAST itself: the blind window (T - delay, T) is marginalised with the
    model's own dynamics (Weibull-mixture waiting times, Gutenberg-Richter marks with the model's b, GRU updates),
    as RecurrentTPP.sample does. With k the current interval (last reported event k-1 at s0, no event known up to
    s0 + u, u = T - delay - s0, x = T - s0):
        E[lambda(T)] = (1 - p) h_k(x) + p E[lambda(T) | an event in (s0 + u, T)],   p = 1 - S_k(x) / S_k(u);
    the first term is exact; the second is simulated: the first event's time from its truncated distribution
    (component j with probability proportional to w_j (S_j(u) - S_j(x)), then inverse transform), its mark from
    the model's GR, the GRU update, then plain forward simulation until the next event falls after T. A path's
    intensity at T is the hazard of its last state at T minus its last event."""

    def __init__(self, model, max_steps=2000, chunk=200_000):
        import torch.nn.functional as F
        self.F = F
        md = copy.deepcopy(model).double().eval()
        self.md = md
        self.K = md.num_components
        self.ltm, self.mm = float(md.log_tau_mean), float(md.mag_mean)
        self.b, self.mmin, self.mmax = float(md.richter_b), float(md.mag_completeness), 10.0
        self.max_steps, self.chunk = int(max_steps), int(chunk)
        self.capped, self.paths, self.steps = 0, 0, 0

    def _params(self, ctx):
        p = self.md.hypernet_time(ctx)
        sc, sh, wl = torch.split(p, [self.K, self.K, self.K], dim=-1)
        return self.F.softplus(sc.clamp_min(-5.0)), self.F.softplus(sh.clamp_min(-5.0)), self.F.log_softmax(wl, -1)

    @staticmethod
    def _log_haz(sc, sh, lw, y):
        y = y.clamp_min(1e-10)[:, None]
        a = sc * y ** sh
        return (torch.logsumexp(lw + sc.log() + sh.log() + (sh - 1.0) * y.log() - a, -1)
                - torch.logsumexp(lw - a, -1))

    def _step(self, ctx, inter, mag):
        f = torch.stack([torch.log(inter.clamp_min(1e-10)) - self.ltm, mag - self.mm], -1)[:, None, :]
        out, _ = self.md.rnn(f, ctx[None].contiguous())
        return out[:, 0, :]

    def _mag(self, n, gen):
        u = torch.rand(n, generator=gen, dtype=torch.float64)
        lo, hi = 10.0 ** (-self.b * self.mmin), 10.0 ** (-self.b * self.mmax)
        return -torch.log10(-u * (lo - hi) + lo) / self.b

    @staticmethod
    def _pick(lw_or_logq, gen):
        return torch.multinomial(torch.softmax(lw_or_logq, -1), 1, generator=gen)[:, 0]

    def _draw(self, sc, sh, lw, gen):
        """Unconditional waiting time from the mixture (eq Weibull.rsample, with its eps)."""
        j = self._pick(lw, gen)[:, None]
        e = -torch.log(torch.rand(sc.shape[0], generator=gen, dtype=torch.float64))
        return (e / sc.gather(1, j)[:, 0] + 1e-10) ** (1.0 / sh.gather(1, j)[:, 0])

    def simulate(self, fc, k, s0, u, x, T, M, gen):
        """Per node: mean and Monte Carlo variance of the mean of lambda(T) over M paths that have an event in the
        blind window (s0 + u, T)."""
        n = k.size
        mean, var = np.zeros(n), np.zeros(n)
        per = max(1, self.chunk // M)
        with torch.no_grad():
            for i0 in range(0, n, per):
                sl = slice(i0, min(n, i0 + per))
                nn_ = sl.stop - sl.start
                rep = lambda a: torch.as_tensor(np.repeat(np.asarray(a)[sl], M, axis=0))
                ctx = rep(fc.ctx[k])
                sc, sh, lw = rep(fc.scale[k]), rep(fc.shape[k]), rep(fc.logw[k])
                uu, xx, TT, last = rep(u), rep(x), rep(T), rep(s0)
                a_u = sc * uu[:, None] ** sh
                a_x = sc * xx[:, None] ** sh
                fin = torch.isfinite(a_u)
                dax = torch.where(fin, a_x - torch.where(fin, a_u, 0.0), 0.0)
                logq = torch.where(fin, lw - torch.where(fin, a_u, 0.0) + torch.log((-torch.expm1(-dax)).clamp_min(1e-300)),
                                   torch.full_like(a_u, -np.inf))
                j = self._pick(logq, gen)[:, None]
                au, ax = a_u.gather(1, j)[:, 0], a_x.gather(1, j)[:, 0]
                v = torch.rand(au.shape[0], generator=gen, dtype=torch.float64)
                tgt = au - torch.log1p(-v * (-torch.expm1(-(ax - au))))
                Y = (tgt / sc.gather(1, j)[:, 0]) ** (1.0 / sh.gather(1, j)[:, 0])
                Y = torch.minimum(torch.maximum(Y, uu), xx)
                c = self._step(ctx, Y, self._mag(Y.shape[0], gen))
                last = last + Y
                val = torch.empty(Y.shape[0], dtype=torch.float64)
                act = torch.arange(Y.shape[0])
                for step in range(self.max_steps):
                    sc, sh, lw = self._params(c)
                    X = self._draw(sc, sh, lw, gen)
                    done = last + X >= TT[act]
                    if done.any():
                        val[act[done]] = self._log_haz(sc[done], sh[done], lw[done], TT[act[done]] - last[done]).exp()
                    keep = ~done
                    self.steps += int(act.shape[0])
                    if not keep.any():
                        break
                    act, last, Xk = act[keep], last[keep], X[keep]
                    c = self._step(c[keep], Xk, self._mag(int(keep.sum()), gen))
                    last = last + Xk
                else:
                    sc, sh, lw = self._params(c)
                    val[act] = self._log_haz(sc, sh, lw, TT[act] - last).exp()
                    self.capped += int(act.shape[0])
                self.paths += int(Y.shape[0])
                vv = val.view(nn_, M).numpy()
                mean[sl] = vv.mean(1)
                var[sl] = vv.var(1, ddof=1) / M if M > 1 else 0.0
        return mean, var

    def predictive(self, fc, T, delay, M, gen, min_p=1e-12):
        """E[lambda(T) | H(T - delay)] at times T (per node: estimate, its Monte Carlo variance, p and h_k(x))."""
        T = np.asarray(T, float)
        k = fc.index(T, delay)
        s0 = fc.t[k - 1]
        x = T - s0
        u = np.maximum(x - delay, 0.0)
        p = -np.expm1(fc.log_surv(k, x) - fc.log_surv(k, u))
        h = np.exp(fc.log_haz(k, x))
        lam, var = h.copy(), np.zeros_like(h)
        sel = p > min_p
        if sel.any():
            m, v = self.simulate(fc, k[sel], s0[sel], u[sel], x[sel], T[sel], M, gen)
            lam[sel] = (1.0 - p[sel]) * h[sel] + p[sel] * m
            var[sel] = p[sel] ** 2 * v
        return lam, var, p, h

    def correction(self, fc, edges, delay, M, gen, seg=1.0, nodes=4):
        """Per block: integral of E[lambda] - h_k (the blind-window correction to the no-new-event forecast) by
        composite Gauss-Legendre quadrature in log elapsed time (segments of at most `seg` in ln x, `nodes` each),
        and its Monte Carlo variance."""
        edges = np.asarray(edges, float)
        t = fc.t
        n = t.size
        ws, we = t + delay, np.r_[t[1:] + delay, np.inf]          # active window of interval k = 1..n
        sel = np.nonzero((we > edges[0]) & (ws < edges[-1]))[0]
        kk, A, B = [], [], []
        for i in sel:
            a, b = max(ws[i], edges[0]), min(we[i], edges[-1])
            b0 = int(np.searchsorted(edges, a, side="right") - 1)
            b1 = int(np.searchsorted(edges, b, side="left") - 1)
            for bl in range(max(b0, 0), min(b1, edges.size - 2) + 1):
                lo_, hi_ = max(a, edges[bl]), min(b, edges[bl + 1])
                if hi_ > lo_:
                    kk.append(i + 1); A.append(lo_); B.append(hi_)
        kk, A, B = np.array(kk), np.array(A), np.array(B)
        s0 = t[kk - 1]
        la, lb = np.log(A - s0), np.log(B - s0)
        nseg = np.maximum(1, np.ceil((lb - la) / seg)).astype(int)
        xi, wi = np.polynomial.legendre.leggauss(nodes)
        rows, xs, ws_ = [], [], []
        for r in range(kk.size):
            e = np.linspace(la[r], lb[r], nseg[r] + 1)
            h_ = np.diff(e) / 2
            L = (e[:-1, None] + h_[:, None] * (xi[None, :] + 1)).ravel()
            xs.append(np.exp(L)); ws_.append((h_[:, None] * wi[None, :]).ravel() * np.exp(L)); rows.append(np.full(L.size, r))
        rows, X, Wq = np.concatenate(rows), np.concatenate(xs), np.concatenate(ws_)
        lam, var, p, h = self.predictive(fc, s0[rows] + X, delay, M, gen)
        blk = np.clip(np.searchsorted(edges, A[rows], side="right") - 1, 0, edges.size - 2)
        C = np.bincount(blk, weights=Wq * (lam - h), minlength=edges.size - 1)
        V = np.bincount(blk, weights=Wq ** 2 * var, minlength=edges.size - 1)
        return C, V, dict(pieces=int(kk.size), nodes=int(X.size))


# ------------------------------------------------------------------------------------------------- strong ETAS totals
def etas_total_rate(zm, T, delay, which="main"):
    """Zone total of strong ETAS's triggered rate (per day, M >= mc) at times T from parents before T - delay:
    sum_j prod_j e^{-dt/tau} (dt + c)^{-1-omega} (variants.ZoneModel: prod includes the in-zone share)."""
    k0, a, c, om, tau, d, gm, rh = zm.par
    if which == "sub":
        if zm.sub is None:
            return np.zeros(len(T))
        tj, pj = zm.sub["t"], zm.sub["prod"]
    else:
        tj, pj = zm.t, zm.prod
    o = np.argsort(tj, kind="stable")
    tj, pj = tj[o], pj[o]
    T = np.asarray(T, float)
    out = np.zeros(T.size)
    n = np.searchsorted(tj, T - delay, side="left")
    for i in range(T.size):
        if n[i]:
            dt = T[i] - tj[:n[i]]
            out[i] = np.sum(pj[:n[i]] * np.exp(-dt / tau) * (dt + c) ** (-1.0 - om))
    return out


def etas_total_cum(zm, bounds, delay, which="main"):
    """Cumulative expected triggered count (M >= mc) up to each bound: variants.ZoneModel.comp_bounds."""
    return zm.comp_bounds(np.asarray(bounds, float), delay, which=which)


# ------------------------------------------------------------------------------------------------- h2h adapter
class RecastModel:
    """Head-to-head model object (forecast_v4 h2h). rate(t, x) = R_z(t) p_z(x | t), with R_z RECAST's delayed
    forecast intensity of M >= mc quakes in zone z and p_z(x | t) = B(t, x) / Btot_z(t) strong ETAS's spatial
    density at that moment (B: forecast_v3 variants.ZoneModel, same delay); expected counts per block are exact
    integrals of R_z. Forecasters are built in prepare from the zone events before the period end only.

    events(z) -> (t, m): the zone's M >= mc catalog; t_origin: start of RECAST's history (days since 1990-01-01)."""

    def __init__(self, name, model, zms, events, mcs, t_origin):
        self.name, self.model, self.zms, self.events, self.mcs = name, model, zms, events, mcs
        self.t_origin = float(t_origin)
        self.fc, self._key = {}, None

    def prepare(self, T1, T2, delay, zones, targets):
        key = (float(T1), float(T2), tuple(zones))
        if key != self._key:
            self.fc = {}
            for z in zones:
                t, m = self.events(z)
                self.fc[z] = Forecaster(self.model, t, m, self.mcs[z], self.t_origin, T2)
            self._key = key

    def spatial_log_density(self, z, t, la, lo, delay):
        zm = self.zms[z]
        lam = zm.mu(la, lo) + zm.trig(t, la, lo, delay)
        tot = zm.bg_day + etas_total_rate(zm, t, delay)
        return np.log(lam) - np.log(tot)

    def log_rate(self, z, t, la, lo, delay):
        return self.fc[z].log_intensity(t, delay) + self.spatial_log_density(z, t, la, lo, delay)

    def expected(self, z, edges, delay):
        return np.diff(self.fc[z].cumulative(np.asarray(edges, float), delay))


class RecastMCModel(RecastModel):
    """As RecastModel, but R_z(t) = E[lambda(t) | H(t - delay)] with the blind window marginalised by RECAST's own
    dynamics (MCPredictor): Monte Carlo at the targets (M_target paths each) and in the expected counts (the
    blind-window correction integrated by quadrature, M_int paths per node; its Monte Carlo variance is passed to
    the harness). Reproducible: one torch generator per zone, seeded from `seed` and the zone's index."""

    def __init__(self, name, model, zms, events, mcs, t_origin, M_target=4000, M_int=32, seed=20231, seg=1.0, nodes=4):
        super().__init__(name, model, zms, events, mcs, t_origin)
        self.M_target, self.M_int, self.seed, self.seg, self.nodes = int(M_target), int(M_int), int(seed), seg, nodes
        self.pred = MCPredictor(model)
        self.diag = {}

    def _gen(self, z, which):
        zi = sorted(self.fc).index(z) if z in self.fc else 0
        return torch.Generator().manual_seed(self.seed + 1000 * zi + (0 if which == "rate" else 7))

    def log_rate(self, z, t, la, lo, delay):
        lam, var, p, h = self.pred.predictive(self.fc[z], t, delay, self.M_target, self._gen(z, "rate"))
        self.diag.setdefault(z, {})["targets"] = dict(lam=lam, var=var, p=p, h=h)
        return np.log(lam) + self.spatial_log_density(z, t, la, lo, delay)

    def expected(self, z, edges, delay):
        E0 = np.diff(self.fc[z].cumulative(np.asarray(edges, float), delay))
        C, V, info = self.pred.correction(self.fc[z], edges, delay, self.M_int, self._gen(z, "int"), self.seg, self.nodes)
        self.diag.setdefault(z, {})["expected"] = dict(E0=E0, C=C, V=V, **info)
        return E0 + C, V
