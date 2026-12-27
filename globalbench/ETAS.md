# Conditional temporal ETAS benchmark

Each catalogue window supplies one sequence. The seed at day 0 and all
reported events above the input floor through day 2 are observed history.
The model pools parameters across training sequences, treats their
likelihood contributions as independent, and uses no coordinates. The
background rate is per sequence per day. No spatial or time-dependent
detection correction is fitted. The resulting branching ratio is a model
parameter for the selected windows and magnitude floor.

## Intensity and training

Let $u$ be the raw magnitude floor and $M-u$ have an exponential law
with rate $b\ln(10)$. For an event at time $t_i$ with magnitude $m_i$,

$$
\lambda(t)=\mu+\sum_{i:t_i<t} k(m_i)g(t-t_i),\qquad
g(s)=\frac{p-1}{c}(1+s/c)^{-p}, \quad
k(m)=n\frac{10^{\alpha(\min(m,7.5)-u)}}
{E[10^{\alpha(\min(M,7.5)-u)}]}.
$$

The kernel integrates to one on positive times, so $n$ is the mean
number of direct offspring. The cap affects productivity only. The
continuous Gutenberg–Richter estimate $b=1/(\ln(10)\,\overline{M-u})$
uses post-issue training magnitudes, with bounds [0.4, 2] and fallback 1
for no events. The second stage fits the time likelihood conditional on
the day-2 histories, with $b$ fixed. For each training window it sums
log intensities of events from issue to week end and subtracts the exact
integrated intensity over this interval, including the short gap and all
empty periods. Events with identical reported times share the same
pre-event history.

L-BFGS-B starts at $(\mu,n,\alpha,c,p)=(0.03,0.65,0.75,0.03,1.15)$.
The bounds are $[10^{-7},100]$, $[0.001,0.99]$, $[0,1.3]$,
$[0.0002,1]$ and $[1.03,2]$ respectively. All positive parameters except
$\alpha$ use log coordinates, with $p-1$ transformed in place of $p$.

If there are over 800,000 child–parent pairs, the code targets roughly
that many evaluations. It retains all children in short sequences and
decreases the fraction retained in longer ones inversely with the mean
parent count, keeping at least one child per nonempty sequence. It draws
one child uniformly per consecutive event-index stratum (NumPy seed
18371) and weights its log intensity by stratum size. Every sampled child
retains all earlier parents. The compensator and mark fit remain exact
for the given kernel and numerical mark normalization. The diagnostics
include actual sampling counts and optimizer status.

## Probability of at least one hit

Write $r$ for time remaining to week end. A new event with an independent
mark has probability $z(r)$ of producing a hit in its own subtree,
including itself. Poisson thinning over its direct children gives

$$
z(r)=1-E\left[\mathbf{1}\{r>7\text{ or }M<3.95\}
\exp\left(-k(M)\int_0^r g(s)z(r-s)\,ds\right)\right].
$$

A gap event, even a large one, must produce descendants during the week
to count. Let $T$ be the time of week end and $\lambda_H(t)$ the
immigrant rate plus direct triggering from the day-2 history alone.
The requested probability is

$$
1-\exp\left(-\int_2^T\lambda_H(t)z(T-t)\,dt\right).
$$

The deterministic calculation uses exact Omori mass per bin and midpoint
values of $z$, with 1,536 bins over the week and 96 over a 0.043-day gap
grid. The first gap bin used is clipped to the actual delay. Fixed-point
iteration stops when successive probabilities differ by less than
$10^{-11}$. Mark integration uses 32-point Gauss–Legendre quadrature
on each side of 3.95 through 7.5 and the remaining tail mass at the cap.
