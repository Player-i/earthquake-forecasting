# V5.28 · Causal direction

Keep V5.27 amplitudes and splits unchanged. For each parent use at most
the nearest 16 already available noncoincident neighbors within 20 km
at parent availability, excluding ties in time. Sum their doubled-angle
unit vectors and divide by n+4 to give C,S. Inside a complete disk of
radius R at most 20 km contained in the rectangle, multiply the parent
kernel by 1 + 0.75 (1−r²/R²)² r²/(r²+0.2²) (C cos 2θ + S sin 2θ)
with distances in km. Outside keep the same kernel. The angular correction
integrates to zero. Compare aligned against isotropy and a 90° rotation
(negated correction), same reporting cells, likelihood and paired
intervals as V5.27. Require consistent improvement over both controls.
