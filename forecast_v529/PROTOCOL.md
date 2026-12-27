# V5.29 · Can partial pooling reduce the cost of zero prior M4 counts?

Replay V5.26 weekly rows only. Keep V5.23 M3 Gamma rule, A and B.
From issued counts n3,n4 and issued Mcat define
q0 = 10^(-(max(4,Mcat)-max(3,Mcat))), qprior = (q0+.1)/2,
q = (n4+2*qprior)/(n3+2). Forecast M4 with
1−(1+q*B/(2+A))^(−(n3+.25)). Compare with issued USGS, V5.23,
q=.1, q=qprior and the same shrinkage with prior fixed at .1.
Report both V5.23 panels and Mcat>4 vs ≤4. Use paired log and Brier
scores, 10,000 overlapping-sequence group bootstrap draws, seed 529.
No fitting or outcome-dependent exclusions. Require positive paired
mean log improvement over both USGS and V5.23 on both panels to advance.
Exploratory only, motivated by V5.26 losses on these cases.
This borrows information across magnitudes, without recovering unseen events.
