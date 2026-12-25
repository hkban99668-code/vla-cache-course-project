# Frozen paired Spatial 4090 report

Source SHA256: 31ba9f3dee769eac7432e81b5d85cc9b6cce51d7f8ace7fb718a5d6aa686679f

All results on identical task/state episodes; success is episode-weighted, not averaged across frames. ms and prefill are means within episodes then equal across episodes. wall_s includes rollout overhead. steps/s = episode steps/wall_s, not network FPS. Peak MiB is logged max memory allocated, not total device memory. Same logged hardware/runtime only; no comparison to A10 or LAC. No tuning from these episodes. Legacy rule is drift*(1+age), not R1/R2. McNemar p-values and bootstrap intervals exploratory, unadjusted; intervals assume independent episodes (task correlations may violate this).

## all: 100 paired episodes

|Mode|Success|Action ms|Prefill ms|Wall s|Steps/s|Peak MiB|
|---|---:|---:|---:|---:|---:|---:|
|off|86/100 (86.0%)|372.03|49.25|84.54|1.482|15236.3|
|on|84/100 (84.0%)|388.08|53.69|87.54|1.446|15190.5|
|drift|84/100 (84.0%)|396.81|52.86|89.52|1.428|15191.0|
|random|89/100 (89.0%)|396.62|52.72|84.62|1.422|15191.3|
|rule|86/100 (86.0%)|387.90|51.55|85.28|1.456|15191.2|
|asp|84/100 (84.0%)|409.06|54.15|89.21|1.404|15191.1|

| ASP vs | Success difference (pp) | paired 95% bootstrap (pp) | ASP-only / comparator-only | exact p |
|---|---:|---:|---:|---:|
|off|-2.00|[-9.00, 4.00]|5/7|0.7744|
|on|+0.00|[-8.00, 8.00]|9/9|1|
|drift|+0.00|[-8.00, 8.00]|9/9|1|
|random|-5.00|[-13.00, 3.00]|5/10|0.3018|
|rule|-2.00|[-9.00, 5.00]|6/8|0.7905|

## seen_task_0_7: 80 paired episodes

|Mode|Success|Action ms|Prefill ms|Wall s|Steps/s|Peak MiB|
|---|---:|---:|---:|---:|---:|---:|
|off|71/80 (88.8%)|372.37|49.34|82.31|1.480|15237.3|
|on|67/80 (83.8%)|388.57|53.78|87.54|1.444|15190.9|
|drift|70/80 (87.5%)|396.23|52.84|86.29|1.428|15191.4|
|random|71/80 (88.8%)|396.68|52.71|83.92|1.421|15191.9|
|rule|72/80 (90.0%)|386.82|51.43|81.74|1.458|15191.7|
|asp|70/80 (87.5%)|409.37|54.19|86.00|1.401|15191.6|

| ASP vs | Success difference (pp) | paired 95% bootstrap (pp) | ASP-only / comparator-only | exact p |
|---|---:|---:|---:|---:|
|off|-1.25|[-8.75, 6.25]|4/5|1|
|on|+3.75|[-5.00, 12.50]|8/5|0.5811|
|drift|+0.00|[-8.75, 8.75]|6/6|1|
|random|-1.25|[-8.75, 6.25]|4/5|1|
|rule|-2.50|[-10.00, 3.75]|3/5|0.7266|

## unseen_task_8_9: 20 paired episodes

|Mode|Success|Action ms|Prefill ms|Wall s|Steps/s|Peak MiB|
|---|---:|---:|---:|---:|---:|---:|
|off|15/20 (75.0%)|370.64|48.89|93.46|1.491|15232.2|
|on|17/20 (85.0%)|386.12|53.32|87.55|1.455|15188.8|
|drift|14/20 (70.0%)|399.13|52.94|102.40|1.426|15189.1|
|random|18/20 (90.0%)|396.37|52.75|87.40|1.426|15189.1|
|rule|14/20 (70.0%)|392.25|52.05|99.45|1.450|15189.1|
|asp|14/20 (70.0%)|407.80|53.99|102.05|1.417|15189.1|

| ASP vs | Success difference (pp) | paired 95% bootstrap (pp) | ASP-only / comparator-only | exact p |
|---|---:|---:|---:|---:|
|off|-5.00|[-20.00, 10.00]|1/2|1|
|on|-15.00|[-35.00, 5.00]|1/4|0.375|
|drift|+0.00|[-25.00, 25.00]|3/3|1|
|random|-20.00|[-40.00, 0.00]|1/5|0.2188|
|rule|+0.00|[-25.00, 25.00]|3/3|1|
