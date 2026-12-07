# Restricted Copper Boundary dependence experiment

The targets are four forecast steps for eight fixed NeuroPAL-informed class means, chosen lexically from the 23-class assay. The other 15 classes are the auxiliary population. The strongest verified C192 multiscale mean is unchanged and the four-step predictions are slices of its direct H16 forecasts. Dependence and scale fits used the five earlier calibration recordings. Evaluation used six previously analyzed recordings and 408 identical origins for all arms.

| Law | Joint NLL | Fair Energy | Marginal CRPS |
|---|---:|---:|---:|
| Local mean, own-activity variance, fixed correlation | **−9.34640** | 1.113285 | 0.141139 |
| Only auxiliary-state correlation | −9.30456 | 1.113007 | 0.141139 |
| Own-state correlation control | −9.32076 | 1.112961 | 0.141139 |
| Irrelevant-state correlation control | −9.26202 | 1.113022 | 0.141139 |
| 32-frame-past auxiliary correlation control | −9.27380 | 1.113460 | 0.141139 |
| Auxiliary scale only | −9.35097 | 1.111696 | 0.140937 |
| Independence control, exact same marginals | −0.86030 | 1.127634 | 0.141139 |

The primary dependence contrast worsened NLL by **0.04184 nats per trajectory**, with a paired gain interval of **−0.08059 to +0.00597**. It lost on five of six animals, trailed the own-state control and reduced fair Energy by only **0.025%**. The tiny temporal variogram deterioration and spatial and spatiotemporal reductions are visible in the raw atlas. Auxiliary scale's gain was **0.00458 nats** and is not material at the frozen threshold. Independence destruction shows that dependence mattered for these forecasts while dynamic auxiliary information failed the advancement gate. Keep fixed correlation and the own-history variance structure. [All factorials, controls and recording values](raw/biology/bio_dependence.json)
