# When does collective neural activity improve forecasting?

## Research question

How much does access to local history, statistically related channels or a global population summary improve forecast loss on previously unseen recordings? Do any gains vary predictably with forecast horizon and a pre-origin activity measure?

## Methods

Use the Copper Boundary dataset of 27 animals and a fixed 23-class assay. We compare common-origin ridge forecasters under prefix and training-only scaling, then estimate cross-fitted residual corrections from other-class histories. The descriptive atlas reports contrasts by class and horizon. H5 factorials pair two point means with fixed and activity-dependent joint covariances. The unit of biological inference is the animal. The benchmark comparison distinguishes same-deposit transfer from different-dataset published evidence. [Copper Boundary source](https://doi.org/10.5061/dryad.w9ghx3g4v) · [POCO](https://arxiv.org/abs/2506.14957v2) · [CAPT](https://arxiv.org/abs/2607.23258v3)

## Verified exploratory results

The local multiscale C192 candidate lowered MSE from 0.950399 to 0.918376 versus frozen C48 under the common-origin panel and lowered it by 4.35% versus C48 under training-only scaling. Neighbor and global mean corrections missed the advancement threshold. Own-activity variance conditioning scored better than global activity conditioning. The [atlas figure](../02-diagnostics/copper_atlas.png) gives class and horizon effects for both aligned and control features.

## Pending results

Independent cohort and preprocessing alignment, pre-frozen sample size and analysis, comparative missing-channel experiment, and blind repeat of the candidate local and population ablations. These sections remain pending. The six reused evaluation animals, class averaging and correlated summaries bound interpretation. Provide [protocols](../EXPERIMENT_PROTOCOLS/) and [reproducibility registry](../REPRODUCIBILITY_REGISTRY.json) with eventual submission materials, subject to data permissions. Submission readiness is currently insufficient.
