# Oracle routing experiments

The realized-loss oracle selected from local, neighbor and global experts using the full H16 target at each origin/class. It selected them at fractions 0.3474, 0.3370 and 0.3156, respectively. It improved MSE by 6.72% over protected local. The corresponding leave-one-recording-out results are archived with the atlas. This oracle uses future outcomes and includes gains from selecting favorable realized noise.

The synthetic expected-risk oracle is calculated from the known conditional distribution. In S4, useful population mean signal appears at horizons 3 and 4 only. In S5 and S6 all exact mean gains are zero despite a joint proper-score gain. These are separate estimands from the outcome-aware biological oracle. [Synthetic results](../03-synthetic/SYNTHETIC_FALSIFICATION_RESULTS.md)
