# Unsent request to CAPT authors

Subject: Artifacts needed to reproduce the Copper Boundary forecasting row in CAPT Table 14

Hello,

We are preparing an independently reproducible comparison of local calcium-trace forecasting against the Copper Boundary forecasting results in Appendix E, Table 14, of CAPT v3. To align the information budget and verify the metric without depending on training a new foundation model, could you share the following for the Copper experiment?

1. The ordered session registry and the per-session train, validation and test pseudo-trial IDs, with original frame start/stop, valid lengths and unit order. A manifest and the checksum of each processed session file would suffice to start.
2. The effective launch config and the exact evaluation field/aggregation used for each of the three method columns, especially full horizon versus the first 24, trial-pooled versus session-macro, and the SD and paired-test computation. A per-session export or sample target/prediction pair would help verify the field.
3. If permitted, the incoming pretrained checkpoint URI, byte size and SHA-256, associated source commit, whether raw or EMA weights were used, and Copper-adapted embeddings or the exact held-out adaptation recipe. A safetensors export or similar numeric format would help independent verification.
4. The pretraining/session exposure manifest, code and checkpoint license terms, and recommended minimum inference runtime, precision and hardware for one Copper session.

We can begin with metadata and one approved non-confirmatory session fixture. We will label any remaining protocol differences, and distinguish an independent local metric check from reproduction of the published experiment.

Thank you.
