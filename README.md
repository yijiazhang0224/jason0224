# TVES research data and analysis archive

Author: Yijia Zhang
Article: Adaptive Visual Token Pruning with Task-Conditioned Feature Agreement
Release date: 2026-12-09

## Download

[Research data v1.0.0](https://github.com/yijiazhang0224/jason0224/releases/tag/v1.0.0) contains TVES_Research_Data_v1.zip (19.5 MB). Extract the archive in this repository directory. The top-level analysis scripts use the extracted TVES_Research_Data directory. Alternatively, run the archived scripts inside that extracted directory as described below.

## Contents
Recorded per-question outputs for 13 accuracy studies, repeated ScienceQA and MMBench timing, stopping traces, controlled-training traces, frozen evaluation IDs, protocols, analysis tables and publication figures. No new inference or training was run to build this archive. Locally identifying path prefixes were replaced with ${WORKSPACE} and ${USER_HOME}; numerical records and predictions were retained.

## Recompute from the recorded outputs
From the extracted TVES_Research_Data directory, use Python 3.12 with numpy, scipy and matplotlib:
    python work/summarize_tves_completion.py
    python work/plot_tves_completion.py
The statistical script uses 10,000 bootstrap samples and 50,000 label swaps and can take substantial CPU time. These commands recompute analyses, not model inference. Existing analysis files give the archived values before recomputation.

## Inference and training provenance
The code_snapshots directory preserves execution versions and the subsequently corrected factorial-training conditioner in separately named folders. It is an archival code snapshot, not a self-contained pretrained-model distribution. Re-running inference requires the stated LLaVA/DivPrune dependencies, benchmark data, adapted checkpoints and original directory/cache layout. The included environment requirements and checkpoint fingerprints document those conditions. Model weights and adapted weight files are not distributed in this data record.

## Data sources and rights
Obtain the original images and questions from ScienceQA (https://github.com/lupantech/ScienceQA), MMBench (https://github.com/open-compass/MMBench), POPE (https://github.com/RUCAIBox/POPE) and MMMU (https://huggingface.co/datasets/MMMU/MMMU) under their own terms. This release contains derived experimental records, IDs and image hashes; it does not redistribute benchmark images, dataset question corpora or backbone weights. The evaluation includes previously exposed subsets and filtered locally unexposed subsets; these labels describe documented local use, not a guarantee about pretraining exposure.

Original experimental records and figures are offered under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Third-party code retains its original notices and license. The modified LLaVA code is covered by the accompanying Apache 2.0 text; other source dependencies must be obtained from their respective projects. Generative AI assisted with code, experimental workflows, analyses and figure preparation as disclosed in the manuscript.

## Verification
SHA256_MANIFEST.json records each exported file hash, original-source hash and JSONL row count. Local path sanitization means exported source hashes can differ from the originals. The scientific values are not adjusted. This GitHub release is versioned; no DOI has been registered.
