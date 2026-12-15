# Recap-Loc

Code for the method described in “Recap-Loc: Recollective-Capture ViT for Drift-Free TIR Loop Closure.”

## Method

One shared, one-channel ViT produces a global image feature. Two heads use that feature:

- The pose head predicts planar position and a normalized heading vector [cos(theta), sin(theta)].
- The retrieval head produces an L2-normalized place descriptor.

Training jointly minimizes the pose loss plus a weighted, spatially constrained semi-hard triplet loss. At localization time, the system predicts pose and descriptor, applies a constant-velocity kinematic filter, retrieves the globally most similar stored descriptor, and hard-replaces the filtered pose when cosine similarity exceeds the validation threshold.

## Code layout

- src/recaploc/models/multitask_vit.py — shared ViT backbone and pose/retrieval heads.
- src/recaploc/data/pose_dataset.py — image/odometry pairing and spatial triplet source data.
- src/recaploc/training/train_multitask.py — joint pose and retrieval training.
- src/recaploc/inference.py — APR, kinematic filtering, global retrieval, and hard loop correction.
- docs/METHOD.md — paper-to-code details and parameters the manuscript leaves unspecified.

## Install

Use Python 3.10 or newer. Install a PyTorch build appropriate for your CUDA setup, then install this package:

    python -m pip install -e .

The model initializes from the ImageNet-pretrained ViT through timm. These pretrained weights are fetched at runtime and are not stored in this repository.

## Data

The training data root must contain sequence image folders and synchronized odometry files, for example:

    data/STherO_valley/
      frames1_left/
      frames1_right/
      frames3_left/
      synced_odometry1.txt
      synced_odometry3.txt

Odometry files need tab-separated frame_file, x, y, and either theta (degrees) or cos/sin columns. Training triplets are sampled from pose-labelled training frames: positives are spatially nearby and negatives are spatially distant. No image dataset, manifest, checkpoint, or learned weight is included.

## Joint training

The manuscript specifies ViT-Base/16, ImageNet initialization, Adam with learning rate 1e-4, batch size 32, 100 epochs, and a loop similarity threshold of 0.85. Its text does not report the retrieval-loss weight, triplet margin, spatial positive/negative radii, or kinematic displacement threshold. Supply the spatial/triplet settings explicitly; select them on validation data and record them with the run.

Example command (replace the angle-bracket values with the settings used for the paper; the manuscript does not report them):

    python -m recaploc.training.train_multitask --data_root data/STherO_valley --train_seqs 1 --val_seq 3 --positive_radius <positive_radius_m> --negative_radius <negative_radius_m> --lambda_retrieval <lambda> --margin <alpha> --out_dir outputs/recaploc

The best validation checkpoint is saved as outputs/recaploc/best_checkpoint.pth. The .gitignore excludes it and all other checkpoint and generated-result files.

## Localization and loop correction

Prepare two CSV manifests. The reference manifest must contain image path, x, y, and optionally theta in radians. The query manifest must contain image path and may contain time_s. Relative image paths are resolved from the manifest directory. The reference traversal supplies the fixed descriptor/pose memory; query rows are processed in order.

    python -m recaploc.inference --checkpoint outputs/recaploc/best_checkpoint.pth --reference_manifest data/reference.csv --query_manifest data/query.csv --v_max <Vmax_position_units_per_step> --similarity_threshold 0.85 --output_csv outputs/localization.csv

If query timestamps are absent, --dt is used for the constant-velocity prediction. Vmax is interpreted literally as a maximum per-step displacement, matching the manuscript's filter equation. The kinematic filter runs before retrieval correction. A match is accepted only when the global maximum cosine similarity is strictly greater than the threshold.

## Reproduction scope

The code now implements the paper’s shared-backbone multi-task architecture, joint pose/retrieval objective, global descriptor match, constant-velocity outlier filter, and hard pose replacement. Several numeric values and the exact pose-loss definition are not specified in the manuscript; see docs/METHOD.md. The current implementation uses Smooth-L1 for position and heading-vector supervision and exposes unspecified retrieval and spatial parameters as command-line options.

No license file is included. Choose a license before making the repository public.
