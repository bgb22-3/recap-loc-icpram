# Recap-Loc paper-to-code mapping

| Paper component | Implementation |
|---|---|
| Pure one-channel ViT-Base/16 image encoder | src/recaploc/models/multitask_vit.py |
| Thermal image and odometry pairing | src/recaploc/data/pose_dataset.py |
| Shared feature for both tasks | One backbone call in RecapLocViT.forward feeds both heads |
| Planar pose (x,y,cos(theta),sin(theta)) | Pose head; heading output is L2-normalized |
| Retrieval descriptor | MLP projection followed by L2 normalization |
| Weighted multi-task objective | L_pose + lambda_retrieval * L_retrieval in train_multitask.py |
| Nearby positive and distant negative | Sampled from pose-labelled training images using spatial radii |
| Semi-hard triplet mining | Batch negatives filtered by spatial distance, then selected by descriptor distance |
| Kinematic outlier filtering | Constant-velocity prediction replaces a pose jump exceeding Vmax |
| Global loop candidate | Maximum cosine similarity over the full fixed reference descriptor memory |
| Drift reset | If score is greater than threshold, output the stored reference pose (gamma = 1) |

## Explicit assumptions for details omitted in the paper

The manuscript does not define the pose loss formula, retrieval-loss weight lambda, triplet margin alpha, positive/negative spatial radii, or numerical Vmax. The implementation:

- uses Smooth-L1 on planar position and the normalized (cos(theta),sin(theta)) vector;
- exposes lambda, alpha, positive radius, and negative radius as required training arguments;
- requires Vmax at inference;
- uses the manuscript’s reported 0.85 similarity threshold as the inference default.

These choices must be selected or confirmed from the experiment record before claiming a numerically exact reproduction.

## Processing order

1. Run the shared ViT and obtain APR pose and query descriptor.
2. Apply the constant-velocity filter to the APR position.
3. Search all fixed reference descriptors by cosine similarity.
4. If the best score exceeds the threshold, replace the filtered position with the reference coordinate. If the reference manifest has a heading, replace heading too.
5. Keep the filtered pose when no match passes the threshold.

The reference memory is fixed during localization. The inference program computes its descriptors once at startup from the reference images and only stores descriptors and poses for matching.
