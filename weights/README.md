# Saved model weights

These are the available checkpoints for running models from this repository. The files retain the bytes produced by the original training runs. Use the SHA-256 values in the [manifest](manifest.json) to identify them.

| Weights | Where they came from |
| --- | --- |
| [Joint pilot, seed 42](joint-pilot/best.pt) | Learned-gate model for intention, object selection and receiving hand. Use this file with the new inference code. |
| [Fixed +1 s, seeds 42–44](thesis-fixed-1s/) | All three selected final corrected thesis checkpoints. |
| [Terminal pose, seeds 42–44](thesis-terminal/) | All three selected final corrected terminal checkpoints. |
| [Mixed-data adaptation, seeds 42–44](thesis-mixed-adaptation/) | Thesis models fine-tuned on a mix of original and marker-free recordings. |
| [Adaptation source, seed 42](thesis-adaptation-source/seed42.pt) | Pretrained model used to initialize the seed-42 adaptation run. |
| [Earlier live demo, seed 43](thesis-live-demo/) and [prototype demo, seed 44](thesis-early-demo/) | Older +1 s wrist models with checkpoints selected for intention and pose. |

From the repository root, after installing the base requirements, run the following check. It loads the weights into the corresponding model, checks the hashes and runs one forward pass with synthetic inputs.

```bash
python -m hrc.verify_weights
```

For the joint pilot, set `MODEL=weights/joint-pilot/best.pt` and follow the [replay guide](../REPRODUCTION.md#weights-and-demonstration). For the thesis models, use the [original model code and training recipes](../legacy/README.md). Their saved normalizers list the feature order, means and standard deviations for inference.

All six primary thesis checkpoints match their expected SHA-256 values. Their feature columns, training means and standard deviations agree, so the manifest points all six to one [normalizer](thesis-terminal/seed44.normalizer.json). The earlier +1 s demos came from separate runs. Use [the legacy evaluator](../legacy/README.md#replay-a-selected-thesis-checkpoint) with the corresponding recipe.

The seven new benchmark variants have their own configurations and produce fresh checkpoints when trained. For the camera demo, get CLIP and YOLO from the sources listed in the [vision setup](../REPRODUCTION.md#weights-and-demonstration).
