# CLIP with a few labeled pet photos

We tested whether a few labeled examples help CLIP tell 37 pet breeds apart. We reproduced Tip-Adapter and Tip-Adapter-F and added a small gate that chooses a cache weight for each query. Our control learns a single weight. The two gates disagreed on just 101 of 11,007 image–seed pairs at 16 shots.

## Check the submitted results offline

From this directory, run the following command with Python 3.11. It uses only the standard library.

```sh
python check_results.py
```

The script checks the splits, nested support sets, validation selections, test IDs and labels. It recomputes accuracies from 40 sets of 3,669 predictions, then checks the reported sample standard deviations. It also prints the gate disagreements and the net changes from Tip to Tip-F for each seed.

| Test accuracy (%) | 1 shot | 4 shots | 16 shots |
| --- | ---: | ---: | ---: |
| Zero-shot CLIP | 87.38 | 87.38 | 87.38 |
| Linear probe | 43.94 ± 1.80 | 64.49 ± 2.18 | 80.13 ± 1.14 |
| Tip-Adapter | 87.44 ± 1.04 | 87.03 ± 1.14 | 88.35 ± 0.95 |
| Tip-Adapter-F | 87.86 ± 0.53 | 89.54 ± 0.44 | 90.42 ± 0.51 |
| Constant gate | n/a | 87.63 ± 0.55 | 88.39 ± 1.11 |
| Dynamic gate | n/a | 87.89 ± 0.23 | 88.37 ± 0.93 |

The [per-run scores](reference/results.csv), [summary](reference/summary.csv) and [16-shot prediction changes](reference/prediction_changes.csv) come from the original experiment. Each seed folder contains the predictions and the relevant training or search logs. The hashes in [the original config](reference/config.json) identify the original training script and feature manifest before packaging. The portable version uses relative paths and rebuilds the features. New runs write their own hashes.

## Repeat the experiment

We used Python 3.11.9, Git, PyTorch 2.7.1 with CUDA 12.8, torchvision 0.22.1 and an RTX 5070 Ti. Start in the repository root. Create and activate a virtual environment with Python 3.11. The requirements target a CUDA system.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python prepare.py
python run_project.py
python check_results.py --data features --out results/reproduce
```

1. `prepare.py` downloads the [dataset archive](https://s3.amazonaws.com/fast-ai-imageclas/oxford-iiit-pet.tgz) and OpenAI ViT-B/32 weights (about 1.17 GB total), verifies their SHA-256 values and builds normalized features. You can also put verified files at `data/oxford-iiit-pet.tgz` and `data/ViT-B-32.pt`. This step runs once. Try `--workers 0 --batch-size 32` if resources are limited.
2. `run_project.py` fits all methods, reloads the 39 selected models, checks validation accuracy and evaluates the test set. It saves CSVs, plots, and models under `results/reproduce`. Use `--out results/another_run` for a fresh run. The offline checker takes the same output path.
3. Use `python run_project.py --evaluate-only` to evaluate existing local checkpoints. Use `python explain.py` to print the component scores for the two photos in the report, or `python predict.py data/oxford-iiit-pet/images/Birman_35.jpg` for top-three breeds. These commands assume the default output folder.

For a CPU run, install matching CPU builds of torch and torchvision in place of the CUDA pins, install the remaining dependencies and pass `--device cpu` to preparation, training and prediction. Full CPU training was not tested. Precision, package versions and hardware can affect a close decision.

## Where to look in the code

- [Splits](src/pets_split.py) and [features](src/extract.py) use 20 validation photos per breed, a fixed split seed of 42 and support seeds 0, 1 and 2. A shot counts an original photo. The ten crops from that photo share an ID.
- [Scoring](src/scoring.py) adds the text logits to the weighted cache scores. [Training](src/experiment.py) fits the cache keys and searches the [validation grid](configs/pets_vitb32_extended.json).
- [The main experiment](src/project.py) includes the probe and both gates. Gate training masks self-matches by image ID. This leaves no positive key at one shot. Validation and test use the full cache.
- [Reporting](src/report.py) creates accuracy plots and compares paired predictions. The example figure uses zero-shot as the baseline. The prediction-change CSV uses fixed Tip-Adapter.

We saw the test set in an earlier Tip run. This comparison is exploratory and uses one dataset, a custom split, one prompt and three seeds. The 740 validation labels are additional to the support budget.

## Sources

- [Radford et al., CLIP](https://proceedings.mlr.press/v139/radford21a.html) and [OpenAI's implementation](https://github.com/openai/CLIP/tree/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6)
- [Zhang et al., Tip-Adapter](https://arxiv.org/abs/2207.09519)
- [Parkhi et al., Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/)

The code archive contains split IDs, labels and experiment outputs. It excludes raw photos, third-party weights and local checkpoints.
