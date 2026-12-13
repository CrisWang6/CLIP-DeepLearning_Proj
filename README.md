# Few-shot CLIP on Oxford-IIIT Pet

For our deep learning project we tried giving CLIP a few labeled photos of each of the 37 breeds. We kept ViT-B/32 frozen, tried Tip-Adapter and Tip-Adapter-F, then added a small gate that decides how much weight to give the photos.

Zero-shot CLIP got 87.38%. With 16 photos per breed, fixed Tip got 88.35% and Tip-F got 90.42%. Our gate got 88.37%, about the same as using a constant weight. The [full table](reference/summary.csv) has the 1-, 4- and 16-shot runs.

## Quick check

Run `python check_results.py` from this folder with Python 3.11. It checks the saved predictions without downloading anything or using a GPU. Add `--details` to see all the scores and the comparison between the two gates.

## Run it again

We used Python 3.11.9, Git and an RTX 5070 Ti. The requirements use PyTorch 2.7.1 with CUDA 12.8. In a fresh virtual environment, run

```sh
python -m pip install -r requirements.txt
python prepare.py
python run_project.py
```

Preparation downloads about 1.17 GB of images and CLIP weights. It saves the features once, so we can train again without running CLIP on every photo. Results go in `results/reproduce/`. To repeat training, pick another folder with `--out results/run2`.

- `python explain.py` prints the scores for the two cats in our report.
- `python check_results.py --data features --out results/reproduce` checks a new run.
- `python -m unittest discover -s tests` runs the small tests for scoring and masking.

The cache math is in [scoring.py](src/scoring.py), the key updates are in [experiment.py](src/experiment.py) and the gate is in [project.py](src/project.py). During gate training we hide the query's own photo. At one shot that leaves no other photo of the same breed, so we skipped the gates there.

We sampled seeds 0, 1 and 2 and used 20 extra validation images per breed. We had already seen test accuracy in an earlier Tip run, so these are exploratory results. The files under `reference/` come from the original experiment, before we packaged the scripts.

## References

[CLIP](https://proceedings.mlr.press/v139/radford21a.html) · [OpenAI code](https://github.com/openai/CLIP) · [Tip-Adapter](https://arxiv.org/abs/2207.09519) · [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/)
