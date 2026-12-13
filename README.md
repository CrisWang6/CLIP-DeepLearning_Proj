# Few-shot CLIP on Oxford-IIIT Pet

For our deep learning project we tried giving CLIP a few labeled photos of each of the 37 breeds. We kept ViT-B/32 frozen, tried Tip-Adapter and Tip-Adapter-F, then added a small gate that decides how much weight to give the photos.

Zero-shot CLIP got 87.38%. With 16 photos per breed, fixed Tip got 88.35% and Tip-F got 90.42%. Our gate got 88.37%, about the same as using a constant weight. The [full table](reference/summary.csv) has the 1-, 4- and 16-shot runs.

## Where's the code?

If you're just looking around, start with [run_project.py](run_project.py). It's short and shows what runs in what order.

- [prepare.py](prepare.py) gets the photos and CLIP weights. [pets_split.py](src/pets_split.py) picks the photos for each split, and [extract.py](src/extract.py) saves their features.
- [project.py](src/project.py) runs the experiments. Our gate is here too. Look for `fit_gate` if you're curious how we stop a photo from matching itself.
- [scoring.py](src/scoring.py) adds up the votes for each breed. [experiment.py](src/experiment.py) is where Tip-F learns the cache keys.
- [report.py](src/report.py) turns the predictions into tables and plots.

Our saved runs are in [reference/](reference/). Your own runs go in `results/reproduce/` by default.

## Quick check

Run `python check_results.py` from this folder with Python 3.11. It checks the saved predictions without downloading anything or using a GPU. Add `--details` to see all the scores and the comparison between the two gates.

## Run it again

We used Python 3.11.9, Git and an RTX 5070 Ti. The requirements use PyTorch 2.7.1 with CUDA 12.8. In a fresh virtual environment, run

```sh
python -m pip install -r requirements.txt
python prepare.py
python run_project.py
```

Preparation downloads about 1.17 GB of images and CLIP weights. You only need to do it once. To train again, run `python run_project.py --out results/run2`.

- `python explain.py` prints the scores for the two cats in our report.
- `python check_results.py --data features --out results/reproduce` checks a new run.
- `python -m unittest discover -s tests` runs the small tests for scoring and masking.

We skipped the gate at one shot because hiding the query's own photo leaves no other photo of that breed.

We used seeds 0, 1 and 2 and set aside 20 validation photos per breed. We'd already seen test accuracy in an earlier Tip run, so these are exploratory results.

## References

[CLIP](https://proceedings.mlr.press/v139/radford21a.html) · [OpenAI code](https://github.com/openai/CLIP) · [Tip-Adapter](https://arxiv.org/abs/2207.09519) · [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/)
