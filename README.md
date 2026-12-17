# Les Fortiches · Challenge 1.9 · TEM image and diffraction analysis

In transmission electron microscopy (TEM), the power spectrum of a near-focus image shows few rings. To estimate the lens settings, we fitted the image intensities while allowing specimen thickness to vary. For diffraction patterns, we located the direct beam and fitted rotation and scale together to estimate the crystal’s lattice parameter.

[Set up the interactive app](#run-the-app-locally) and run `python run.py app`. Your browser opens the [92 predictions for evaluation](validation/predictions.csv) with precomputed image comparisons, a dose filter and counting-noise estimates where available. You can explore every case without installing the starter kit or simulator.

Open **Method** to jump to the two examples in Figure 1 of the project summary. Both were simulated at 1,000 electrons per pixel.

1. In **A · Lens settings**, open `ctf-031` to inspect the fitted defocus (−81.20 nm) and astigmatism (36.46 nm at 105°). Negative defocus means underfocus.
2. In **B · Diffraction**, open `diff-020` to compare the spots with the fitted silicon pattern. We estimate a cubic lattice parameter of 5.431 Å.
3. Compare **Observed** and **Predicted**. The **Residual** shows where the model underestimates or overestimates the observed intensity. Choose **Export predictions.csv** to save the complete table.

Each preview pixel averages a 2 × 2 block of display pixels, halving the width and height. We calculated the correlation and root mean square error at full resolution before converting intensities to display values. For diffraction, we compare log intensities within the fitted band. Black pixels in the residual lie outside the comparison.

## Run the app locally

Open a terminal in the folder containing `run.py`. Use Python 3.12.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python run.py app
```

In Windows PowerShell, replace the first two commands with `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`. To open the app manually, run `python run.py app --no-browser` and follow the address printed in the terminal. Press Ctrl+C to stop the server.

## What the predictions represent

**Part A · 60 micrographs.** The [lens model](src/ctf/lens.py) starts from TEM-view’s contrast transfer function estimates. We simulate gold on amorphous carbon at 200 kV and compare each image with the simulation after dividing both by their respective means. We fit the lens settings and specimen thickness together, interpolating between simulations spaced 1 nm apart from 10 to 25 nm. The app allows for image shifts and retries failed fits with a uniform or sloping background.

**Part B · 32 diffraction patterns.** We recenter each pattern on the direct beam and use the spot geometry to select a candidate material. The [registration step](src/diffraction/registration.py) fits rotation and scale against a simulated pattern. If the fit fails, we try all three materials and check how clearly the best match stands out. We assigned 10 patterns to gold (`au`), 10 to silicon (`si`) and 12 to strontium titanate (`sto`).

The [earlier predictions](validation/previous.csv) are included for comparison. The current table changes 24 lattice parameter estimates. All material assignments and lens estimates are unchanged. Only the organizers have the reference answers for the 92 cases.

## Recompute the predictions

The [TEM-view starter kit](https://github.com/Advanced-EM/TEM-view-hackathon-2026/tree/8cc3755640e0c2b881a4c56113390a2a989ed2cc/challenges/03-analysis-ground-truth) calls this task Challenge 3. We generated the comparison figures using TEM-view and the kit (© 2026 Roberto dos Reis) under the [TEM-view hackathon license](https://github.com/Advanced-EM/TEM-view-hackathon-2026/blob/8cc3755640e0c2b881a4c56113390a2a989ed2cc/LICENSE.md). This repository includes the previews and our results. The raw challenge data remain in the starter kit.

After stopping the app, run the following commands from the repository root in the same environment. The remaining examples use a POSIX shell.

```sh
git clone https://github.com/Advanced-EM/TEM-view-hackathon-2026.git data/kit
git -C data/kit checkout 8cc3755640e0c2b881a4c56113390a2a989ed2cc
task="$PWD/data/kit/challenges/03-analysis-ground-truth"
python run.py --cases "$task/data/cases.csv" --predictions validation/predictions.csv
```

This checks the case IDs and required fields. With the kit alone, the app can also check the supplied images against the saved analysis. To recompute both parts, install Node.js 22 and add the simulator. The kit patches the simulator on first use.

```sh
git clone https://github.com/Advanced-EM/TEM-view.git data/TEM-view
git -C data/TEM-view checkout 54f8bba11a448ea0872020695580ede2923d27b8
python run.py app
```

For existing checkouts, use `python run.py app --kit /path/to/kit --simulator /path/to/TEM-view`. Select **Run analysis** to generate full-resolution comparisons. The [pipeline](src/pipelines/analysis.py) works from the kit inputs and writes a new `predictions.csv` under `results/runs/analysis-*/`. Choose **Saved predictions** to return to the submitted table.

**Counting noise** estimates how much the fitted values may vary under the assumed specimen model. For diffraction, the app reports the spread in the lattice parameter among repeat fits that selected the same material. This does not measure the probability that the material is correct.

## Check the simulation results

We tested the method on separate simulations with known answers. The images and the fit share a specimen model, so these checks cannot establish accuracy on experimental data.

| Test | What we observed |
| --- | --- |
| [Dose and focus](validation/dose.csv) · 96 images | At −22 nm defocus, the mean absolute error across 48 images was 20.33 nm for TEM-view’s initial estimate and 0.005 nm after fitting image intensities. At 1 nm astigmatism, the mean absolute axis error was 0.74° at 50 electrons per pixel and 0.15° at 1,000. |
| [Defocus sign](validation/sign.csv) · 96 pairs | We paired the 96 negative-defocus images above with positive-defocus counterparts. The initial estimate gave six wrong signs, all at positive defocus and 38 nm astigmatism. Fitting both signs recovered the correct sign in all 192 images. The challenge itself specifies negative defocus. |
| [Thickness](validation/thickness.csv) · 64 images | Fixing thickness at 15 nm led to 52 rejected fits. The joint fit accepted all 64 images and gave a mean absolute thickness error of 0.011 nm. The simulated thicknesses lay on the fitting grid. |
| [Rotation](validation/rotations.csv) · 180 patterns | Reference matching alone rejected 59 patterns. Spot geometry and the earlier hybrid method each identified the correct material in all 180 patterns. This test compares the earlier methods under digital rotation. The commands below test the current joint fit separately. |

Run these checks from the repository root after stopping the server.

```sh
python run.py evidence
python -m unittest
```

## Repeat the simulation experiments

Use the pinned checkouts and the same shell as above. Each run needs a fresh output directory. The fixed model uses a 15 nm specimen. The variable model fits thickness on the same images.

```sh
export TEMVIEW_ROOT="$PWD/data/TEM-view"
export PYTHONPATH="$PWD/data/kit/kit:$task"
mkdir -p results
out=$(mktemp -d results/run.XXXXXX)
python run.py exit_wave > "$out/wave.json"
python run.py exit_wave --grid > "$out/grid.jsonl"
```

### Dose, focus and defocus sign

Continue in the same POSIX shell on Linux. The sign check uses the Linux `fork` start method. Both sets use the same seed to pair the specimen and lens settings across opposite defocus signs.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python run.py ctf_replay "$out/negative" --seed 19461 --count 96 --half-steps --study negative
python run.py ctf_replay "$out/positive" --seed 19461 --count 96 --half-steps --study positive
python run.py evaluate_ctf "$out/negative" "$out/grid.jsonl" "$out/dose.csv" --align --background
python run.py sign_check "$out/negative" "$out/positive" "$out/grid.jsonl" "$out/sign.csv"
```

The published [dose table](validation/dose.csv) joins the simulated settings and initial estimates in `$out/negative/paired.csv` with the fit results in `$out/dose.csv` by case ID.

### Thickness and rotation

```sh
python run.py ctf_replay "$out/variable" --seed 94261 --count 64 --vary-thickness
python run.py evaluate_ctf "$out/variable" "$out/wave.json" "$out/fixed.csv"
python run.py evaluate_ctf "$out/variable" "$out/grid.jsonl" "$out/fitted.csv"
python run.py tem_replay "$out/bank" --generate
python run.py rotation_benchmark "$out/bank" "$out/rotations.csv" --seed 37106
python run.py origin "$out/bank" "$out/origin.csv" --seed 19451
```

The [rotation experiment](src/benchmark/rotation_benchmark.py) compares reference matching, spot geometry and a hybrid that switches to spot geometry when the material labels disagree or reference similarity falls below 0.90. The [origin experiment](src/benchmark/origin.py) tests the effect of recentering on the joint fit. See the [paired results](validation/origin.csv). Both experiments reuse simulated templates, so they measure sensitivity within TEM-view.
