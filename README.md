# Can VideoLLMs See Small Objects?
**A Sham- and Partner-Controlled Deletion Audit**<br>
AI3008 Explainable AI · Final Project · Team 7

A video model can keep answering “pedestrian” after a person is erased from the queried frames. One reason is that the same person may still appear in the neighboring frame encoded with the query. We measure how answers and class margins change when we edit those two views separately.

[Experiment map](EXPERIMENTS.md) · [Analysis guide](ANALYSIS.md) · [Results](aggregates/) · [Methods](experiments/)

## How frame grouping changes the effect of zoom

[Table 23](aggregates/table23.csv) gives the following pedestrian counts for Qwen3.5-9B on the same 95 BDD clips. The 31 real frames keep their order. Moving a blank from one end of the clip to the other changes the pair boundaries.

| Grouping | Native | Event only | Neighbor only | Joint |
|---|---:|---:|---:|---:|
| SAME | 49 | 20 | 32 | 80 |
| CROSS | 48 | 35 | 50 | 44 |

Joint zoom adds 31 correct answers over native scale in SAME, or **32.6 percentage points**. The grouping contrast in Eq. 2 asks how the two zooms interact. It is **73.7 percentage points**, calculated as 100 × [(80 − 32 − 20 + 49) − (44 − 50 − 35 + 48)] / 95.

Only 30 BDD clips allowed the matched four-frame deletion comparison under both zoom choices. [Table 9](aggregates/table08_09.csv) illustrates the difference between recognition and deletion sensitivity on 64 JAAD clips. Qwen3.5-27B gained seven correct answers with joint zoom while the gap between background and person edits fell from 18 to four answers.

## Run the analysis checks

Run these commands from the repository root with Python 3.11. The checks run on CPU and use the included aggregate tables and synthetic examples.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B verify.py
python -B -m unittest -v
python -B parity.py
python -B analysis.py zoom example_synthetic.csv
```

- [verify.py](verify.py) checks the [method file hashes](source_index.csv), processor geometry, denominators and selected table arithmetic. It recomputes all 19 grouping contrasts on recall from the eight counts in Table 23. For Table 27 it checks the denominators.
- [Tests](test_inputs.py) cover the frame order, the two choices of neighbor, protected edits, crop geometry and generated-label parsing. [Analysis tests](test_analysis.py) check units, signs and pairing.
- [parity.py](parity.py) checks four contrast formulas against the study calculations on 400 synthetic inputs. The [example CSV](example_synthetic.csv) contains three synthetic events from two recording clusters. The expected partner advantage is 1.0 nat.

### Redraw Figures 4–6

```bash
python -m pip install -r requirements-plot.txt
python plot.py plots
```

This creates `plots/figure04.png`, `plots/figure05.png` and `plots/figure06.png`. Figure 4 displays the point estimates from the report. The original graph also shows intervals whose endpoints were not tabulated for every bar. Figure 5 uses the printed intervals. Figure 6 counts generated answers.

## Data and reproducibility

The [experiment map](EXPERIMENTS.md) links each table and figure to the relevant code or aggregate data. The tables include confidence intervals from the report. Recomputing these intervals requires paired event scores and recording identifiers, as described in the [analysis guide](ANALYSIS.md).

The ROI reader, attention hooks and visual token exchange require PyTorch and compatible features or model objects. Full inference also requires authorized videos, annotations, eligibility records, the guide renderer, model processors and checkpoints. This repository excludes source videos and individual predictions.

For UVO, cite UVO and Kinetics and follow the original YouTube terms. We do not redistribute frames, crops, thumbnails or overlays.
