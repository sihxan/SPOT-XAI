# Paired analysis guide

[Report map](EXPERIMENTS.md) · [Source](analysis.py) · [Synthetic input](example_synthetic.csv)

## Input

Use one CSV per dataset, checkpoint, analysis sample, question condition and outcome. For the UVO two-order analysis, include both orders as paired arms. Place authorized event files under the ignored `private/` directory. The printed tables are summaries and cannot serve as event-level inputs.

```csv
panel,unit,event,cluster,arm,value
toy,nat,1,a,same_P,2
toy,nat,1,a,same_Q,0
toy,nat,1,a,cross_P,-1
toy,nat,1,a,cross_Q,1
```

This excerpt illustrates one event. Use the complete example for a runnable test.

```bash
python -B analysis.py zoom example_synthetic.csv --draws 100000 --seed 20261130
python -B analysis.py --help
```

* `panel` identifies the analysis. `event` must identify one event uniquely across the file. `cluster` is the sampling unit from the study, such as a source recording, JAAD clip or aerial sequence. Keep the same ID for repeated observations.
* `unit=nat` uses target score minus the strongest competing score, in nats. The `margin` helper takes logits and label-specific first-token ID sets, pooling distinct leading-space variants by log-sum-exp. For full-name scoring, sum the log probabilities of the answer tokens.
* `unit=c6` and `unit=generated` take 0 or 1 for the target response from candidate scoring or the parsed generated answer, respectively. The tool converts differences to percentage points. Keep these endpoints separate. Use the parsing and exclusion rules for the relevant model and task.
* Supply one value per required arm. Reject incomplete comparisons before pooling. The tool checks duplicate cells, changed cluster IDs, unknown arms, mixed endpoints, nonfinite values and missing pairs.

## Designs

Braces denote all listed alternatives. Concatenate them in the order shown. Case matters. O is original, S is background sham and T is target deletion. In a two-letter edit the event comes first. For scale codes, `41` enlarges the event alone and `14` enlarges only the designated neighbor.

| CLI design | Required arm names | Main comparison |
|---|---|---|
| `stair` | `{A,B,R}_{S,T}` | Sham minus target in each context, A−B and B−R |
| `foreign` | `R`, `X`, `Xc` | Original minus external partner, then boundary shift minus external partner |
| `joint` | `SS`, `TS`, `ST`, `TT` | I_copy and joint deletion sensitivity |
| `phase` | `{same,cross}_{11,41,14,44}` | D_phase, joint versus native and joint versus event-only |
| `paired_zoom` | `{E,J}_{O,S,T}` | Joint deletion sensitivity under joint zoom minus event-only zoom, and change on O |
| `zoom` | `{same,cross}_{P,Q}` | G, the advantage of enlarging the current patch partner |
| `selective` | `{same,cross}_{SS,TS,ST,TT}` | SAME minus CROSS interaction for the same physical neighbor P |
| `blank` | `{Q0,Q2}_{B,R}_{S,T}` | UVO blank minus real partner, averaging the two prompt orders within event |
| `exchange` | `{same,cross}_{marked,far}_{11,41,14,44}` | Change in the zoom interaction from exchanging the marked group relative to the distant group |

## Signs and uncertainty

For any arm outcome y, calculate the following within each event before averaging.

```text
tau          = S - T
I_copy       = (ST - TT) - (SS - TS)
I(placement) = y44 - y14 - y41 + y11
D_phase      = I(SAME) - I(CROSS)
G            = [(P - Q) in SAME - (P - Q) in CROSS] / 2
exchange     = I(SAME, far) - I(SAME, marked)
               I(CROSS, marked) - I(CROSS, far)
```

A positive I_copy means the event edit matters more when the partner target is removed. P and Q keep their physical identity when placement changes. For exchange, each condition starts from the receiving clip before replacement. Use all four scales for each site and direction.

The [paired reducer](experiments/bootstrap.py) draws clusters with replacement, retaining every event and every contrast in a selected cluster. It divides by the resampled event count. The JSON includes event-weighted means, percentile intervals, the seed and draw hashes. Default settings use PCG64 with 100,000 draws and seed 20261130. Reproducing a reported interval requires the same recording IDs, eligible cases, unrounded scores and statistical protocol. See the [experiment map](EXPERIMENTS.md) for the distinct uncertainty procedures used in Tables 13 and 19.
