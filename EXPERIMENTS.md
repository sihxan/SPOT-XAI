# Experiment map

[Quick start](README.md) · [Event data format and estimators](ANALYSIS.md)

This guide connects the report to the input transformations, model interventions and statistical analyses. The tables below identify which results are available only as aggregate values.

## From frames to scores

1. Use half-open integer boxes `(x0, y0, x1, y1)` on the common 1152 × 640 BDD raster. Supply aligned marked and unmarked RGB frames to [edited_views](experiments/edits.py). It returns the original O, target edit T, background edit S and the placement decision. The two-pixel box expansion, six-pixel ring, clipped boundaries, protected guide and rounded mean color follow Appendix A.
2. For a background control, search right, left, below and above the target at a gap of `max(4, ceil(width/2))` pixels, then at twice that gap. If all eight locations pass the geometry and guide checks but overlap annotated objects, the second pass excludes only people. The report records 4/92 padded and 2/71 two-frame cases under that exception. Tracked experiments require additional overlap masks.
3. Use [placements](experiments/grouping.py) to inspect the pair boundary with two events and two fixed neighboring frames, all indexed from zero within the same 31-frame source. [contexts](experiments/grouping.py) generates N2/A/B/R/X/Xc plans for the subset permitting every control. Full-clip recall uses all 95 eligible clips.
4. [zoom_clips](experiments/zoom.py) yields all eight ordered inputs, including the marked slot. Provide a blank image and a guide-drawing callback. It crops 288 × 160 pixels at 4×, rounds the origin half up, clips it to the raster and resizes bicubically. Neighbor zoom uses the matching event crop coordinates. For JAAD, the adjacent event frames share a pair in CROSS. The two outer neighbors pair with the events in SAME.
5. Score each arm using the [model-specific geometry](aggregates/table12.csv). Use [margin](analysis.py) for first-token pooling and [the parsers](experiments/labels.py) for BDD generated answers. Keep candidate scores and generated responses distinct. Q0 asks for the class at the marked time. Q1 paraphrases this instruction. Q2 reverses the choices. The outline-only control removes temporal wording.
6. Use one matched panel per analysis. The [bootstrap](experiments/bootstrap.py) jointly resamples recordings for BDD and UVO, clips for JAAD and sequences for VisDrone. Preserve study-specific exceptions below.

## Main text and appendices

| Report | Code or reported values | What to compare |
|---|---|---|
| Tables 1, 2, 11 · Figs. 1–3 | [Edits](experiments/edits.py) · [Pairing](experiments/grouping.py) | 100 BDD events branch into overlapping samples. Of 95 padded clips, 92 permit event shams. Of 69 tracked clips with 32 real frames, 68 permit paired edits. Of 72 two-frame inputs, 71 permit shams. |
| Table 3 · Fig. 4 | [Recall](aggregates/table03.csv) · [Both panels](aggregates/figure04.csv) · `stair`, `foreign` | Full-clip recall uses 95 clips. A/B/R use 92 matched edits. On 84 clips, Xc restores the original partner and moves the foreign frame to the opposite side. |
| Tables 4, 16 | [Joint edit cells](aggregates/table04_16.csv) · `joint` | Each letter names the event or partner edit in that order. The 41 fully edited cases are a subset. Table 4 subtracts unrounded margins, so 1.023 − 0.031 differs by 0.001 from the reported 0.991. |
| Table 5 | [Counts](aggregates/table05.csv) · [Residual gate](experiments/residual_gates.py) | Raw O−T on 100 BDD clips with blank context. Compare gains on both original and erased inputs. |
| Tables 6, 23 · Fig. 5 | [Eight cells](aggregates/table23.csv) · [Frame builder](experiments/zoom.py) · `phase` | BDD 95, JAAD 138, VisDrone 94. Codes 11, 41, 14 and 44 correspond to native, event-only, neighbor-only and joint zoom. Absent entries are untested. |
| Tables 7–9 | [Full and matched](aggregates/table07.csv) · [Matched counts](aggregates/table08_09.csv) · `paired_zoom` | Full-sample joint gains and four-frame sensitivity on 30 BDD and 64 JAAD clips. JAAD 27B has SAME comparisons only. |
| Table 10 | [Analysis guide](ANALYSIS.md) | Checklist combining the preceding controls. No separate inference run. |
| Table 12 | [Revisions and processor shapes](aggregates/table12.csv) | Check temporal grouping and visual row counts before applying an intervention. |
| Table 13 | [Size slopes](aggregates/table13.csv) | Aggregate results only. The held-out size study used a 20-group jackknife, one-sided class tests and Holm correction. |
| Table 14 | [Question control](aggregates/table14.csv) · `phase` | Compute the contrast separately for each wording, then subtract within event for a paired difference. |
| Tables 15, 17 | [Temporal gap](aggregates/table15.csv) · [Tracked edits](aggregates/table17.csv) | Gap slopes use 46 large targets. Each of the 69-event edits has its own control. The joint effect cannot be obtained by summing the two individual effects. |
| Table 18 | [Prompt variants](aggregates/table18.csv) · `stair` | Q0, Q1 and Q2 on the 92-clip panel. N2 uses 71 events. |
| Table 19 | [Context controls](aggregates/table19.csv) | Aggregate results only. Synthetic insertion uses a t interval over 12 drives. The two 45-pair rows retain the timestamp caveat from the paper. |
| Table 20 | [Sweep](aggregates/table20.csv) · [Layer hooks](experiments/residual_gates.py) | Post hoc analysis of 733 VisDrone targets. This sweep includes Qwen3.8-27B. InternVL2.5 used full-name scores. |
| Tables 21–22 | [Restoration](aggregates/table21.csv) · [Reader results](aggregates/table22.csv) · [ROI code](experiments/roi_reader.py) | Of 23 answers lost after erasure, 16 returned. One further answer was newly acquired. The linear reader receives a known location. |
| Table 24 · Fig. 6 | [Counts](aggregates/figure06.csv) · [Intervals](aggregates/table24.csv) · `zoom` | Enlarge four frames in each condition and compare neighbors P and Q. This 84-clip sample was selected separately from Fig. 4b. |
| Table 25 | [Selective deletion](aggregates/table25.csv) · `selective` | Edit one event frame and the same physical neighbor P on 62 clips under both groupings. |
| Table 26 | [UVO](aggregates/table26.csv) · `blank` | Average two prompt orders within each event. Keep the 53 people and 53 other objects separate. UVO spans about 1.03 s at 30 fps versus 6.2 s at 5 fps for BDD. |
| Table 27 · Fig. 7 | [Exchange](experiments/exchange.py) · [Estimates](aggregates/table27.csv) · `exchange` | Swap a marked or distant group at all four scales in both directions. The 9B adapter verifies the decoder input and holds receiver positions fixed. |
| Section 5.2 | [Aerial residual test](aggregates/aerial_residual.csv) | Both intervals exclude zero on 79 events, contrary to the prespecified prediction. Keep this result separate from VisDrone grouping on 94 events. |

## Interfaces for model experiments

- [binary_gate](experiments/residual_gates.py) is a context manager for a fresh single-example prefill. Family A gates attention before the MLP. Family B retains the MLP output while removing the direct attention residual. Specify the compatible layer list and allowed indices.
- [Exchange](experiments/exchange.py) expects a scorer with `torch`, `base`, `pack` and `generate` and a mapping from grouping names to `(frames, text, context, layout, metadata)`. The layout supplies visual token spans. Use a fresh receiver, baseline, donor and group index 0–15. Each 720-row intervention checks the untouched rows, receiver attention mask and position IDs. This adapter is specific to the 11,520-row 9B configuration.
- [ROI readouts](experiments/roi_reader.py) take feature tensors and labels. Keep training, selection and held-out recordings separate. No fitted probes or private features are included.
- [Study reductions](experiments/reductions.py) contain the neighbor, UVO and exchange calculations tested by [parity.py](parity.py). Figures 1–3 and 7 explain inputs and grouping. The [plotting script](plot.py) redraws the quantitative Figures 4–6.
