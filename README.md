# HeatMatch

**Visualize and compare very dense saccade patterns from long free-viewing eye-tracking data.**

HeatMatch turns hundreds or thousands of saccades into continuous *orientation fields*: at every location it estimates saccade density, mean orientation, and how consistently the saccades agree in orientation. From these fields it draws orientation-coded heatmaps that show *where* gaze moves and *in which direction*. It also computes a similarity score for comparing saccade patterns across participants, stimuli, or conditions, without AOIs, scanpath alignment, or manual segmentation.

It was developed for 60-second viewing of paintings (empirical aesthetics, art history) and works for any static stimulus. Python implementation accompanying the paper:

<table border="0" cellspacing="0" cellpadding="0"><tr>
<td width="72%" valign="top">

<blockquote>
Xingyu Long, Jozsef Arato, Sophia Kury, Anna Miscena, and Raphael Rosenberg. 2026.<br/>
<strong>HeatMatch: Orientation-Aware Visualization and Comparison of Very Dense Saccade Patterns.</strong><br/>
<em>Proceedings of the ACM on Computer Graphics and Interactive Techniques</em> (PACMCGIT), 9(2), Article 18.<br/>
<a href="https://doi.org/10.1145/3803539">https://doi.org/10.1145/3803539</a>
</blockquote>

</td>
<td width="28%" align="center" valign="middle">
<img src="https://raw.githubusercontent.com/xysLong/HeatMatch/main/assets/logos.png" width="200" alt="CReA Lab and Vienna Cognitive Science Hub"/>
</td>
</tr></table>

---

## Overview

1. **OOI-coded heatmaps** — orientation fields visualized with researcher-defined color anchors and confidence-weighted opacity.
2. **HeatMatch similarity** — comparison based on saccade density and orientation.
3. **Cubic Bézier support** — also accepts curved composition lines (cubic Bézier curves) alongside straight saccade segments, with exact nearest-point computation via companion-matrix eigenvalue decomposition.

![HeatMatch heatmap example](https://raw.githubusercontent.com/xysLong/HeatMatch/main/assets/example_heatmaps.jpg)
<sub>Per-participant (columns 1–5) and aggregated (column 6) heatmaps for three paintings. Hue = mean saccade orientation relative to OOI; opacity = local confidence. Stimulus images: public domain via [Wikimedia Commons](https://commons.wikimedia.org) — see paper for details.</sub>

See the [paper](https://doi.org/10.1145/3803539) for methodology.

### When to use it

- **Long, dense viewing.** Scanpath comparison methods such as MultiMatch or ScanMatch align scanpaths sequence by sequence. With hundreds of saccades per trial and strongly diverging paths, they become slow and hard to interpret. HeatMatch aggregates instead of aligning, so it scales to arbitrarily dense data.
- **Orientation matters.** Fixation heatmaps and density-based metrics ignore saccade direction. HeatMatch keeps orientation, so you can ask whether gaze follows horizontal, vertical, diagonal, or symmetric structure in an image, e.g. composition lines in a painting.
- **Group, stimulus, and individual comparisons.** In the paper, the similarity score recovers the abstract vs. still-life distinction and differences in within-painting agreement. It also reveals stable individual "saccadic signatures" that hold across paintings.

It is **not** a replacement for sequence-based methods. HeatMatch is permutation-invariant (it ignores saccade order) and treats orientations as unsigned (left-to-right = right-to-left). Use it alongside MultiMatch, ScanMatch, or RQA when order or direction matters.

---

## Installation

```bash
pip install heatmatch
```

Dependencies: `numpy`, `matplotlib`, `Pillow`. For development, clone the repository and run `pip install -e .`.

---

## Quick Start

```python
import matplotlib.pyplot as plt
from heatmatch import make_reference_grid, make_orientation_field, Heatmap, compute_similarity

W, H = 2880, 2160
onset  = ...  # (J, 2) saccade start coordinates
offset = ...  # (J, 2) saccade end coordinates

pts, xx, yy = make_reference_grid(W, H, grid_resolution=200)
field = make_orientation_field(pts, onset, offset, sigma=50.0, grid_shape=yy.shape)

fig, ax = plt.subplots()
Heatmap(field, W, H).draw(ax, ooi=0.0)  # ooi=0 → horizontal, ooi=90 → vertical
plt.show()

# Compare two patterns (fields built on the same grid, e.g. two participants)
result = compute_similarity(field_a, field_b)
s = (result.s_loc + result.s_dir) / 2  # composite HeatMatch score S in [0, 1]
print(result.s_loc, result.s_dir, s)
```

A full worked example is in [`demo.ipynb`](https://github.com/xysLong/HeatMatch/blob/main/demo.ipynb). The dataset is not included — download `data_anonymized.csv` from **[osf.io/f2xhj](https://osf.io/f2xhj/)** and place it in `tests/`.

### Curves: cubic Bézier input

Since 1.1.0, `make_orientation_field` also accepts curved lines, e.g. composition lines drawn over a painting, as cubic Bézier curves. Pass them as a `(J, 8)` array via `curves=`, one curve per row, in stimulus pixel coordinates:

```
[x0, y0, cx1, cy1, cx2, cy2, x1, y1]
 └ start ┘ └ control 1 ┘ └ control 2 ┘ └ end ┘
```

```python
import numpy as np

curves = np.array([
    [ 400, 1800,  900,  600, 1900,  600, 2400, 1800],  # arch
    [ 300,  300, 1000,  300, 1900,  300, 2600,  300],  # straight (degenerate)
], dtype=float)

field = make_orientation_field(pts, curves=curves, sigma=50.0, grid_shape=yy.shape)

# Saccades and curves can also go into one field
field = make_orientation_field(pts, onset, offset, curves=curves, sigma=50.0, grid_shape=yy.shape)
```

For each reference point, the nearest point on the curve is found exactly: the degree-5 polynomial for the closest curve parameter *t* is solved via companion-matrix eigenvalues. The orientation at that point is the curve's tangent, unsigned as for saccades. Curves whose two control points both lie within 1 px of the straight line through the endpoints are detected as degenerate and routed through the faster segment path, so straight lines cost the same as saccades. The resulting field works with `Heatmap` and `compute_similarity` like any other.

---

## API

### `heatmatch.fields`

| | |
|---|---|
| `make_reference_grid(w, h, grid_resolution)` | Returns `(pts, xx, yy)`; int → square grid, `(ny, nx)` tuple → rectangular |
| `make_orientation_field(pts, onset, offset, sigma, grid_shape, curves, ...)` | Returns `OrientationField` with `omega_mean`, `R`, `rho`. Accepts saccade data (onset/offset), Bézier curves (J, 8), or both. |

### `heatmatch.heatmapping`

| | |
|---|---|
| `Heatmap(field, w, h, image=None)` | Caches colormap, opacity, and (optionally) grayscale background image |
| `Heatmap.draw(ax, ooi, opacity_density_weight, base_opacity, cmap, ...)` | Renders onto `ax` |

OOI in degrees: 0 = east, 90 = north, 180 = west, 270 = south. Unsigned, so `ooi` and `ooi ± 180` are equivalent.

### `heatmatch.matching`

| | |
|---|---|
| `compute_similarity(field_a, field_b, density_coherence_tradeoff)` | Returns `SimilarityResult(s_loc, s_dir)` |

---

## Key Parameters

| Parameter | Default | Notes |
|---|---|---|
| `sigma` | `50.0` | Gaussian bandwidth in px. Paper evaluates {50, 100, 150}. |
| `grid_resolution` | `200` | Int or `(ny, nx)`. Paper uses 200. |
| `ooi` | `0.0` | Orientation of Interest in degrees. |
| `opacity_density_weight` | `1.0` | Density vs. coherence for opacity. Recommended 0.5–1.0. |
| `base_opacity` | `0.85` | Global opacity ceiling; useful with a background image. |
| `density_coherence_tradeoff` | `0.5` | Density vs. coherence for *S*_dir. At 1.0, angular information is discarded. |

---

## Citation

```bibtex
@article{long2026heatmatch,
  author    = {Long, Xingyu and Arato, Jozsef and Kury, Sophia and Miscena, Anna and Rosenberg, Raphael},
  title     = {HeatMatch: Orientation-Aware Visualization and Comparison of Very Dense Saccade Patterns},
  journal   = {Proc. ACM Comput. Graph. Interact. Tech.},
  year      = {2026},
  volume    = {9},
  number    = {2},
  articleno = {18},
  doi       = {10.1145/3803539},
}
```
