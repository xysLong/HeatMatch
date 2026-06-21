import numpy as np
from dataclasses import dataclass

"""
Field Computation

Computes orientation fields over a reference grid from saccade data.

- Orientation — unsigned saccade orientation ω_j ∈ [0, π).
- Point-Saccade Distance — minimal Euclidean distance from a reference point p_i
  to a saccade segment s_j.
- Gaussian Kernel — kernel K(p_i, s_j) and kernel mass m_i.
- Mean Orientation and Coherence — weighted mean orientation ω̄_i and mean
  resultant length R_i via double-angle embedding.
- Density — normalized kernel mass ρ_i.

Public API : make_reference_grid, make_orientation_field, OrientationField
Internal   : _compute_orientations, _point_to_segment_distances, _gaussian_kernel
"""


@dataclass
class OrientationField:
    """
    Precomputed orientation field over a reference grid.

    Holds the three per-point statistics returned by make_orientation_field
    together with the grid shape so that callers need not carry it separately.

    Attributes
    ----------
    omega_mean : (P,) array in [0, π), NaN where m_i = 0
    R          : (P,) array in [0, 1] — mean resultant length (coherence)
    rho        : (P,) array in [0, 1] — normalized kernel mass (density), sums to 1
    grid_shape : (ny, nx) tuple — reshape arrays with .reshape(grid_shape)
    """
    omega_mean: np.ndarray
    R:          np.ndarray
    rho:        np.ndarray
    grid_shape: tuple


def _compute_orientations(onset, offset):
    """
    Unsigned saccade orientations ω_j ∈ [0, π).

    ω_j = atan2(y_{j1} − y_{j0}; x_{j1} − x_{j0})  mod  π

    Orientations are unsigned: ω and ω+π are treated as equivalent, so that
    back-and-forth saccades along the same axis reinforce rather than cancel.

    Used internally by make_orientation_field; not part of the public API.
    """
    d = offset - onset
    return np.mod(np.arctan2(d[:, 1], d[:, 0]), np.pi)


def _point_to_segment_distances(points, onset, offset):
    """
    Minimal Euclidean distance d(p_i, s_j) from each reference point p_i to each
    saccade segment s_j = [s_{j0}, s_{j1}].

    Used internally by make_orientation_field; not part of the public API.
    """
    p  = points[:, None, :]   # (P, 1, 2)
    a  = onset[None,  :, :]   # (1, J, 2)
    b  = offset[None, :, :]   # (1, J, 2)

    ab      = b - a                                                       # (1, J, 2)
    ap      = p - a                                                       # (P, J, 2)
    ab_len2 = np.sum(ab * ab, axis=-1, keepdims=True)                     # (1, J, 1)
    ab_len2 = np.where(ab_len2 == 0.0, 1.0, ab_len2)                     # guard zero-length

    t = np.clip(np.sum(ap * ab, axis=-1, keepdims=True) / ab_len2, 0.0, 1.0)  # (P, J, 1)
    closest = a + t * ab                                                  # (P, J, 2)
    return np.linalg.norm(p - closest, axis=-1)                           # (P, J)


def _gaussian_kernel(d, sigma):
    """
    Gaussian kernel K(p_i, s_j) = exp(−½ (d / σ)²).

    Used internally by make_orientation_field; not part of the public API.
    """
    return np.exp(-0.5 * (d / sigma) ** 2)


def _is_degenerate_bezier(curves, eps=1.0):
    """
    Detect Bézier curves that are approximately straight lines.

    A curve is degenerate when both control points lie within `eps` pixels
    of the line through the two endpoints (P0→P3).
    """
    P0 = curves[:, 0:2]
    P1 = curves[:, 2:4]
    P2 = curves[:, 4:6]
    P3 = curves[:, 6:8]

    d = P3 - P0
    seg_len = np.linalg.norm(d, axis=-1)
    safe_len = np.where(seg_len > 1e-12, seg_len, 1.0)

    cross1 = np.abs((P1 - P0)[:, 0] * d[:, 1] - (P1 - P0)[:, 1] * d[:, 0])
    cross2 = np.abs((P2 - P0)[:, 0] * d[:, 1] - (P2 - P0)[:, 1] * d[:, 0])

    perp1 = cross1 / safe_len
    perp2 = cross2 / safe_len

    return ((perp1 < eps) & (perp2 < eps)) | (seg_len < 1e-12)


def _bezier_nearest_vectorized(points, curve, n_samples=100, newton_steps=3):
    """
    Vectorized nearest-point-on-Bézier for all grid points at once.

    Given a single cubic Bézier curve and P grid points, returns the distance
    and tangent orientation at the nearest point on the curve for each grid point.

    Uses batched companion-matrix eigenvalue decomposition for exact polynomial
    root-finding. The condition (B(t)-Q)·B'(t) = 0 yields a degree-5 polynomial
    whose coefficients [5..3] are constant across grid points and [2..0] vary
    with Q. All P polynomials are solved in one batched eigvals call.

    Falls back to sampling + Newton for near-degenerate curves (a ≈ 0).

    Returns
    -------
    distances    : (P,) Euclidean distance to nearest point
    orientations : (P,) unsigned tangent orientation in [0, π) radians
    """
    P0 = curve[0:2]
    P1 = curve[2:4]
    P2 = curve[4:6]
    P3 = curve[6:8]

    a = -P0 + 3 * P1 - 3 * P2 + P3
    b = 3 * P0 - 6 * P1 + 3 * P2
    cc = -3 * P0 + 3 * P1
    d = P0

    ax, ay = a
    bx, by = b
    cx_, cy_ = cc

    n_pts = len(points)
    e = d[None, :] - points                                   # (P, 2)
    ex, ey = e[:, 0], e[:, 1]

    c5 = 3.0 * (ax * ax + ay * ay)

    if abs(c5) < 1e-20:
        return _bezier_nearest_sampling(points, curve, a, b, cc, d,
                                        P0, P3, n_samples, newton_steps)

    c4 = 5.0 * (ax * bx + ay * by)
    c3 = 4.0 * (ax * cx_ + ay * cy_) + 2.0 * (bx * bx + by * by)
    c2 = 3.0 * (bx * cx_ + by * cy_) + 3.0 * (ax * ex + ay * ey)
    c1 = (cx_ * cx_ + cy_ * cy_) + 2.0 * (bx * ex + by * ey)
    c0 = cx_ * ex + cy_ * ey

    mc4 = c4 / c5
    mc3 = c3 / c5
    mc2 = c2 / c5
    mc1 = c1 / c5
    mc0 = c0 / c5

    companion = np.zeros((n_pts, 5, 5), dtype=np.float64)
    companion[:, 1, 0] = 1.0
    companion[:, 2, 1] = 1.0
    companion[:, 3, 2] = 1.0
    companion[:, 4, 3] = 1.0
    companion[:, 0, 4] = -mc0
    companion[:, 1, 4] = -mc1
    companion[:, 2, 4] = -mc2
    companion[:, 3, 4] = -mc3
    companion[:, 4, 4] = -mc4

    roots = np.linalg.eigvals(companion)                      # (P, 5) complex

    is_real = np.abs(roots.imag) < 1e-8
    t_roots = np.where(is_real, roots.real, np.nan)
    in_range = (t_roots >= -1e-10) & (t_roots <= 1.0 + 1e-10)
    t_roots = np.where(in_range, np.clip(np.real(t_roots), 0.0, 1.0), np.nan)

    t_cand = np.column_stack([t_roots,
                               np.zeros(n_pts),
                               np.ones(n_pts)])               # (P, 7)

    tc2 = t_cand * t_cand
    tc3 = tc2 * t_cand
    Bx = ax * tc3 + bx * tc2 + cx_ * t_cand + d[0]
    By = ay * tc3 + by * tc2 + cy_ * t_cand + d[1]

    dsq = (Bx - points[:, 0:1]) ** 2 + (By - points[:, 1:2]) ** 2
    dsq = np.where(np.isnan(t_cand), np.inf, dsq)

    best_idx = np.argmin(dsq, axis=1)
    row_idx = np.arange(n_pts)
    best_t = t_cand[row_idx, best_idx]

    distances = np.sqrt(dsq[row_idx, best_idx])

    tb2 = best_t * best_t
    tang_x = 3.0 * ax * tb2 + 2.0 * bx * best_t + cx_
    tang_y = 3.0 * ay * tb2 + 2.0 * by * best_t + cy_
    orientations = np.mod(np.arctan2(tang_y, tang_x), np.pi)

    tang_norm = np.sqrt(tang_x * tang_x + tang_y * tang_y)
    chord = P3 - P0
    chord_ori = float(np.mod(np.arctan2(chord[1], chord[0]), np.pi))
    orientations = np.where(tang_norm < 1e-12, chord_ori, orientations)

    return distances, orientations


def _bezier_nearest_sampling(points, curve, a, b, cc, d, P0, P3,
                              n_samples=100, newton_steps=3):
    """Fallback sampling+Newton for near-degenerate curves where a ≈ 0."""
    n_pts = len(points)
    t = np.linspace(0.0, 1.0, n_samples)

    Bt = (a * t[:, None] ** 3 + b * t[:, None] ** 2
          + cc * t[:, None] + d)

    diff = Bt[None, :, :] - points[:, None, :]
    dist_sq_all = (diff * diff).sum(axis=-1)

    best_idx = np.argmin(dist_sq_all, axis=1)
    t_best = t[best_idx]

    for _ in range(newton_steps):
        tc2 = t_best * t_best
        tc3 = tc2 * t_best
        Bt_c = a * tc3[:, None] + b * tc2[:, None] + cc * t_best[:, None] + d
        residual = Bt_c - points
        Bp = 3 * a * tc2[:, None] + 2 * b * t_best[:, None] + cc
        f = (residual * Bp).sum(axis=-1)
        Bpp = 6 * a * t_best[:, None] + 2 * b
        fp = (Bp * Bp).sum(axis=-1) + (residual * Bpp).sum(axis=-1)
        safe = np.abs(fp) > 1e-12
        t_best = np.where(safe, t_best - f / np.where(safe, fp, 1.0), t_best)
        t_best = np.clip(t_best, 0.0, 1.0)

    tb2 = t_best * t_best
    tb3 = tb2 * t_best
    nearest = a * tb3[:, None] + b * tb2[:, None] + cc * t_best[:, None] + d
    distances = np.linalg.norm(nearest - points, axis=-1)

    tangent = 3 * a * tb2[:, None] + 2 * b * t_best[:, None] + cc
    orientations = np.mod(np.arctan2(tangent[:, 1], tangent[:, 0]), np.pi)
    tang_norm = np.linalg.norm(tangent, axis=-1)
    chord = P3 - P0
    chord_ori = float(np.mod(np.arctan2(chord[1], chord[0]), np.pi))
    orientations = np.where(tang_norm < 1e-12, chord_ori, orientations)

    return distances, orientations


def make_reference_grid(w, h, grid_resolution=200):
    """
    Uniform reference grid of positions {p_i} ⊂ [1..W] × [1..H].

    Parameters
    ----------
    w, h             : stimulus width and height in pixels
    grid_resolution  : int or (ny, nx) tuple
                       Number of grid points along each axis. A single integer
                       produces a square grid; a tuple sets rows and columns
                       independently. Follows numpy's (rows, cols) = (ny, nx)
                       convention, matching the shape of the returned YY array.
                       Default: 200 (i.e. 200×200 = 40 000 points).

    Returns
    -------
    pts : (ny*nx, 2) array — flattened (x, y) positions, input to make_orientation_field
    XX  : (ny, nx) meshgrid of x-coordinates (use for reshaping field outputs)
    YY  : (ny, nx) meshgrid of y-coordinates (use for reshaping field outputs)
    """
    if isinstance(grid_resolution, int):
        ny = nx = grid_resolution
    else:
        ny, nx = grid_resolution
    xs = np.linspace(1, w, nx, dtype=np.float64)
    ys = np.linspace(1, h, ny, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys)
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    return pts, xx, yy


def make_orientation_field(points, onset=None, offset=None, sigma=50.0,
                           grid_shape=None, curves=None,
                           points_per_chunk=4096, segs_per_chunk=512,
                           n_samples=100, newton_steps=3):
    """
    Compute the orientation field (ω̄, R, ρ) over all reference points.

    Accepts saccade data (onset/offset), cubic Bézier curves, or both.
    Input type is detected automatically:

    - onset (J, 2) + offset (J, 2): straight segments (existing pipeline)
    - curves (J, 8): cubic Bézier [x0, y0, cx1, cy1, cx2, cy2, x1, y1]

    Degenerate Béziers (control points collinear with endpoints) are
    automatically routed through the faster segment path.

    For each reference point p_i, accumulates:
      sin_i = Σ_j K(p_i,s_j) · sin(2ω_j)
      cos_i = Σ_j K(p_i,s_j) · cos(2ω_j)
      m_i   = Σ_j K(p_i,s_j)

    Then derives:
      ω̄_i = ½ · (atan2(sin_i, cos_i) mod 2π) ∈ [0, π)   mean orientation
      R_i  = √(sin_i² + cos_i²) / m_i          ∈ [0, 1]  coherence (MRL)
      ρ_i  = m_i / Σ_k m_k                     ∈ [0, 1]  density

    Points with no kernel support (m_i = 0) get ω̄_i = NaN, R_i = 0, ρ_i = 0.

    Parameters
    ----------
    points           : (P, 2)  reference grid positions {p_i}
    onset            : (J, 2)  saccade starting points  {s_{j0}}, or None
    offset           : (J, 2)  saccade end points       {s_{j1}}, or None
    sigma            : float   Gaussian bandwidth σ > 0, in pixels
    grid_shape       : (ny, nx) tuple — stored on the returned OrientationField for
                       convenient reshaping; pass yy.shape from make_reference_grid
    curves           : (J, 8) array of cubic Bézier curves, or None
    points_per_chunk : int     chunk size over grid points (memory/speed trade-off)
    segs_per_chunk   : int     chunk size over saccades   (memory/speed trade-off)
    n_samples        : int     t-samples for Bézier nearest-point search
    newton_steps     : int     Newton refinement iterations for Bézier

    Returns
    -------
    OrientationField with omega_mean, R, rho (each (P,)) and grid_shape
    """
    n_pts = points.shape[0]

    sin_acc  = np.zeros(n_pts, dtype=np.float64)
    cos_acc  = np.zeros(n_pts, dtype=np.float64)
    mass_acc = np.zeros(n_pts, dtype=np.float64)

    # ── Segment path (saccades + degenerate Béziers) ─────────────────────
    seg_onset  = None
    seg_offset = None

    if onset is not None and offset is not None:
        seg_onset  = np.asarray(onset,  dtype=np.float64)
        seg_offset = np.asarray(offset, dtype=np.float64)

    true_curves = None
    if curves is not None:
        curves = np.asarray(curves, dtype=np.float64)
        degen_mask = _is_degenerate_bezier(curves)

        if degen_mask.any():
            degen = curves[degen_mask]
            d_on  = degen[:, 0:2]
            d_off = degen[:, 6:8]
            if seg_onset is not None:
                seg_onset  = np.concatenate([seg_onset, d_on])
                seg_offset = np.concatenate([seg_offset, d_off])
            else:
                seg_onset  = d_on
                seg_offset = d_off

        if (~degen_mask).any():
            true_curves = curves[~degen_mask]

    if seg_onset is not None:
        n_sac = seg_onset.shape[0]
        omega = _compute_orientations(seg_onset, seg_offset)
        sin2 = np.sin(2.0 * omega)
        cos2 = np.cos(2.0 * omega)

        for p0 in range(0, n_pts, points_per_chunk):
            p1    = min(n_pts, p0 + points_per_chunk)
            p_blk = points[p0:p1]

            sin_blk  = np.zeros(p1 - p0, dtype=np.float64)
            cos_blk  = np.zeros(p1 - p0, dtype=np.float64)
            mass_blk = np.zeros(p1 - p0, dtype=np.float64)

            for s0 in range(0, n_sac, segs_per_chunk):
                s1    = min(n_sac, s0 + segs_per_chunk)
                d_blk = _point_to_segment_distances(p_blk, seg_onset[s0:s1], seg_offset[s0:s1])
                k_blk = _gaussian_kernel(d_blk, sigma)

                mass_blk += k_blk.sum(axis=1)
                sin_blk  += k_blk @ sin2[s0:s1]
                cos_blk  += k_blk @ cos2[s0:s1]

            sin_acc[p0:p1]  += sin_blk
            cos_acc[p0:p1]  += cos_blk
            mass_acc[p0:p1] += mass_blk

    # ── Bézier path (true curves only) ───────────────────────────────────
    if true_curves is not None:
        for p0 in range(0, n_pts, points_per_chunk):
            p1    = min(n_pts, p0 + points_per_chunk)
            p_blk = points[p0:p1]

            for j in range(len(true_curves)):
                dists, oris = _bezier_nearest_vectorized(
                    p_blk, true_curves[j], n_samples=n_samples,
                    newton_steps=newton_steps)
                k = _gaussian_kernel(dists, sigma)

                sin_acc[p0:p1] += k * np.sin(2.0 * oris)
                cos_acc[p0:p1] += k * np.cos(2.0 * oris)
                mass_acc[p0:p1] += k

    # ── Derive orientation field ─────────────────────────────────────────
    omega_mean = 0.5 * np.mod(np.arctan2(sin_acc, cos_acc), 2.0 * np.pi)
    omega_mean = np.where(mass_acc > 0.0, omega_mean, np.nan)

    R = np.where(mass_acc > 0.0, np.sqrt(sin_acc**2 + cos_acc**2) / mass_acc, 0.0)

    total_mass = mass_acc.sum()
    rho = mass_acc / total_mass if total_mass > 0 else np.zeros_like(mass_acc)

    return OrientationField(omega_mean=omega_mean, R=R, rho=rho, grid_shape=grid_shape)
