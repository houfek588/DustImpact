# -*- coding: utf-8 -*-
"""
Surface analysis, ray-tracing, impact intersection, and surface normal calculations.
Supports both PyVista surface mesh ray tracing and discrete 3D voxel grid ray marching.
"""

from typing import Tuple, Optional, Sequence, Any
import numpy as np


def interpolate_field_3d(
    x: float, y: float, z: float,
    field_x: np.ndarray, field_y: np.ndarray, field_z: np.ndarray,
    x_grid: np.ndarray, y_grid: np.ndarray, z_grid: np.ndarray,
    dx: float, dy: float, dz: float
) -> Tuple[float, float, float]:
    """
    Trilinear interpolation of a 3D vector field at arbitrary spatial coordinates (x, y, z).

    Parameters
    ----------
    x, y, z : float
        Query position coordinates.
    field_x, field_y, field_z : np.ndarray
        3D arrays of vector components.
    x_grid, y_grid, z_grid : np.ndarray
        1D coordinate axes arrays.
    dx, dy, dz : float
        Grid cell spacing.

    Returns
    -------
    Tuple[float, float, float]
        Interpolated vector components (vx, vy, vz).
    """
    Nx, Ny, Nz = field_x.shape

    idx_x = (x - x_grid[0]) / dx
    idx_y = (y - y_grid[0]) / dy
    idx_z = (z - z_grid[0]) / dz

    i0 = int(np.floor(idx_x))
    i1 = i0 + 1
    j0 = int(np.floor(idx_y))
    j1 = j0 + 1
    k0 = int(np.floor(idx_z))
    k1 = k0 + 1

    i0 = max(0, min(Nx - 1, i0))
    i1 = max(0, min(Nx - 1, i1))
    j0 = max(0, min(Ny - 1, j0))
    j1 = max(0, min(Ny - 1, j1))
    k0 = max(0, min(Nz - 1, k0))
    k1 = max(0, min(Nz - 1, k1))

    tx = max(0.0, min(1.0, idx_x - i0))
    ty = max(0.0, min(1.0, idx_y - j0))
    tz = max(0.0, min(1.0, idx_z - k0))

    def interp_comp(f: np.ndarray) -> float:
        c000 = f[i0, j0, k0]
        c100 = f[i1, j0, k0]
        c010 = f[i0, j1, k0]
        c110 = f[i1, j1, k0]
        c001 = f[i0, j0, k1]
        c101 = f[i1, j0, k1]
        c011 = f[i0, j1, k1]
        c111 = f[i1, j1, k1]

        c00 = c000 * (1.0 - tx) + c100 * tx
        c10 = c010 * (1.0 - tx) + c110 * tx
        c01 = c001 * (1.0 - tx) + c101 * tx
        c11 = c011 * (1.0 - tx) + c111 * tx

        c0 = c00 * (1.0 - ty) + c10 * ty
        c1 = c01 * (1.0 - ty) + c11 * ty

        return float(c0 * (1.0 - tz) + c1 * tz)

    return interp_comp(field_x), interp_comp(field_y), interp_comp(field_z)


def ray_trace_mesh(
    mesh: Any,
    p_start: np.ndarray,
    dir_u: np.ndarray,
    max_dist: float = 100.0
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Traces a ray against a PyVista/VTK polygonal mesh surface.

    Parameters
    ----------
    mesh : pyvista.PolyData or pyvista.DataSet
        Polygonal surface mesh of the spacecraft.
    p_start : np.ndarray
        Starting point of the ray [x, y, z].
    dir_u : np.ndarray
        Normalized ray direction vector.
    max_dist : float
        Maximum ray propagation distance.

    Returns
    -------
    Tuple[Optional[np.ndarray], Optional[np.ndarray]]
        (intersection_point, outward_surface_normal) or (None, None) if no intersection found.
    """
    if mesh is None or not hasattr(mesh, 'ray_trace'):
        return None, None

    try:
        p_target = p_start + max_dist * dir_u
        points, ind_faces = mesh.ray_trace(p_start, p_target)
        if len(points) > 0:
            intersection_pt = np.array(points[0], dtype=float)
            normal_vec = None
            try:
                norm = mesh.face_normals[ind_faces[0]]
                n_len = np.linalg.norm(norm)
                if n_len > 1e-9:
                    normal_vec = np.array(norm / n_len, dtype=float)
            except Exception:
                pass
            return intersection_pt, normal_vec
    except Exception:
        pass

    return None, None


def ray_march_voxel_grid(
    p_start: np.ndarray,
    dir_u: np.ndarray,
    mask_3d: np.ndarray,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    z_grid: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    max_dist: float = 20.0
) -> Optional[np.ndarray]:
    """
    Marching ray through a 3D boolean voxel grid to find the first cell intersection.

    Parameters
    ----------
    p_start : np.ndarray
        Starting point [x, y, z].
    dir_u : np.ndarray
        Unit direction vector.
    mask_3d : np.ndarray
        3D boolean array where True is solid boundary.
    x_grid, y_grid, z_grid : np.ndarray
        Grid node coordinates.
    dx, dy, dz : float
        Cell spacing.
    max_dist : float
        Maximum ray search distance.

    Returns
    -------
    Optional[np.ndarray]
        Intersection coordinate [x, y, z] or None.
    """
    step_size = 0.25 * min(dx, dy, dz)
    steps = int(max_dist / step_size)
    Nx, Ny, Nz = mask_3d.shape

    for step in range(steps):
        curr_pos = p_start + step * step_size * dir_u
        i = int(round((curr_pos[0] - x_grid[0]) / dx))
        j = int(round((curr_pos[1] - y_grid[0]) / dy))
        k = int(round((curr_pos[2] - z_grid[0]) / dz))

        if 0 <= i < Nx and 0 <= j < Ny and 0 <= k < Nz:
            if mask_3d[i, j, k]:
                return curr_pos

    return None


def compute_surface_normal_from_potential(
    pos: np.ndarray,
    V_field: np.ndarray,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    z_grid: np.ndarray,
    dx: float,
    dy: float,
    dz: float
) -> np.ndarray:
    """
    Computes outward surface normal at given position from negative potential gradient (-grad(V)).

    Parameters
    ----------
    pos : np.ndarray
        [x, y, z] position on or near surface.
    V_field : np.ndarray
        3D potential or weighting field.
    x_grid, y_grid, z_grid : np.ndarray
        Grid coordinates.
    dx, dy, dz : float
        Grid steps.

    Returns
    -------
    np.ndarray
        Normalized unit normal vector [nx, ny, nz].
    """
    Ex, Ey, Ez = np.gradient(-V_field, dx, dy, dz)
    gx, gy, gz = interpolate_field_3d(pos[0], pos[1], pos[2], Ex, Ey, Ez, x_grid, y_grid, z_grid, dx, dy, dz)
    normal = np.array([gx, gy, gz], dtype=float)
    norm_n = np.linalg.norm(normal)
    if norm_n > 1e-6:
        return normal / norm_n

    # Radial fallback
    norm_p = np.linalg.norm(pos)
    if norm_p > 1e-6:
        return pos / norm_p

    return np.array([-0.7071, 0.7071, 0.0])


def intersect_ray_sphere(
    p_start: np.ndarray,
    dir_u: np.ndarray,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    radius: float = 1.0
) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """
    Exact analytical intersection of ray P(t) = P0 + t * dir_u (t > 0) with a sphere.

    Returns
    -------
    Optional[Tuple[np.ndarray, np.ndarray, float]]
        (hit_point, outward_normal, distance_t) or None if no hit.
    """
    c = np.array(center, dtype=float)
    m = p_start - c
    b = float(np.dot(m, dir_u))
    c_val = float(np.dot(m, m) - radius ** 2)
    disc = b ** 2 - c_val

    if disc < 0.0:
        return None

    sqrt_disc = np.sqrt(disc)
    t1 = -b - sqrt_disc
    t2 = -b + sqrt_disc

    t = None
    if t1 > 1e-9:
        t = t1
    elif t2 > 1e-9:
        t = t2

    if t is None:
        return None

    hit_pt = p_start + t * dir_u
    normal = (hit_pt - c) / radius
    n_len = np.linalg.norm(normal)
    if n_len > 1e-9:
        normal = normal / n_len
    return hit_pt, normal, t


def intersect_ray_box(
    p_start: np.ndarray,
    dir_u: np.ndarray,
    min_bounds: Sequence[float],
    max_bounds: Sequence[float]
) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """
    Exact analytical intersection of ray with an axis-aligned bounding box (Kay-Kajiya slab method).
    """
    b_min = np.array(min_bounds, dtype=float)
    b_max = np.array(max_bounds, dtype=float)

    t_enter = -1e30
    t_exit = 1e30
    normal_enter = np.zeros(3)

    for i in range(3):
        if abs(dir_u[i]) < 1e-12:
            if p_start[i] < b_min[i] or p_start[i] > b_max[i]:
                return None
        else:
            t1 = (b_min[i] - p_start[i]) / dir_u[i]
            t2 = (b_max[i] - p_start[i]) / dir_u[i]
            norm1 = np.zeros(3)
            norm1[i] = -1.0
            norm2 = np.zeros(3)
            norm2[i] = 1.0

            if t1 > t2:
                t1, t2 = t2, t1
                norm1, norm2 = norm2, norm1

            if t1 > t_enter:
                t_enter = t1
                normal_enter = norm1

            if t2 < t_exit:
                t_exit = t2

            if t_enter > t_exit or t_exit < 1e-9:
                return None

    t = t_enter if t_enter > 1e-9 else t_exit
    if t < 1e-9:
        return None

    hit_pt = p_start + t * dir_u
    return hit_pt, normal_enter, t


def intersect_ray_cylinder(
    p_start: np.ndarray,
    dir_u: np.ndarray,
    p1: Sequence[float],
    p2: Sequence[float],
    radius: float
) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """
    Exact analytical intersection of ray with a finite cylinder between p1 and p2.
    """
    p1 = np.array(p1, dtype=float)
    p2 = np.array(p2, dtype=float)
    axis = p2 - p1
    axis_len = np.linalg.norm(axis)
    if axis_len < 1e-9:
        return intersect_ray_sphere(p_start, dir_u, center=p1, radius=radius)

    a_hat = axis / axis_len
    r_sq = radius ** 2

    # Infinite cylinder intersection
    m = p_start - p1
    d_proj = dir_u - np.dot(dir_u, a_hat) * a_hat
    m_proj = m - np.dot(m, a_hat) * a_hat

    A = float(np.dot(d_proj, d_proj))
    B = 2.0 * float(np.dot(d_proj, m_proj))
    C = float(np.dot(m_proj, m_proj) - r_sq)

    candidates = []

    if A > 1e-12:
        disc = B ** 2 - 4.0 * A * C
        if disc >= 0.0:
            sqrt_disc = np.sqrt(disc)
            for t_cand in [(-B - sqrt_disc) / (2.0 * A), (-B + sqrt_disc) / (2.0 * A)]:
                if t_cand > 1e-9:
                    hit_pt = p_start + t_cand * dir_u
                    h = float(np.dot(hit_pt - p1, a_hat))
                    if 0.0 <= h <= axis_len:
                        axis_pt = p1 + h * a_hat
                        norm = (hit_pt - axis_pt) / radius
                        norm /= np.linalg.norm(norm)
                        candidates.append((hit_pt, norm, t_cand))

    # Caps (disks at p1 and p2)
    for cap_pt, cap_norm in [(p1, -a_hat), (p2, a_hat)]:
        denom = float(np.dot(dir_u, cap_norm))
        if abs(denom) > 1e-12:
            t_cap = float(np.dot(cap_pt - p_start, cap_norm)) / denom
            if t_cap > 1e-9:
                hit_pt = p_start + t_cap * dir_u
                if np.linalg.norm(hit_pt - cap_pt) <= radius:
                    candidates.append((hit_pt, cap_norm, t_cap))

    if not candidates:
        return None

    candidates.sort(key=lambda c: c[2])
    return candidates[0]


def intersect_ray_analytical_spacecraft(
    p_start: np.ndarray,
    dir_u: np.ndarray,
    sc_part: Any
) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """
    Computes exact analytical intersection of ray with an analytical spacecraft (primitive or composite).
    """
    sc_type = getattr(sc_part, 'type', 'sphere').lower()

    if sc_type == 'composite':
        parts = getattr(sc_part, 'parts', [])
        best_hit = None
        for p in parts:
            hit = intersect_ray_analytical_spacecraft(p_start, dir_u, p)
            if hit is not None:
                if best_hit is None or hit[2] < best_hit[2]:
                    best_hit = hit
        return best_hit

    if sc_type == 'sphere':
        center = getattr(sc_part, 'center', [0.0, 0.0, 0.0])
        radius = getattr(sc_part, 'radius', 1.0)
        return intersect_ray_sphere(p_start, dir_u, center=center, radius=radius)

    if sc_type in ['box', 'cube']:
        center = np.array(getattr(sc_part, 'center', [0.0, 0.0, 0.0]), dtype=float)
        side_l = getattr(sc_part, 'side_length', None)
        if side_l is not None:
            dims = np.array([side_l, side_l, side_l], dtype=float)
        else:
            dims = np.array(getattr(sc_part, 'dimensions', [1.0, 1.0, 1.0]), dtype=float)
        half_dims = 0.5 * dims
        return intersect_ray_box(p_start, dir_u, center - half_dims, center + half_dims)

    if sc_type == 'cylinder':
        p1 = getattr(sc_part, 'p_start', [0.0, 0.0, -1.0])
        p2 = getattr(sc_part, 'p_end', [0.0, 0.0, 1.0])
        radius = getattr(sc_part, 'radius', 0.5)
        return intersect_ray_cylinder(p_start, dir_u, p1, p2, radius)

    return None


def _point_inside_spacecraft(params: Any, point: np.ndarray, spacecraft_mask_3d: np.ndarray) -> bool:
    """
    True if the point lies on the surface or inside the spacecraft: exact test for an analytical body,
    nearest-node mask lookup otherwise (False outside the grid).
    """
    geom = getattr(params, 'geometry', None)
    if geom is not None and getattr(geom, 'source', '') == 'analytical':
        sc_part = getattr(getattr(geom, 'analytical', None), 'spacecraft', None)
        if sc_part is not None:
            from dust_impact.geometry.analytical import voxelize_analytical_spacecraft_part
            return bool(voxelize_analytical_spacecraft_part(
                np.array([point[0]]), np.array([point[1]]), np.array([point[2]]), sc_part
            )[0])
    if spacecraft_mask_3d is None:
        return False
    idx = []
    for c, g, h in ((point[0], params.x_grid, params.dx), (point[1], params.y_grid, params.dy),
                    (point[2], params.z_grid, params.dz)):
        i = int(np.rint((c - g[0]) / h))
        if i < 0 or i >= len(g):
            return False
        idx.append(i)
    return bool(spacecraft_mask_3d[tuple(idx)])


def compute_impact_intersection_and_normal(
    params: Any,
    Vw_body: np.ndarray,
    spacecraft_mask_3d: np.ndarray,
    mesh_body: Any = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculates exact dust impact point on spacecraft surface and outward surface normal.
    Updates params.impact_pos and params.impact_normal and returns them.

    Parameters
    ----------
    params : SimulationParams3D or object
        Simulation parameters containing impact_location_xyz_m, impact_direction_vector,
        grid specifications, etc.
    Vw_body : np.ndarray
        3D spacecraft weighting field.
    spacecraft_mask_3d : np.ndarray
        3D spacecraft boolean mask.
    mesh_body : Any, optional
        PyVista PolyData mesh of spacecraft body.

    Returns
    -------
    Tuple[Optional[np.ndarray], Optional[np.ndarray]]
        (impact_pos, impact_normal) or (None, None) if plasma_injection_mode is 'homogeneous'.
    """
    if getattr(params, 'plasma_injection_mode', 'point_cloud') == 'homogeneous':
        params.impact_pos = None
        params.impact_normal = None
        return None, None

    P_start = np.array(
        getattr(params, 'impact_location_xyz_m', getattr(params, 'impact_pos', [-2.0, 2.0, 0.0])),
        dtype=float
    )
    v_dir = np.array(getattr(params, 'impact_direction_vector', [0.0, 0.0, 0.0]), dtype=float)
    v_norm = np.linalg.norm(v_dir)

    x_grid = params.x_grid
    y_grid = params.y_grid
    z_grid = params.z_grid
    dx, dy, dz = params.dx, params.dy, params.dz

    # 1. Zero direction vector [0,0,0]: do not calculate intersection, set impact_pos directly to P_start
    if v_norm < 1e-9:
        print(f"  -> Vektor pohybu prachu je nulový {list(v_dir)}. Bod dopadu je stanoven přímo ve výchozím místě {list(P_start)}.")
        impact_pos = P_start
        normal = compute_surface_normal_from_potential(P_start, Vw_body, x_grid, y_grid, z_grid, dx, dy, dz)
        params.impact_pos = list(impact_pos)
        params.impact_normal = list(normal)
        return impact_pos, normal

    # 2. Non-zero direction vector: calculate ray intersection with spacecraft surface
    dir_u = v_dir / v_norm
    intersection_point = None
    normal_vector = None
    march_extra = 0.0

    # A start point on the surface or inside the body would make the ray exit through the far side, so
    # the grain is moved back against its direction of flight to a point outside the body; the first
    # surface crossing is then the entry point on the near side, as intended
    if _point_inside_spacecraft(params, P_start, spacecraft_mask_3d):
        march_extra = 2.0 * max(params.L_x, params.L_y, params.L_z)
        P_shifted = P_start - march_extra * dir_u
        print(f"  [VAROVÁNÍ] Výchozí místo prachu {list(P_start)} leží na povrchu nebo uvnitř sondy; "
              f"bod dopadu se hledá na přivrácené straně (dráha prodloužena proti směru letu).")
        P_start = P_shifted

    # Analytical intersection if geometry source is analytical
    if hasattr(params, 'geometry') and getattr(params.geometry, 'source', '') == 'analytical':
        sc_part = getattr(params.geometry.analytical, 'spacecraft', None)
        if sc_part is not None:
            ana_hit = intersect_ray_analytical_spacecraft(P_start, dir_u, sc_part)
            if ana_hit is not None:
                intersection_point, normal_vector, _ = ana_hit

    # Analytical ray_trace via PyVista mesh_body if available
    if intersection_point is None and mesh_body is not None:
        intersection_point, normal_vector = ray_trace_mesh(mesh_body, P_start, dir_u, max_dist=100.0)

    # Grid step ray-casting fallback if mesh / analytical didn't return point
    if intersection_point is None:
        max_dist = 2.0 * max(params.L_x, params.L_y, params.L_z) + march_extra
        intersection_point = ray_march_voxel_grid(
            P_start, dir_u, spacecraft_mask_3d, x_grid, y_grid, z_grid, dx, dy, dz, max_dist=max_dist
        )

    # If NO intersection exists along the trajectory: raise error message!
    if intersection_point is None:
        err_msg = (
            f"\n[CHYBA] Nelze spočítat bod dopadu! Prachová částice z výchozího místa {list(P_start)} "
            f"s vektorem pohybu {list(v_dir)} neprotíná povrch sondy!"
        )
        print(err_msg)
        raise ValueError(err_msg)

    if normal_vector is None:
        normal_vector = compute_surface_normal_from_potential(
            intersection_point, Vw_body, x_grid, y_grid, z_grid, dx, dy, dz
        )

    params.impact_pos = list(intersection_point)
    params.impact_normal = list(normal_vector)

    print(f"  -> Skutečný vypočtený bod dopadu na povrchu sondy: {params.impact_pos}")
    print(f"  -> Vypočtená normála v místě dopadu: {params.impact_normal}")

    return intersection_point, normal_vector


def check_segment_wire_collision_3d(
    x0: np.ndarray, y0: np.ndarray, z0: np.ndarray,
    x1: np.ndarray, y1: np.ndarray, z1: np.ndarray,
    p_start: Sequence[float],
    p_end: Sequence[float],
    wire_radius: float,
) -> np.ndarray:
    """
    Vectorized continuous collision test of straight particle paths with a thin wire.

    A particle moving from (x0, y0, z0) to (x1, y1, z1) during one time step hits the wire if the
    shortest distance between its path segment and the wire axis segment is at most wire_radius (the
    wire is treated as a capsule: a cylinder with hemispherical end caps). This catches particles that
    cross a wire thinner than their step length, which an end-of-step position test misses.

    Parameters
    ----------
    x0, y0, z0 : np.ndarray
        Particle positions at the start of the step [m].
    x1, y1, z1 : np.ndarray
        Particle positions at the end of the step [m].
    p_start, p_end : Sequence[float]
        End points of the wire axis [m].
    wire_radius : float
        Physical wire radius [m].

    Returns
    -------
    np.ndarray (bool)
        True for particles whose path comes within wire_radius of the wire axis.
    """
    n = len(x0)
    if n == 0:
        return np.zeros(0, dtype=bool)
    P0 = np.column_stack([x0, y0, z0]).astype(np.float64)
    d1 = np.column_stack([x1, y1, z1]).astype(np.float64) - P0        # particle path
    Q0 = np.asarray(p_start, dtype=np.float64)
    d2 = np.asarray(p_end, dtype=np.float64) - Q0                      # wire axis
    r = P0 - Q0[None, :]

    # Closest points of two segments (Ericson, Real-Time Collision Detection, 5.1.9), vectorized
    a = np.einsum('ij,ij->i', d1, d1)
    e = float(np.dot(d2, d2))
    f = r @ d2
    c = np.einsum('ij,ij->i', d1, r)
    b = d1 @ d2
    eps = 1e-30
    s = np.zeros(n)
    t = np.zeros(n)
    if e <= eps:
        # Degenerate wire (a point)
        s = np.where(a > eps, np.clip(-c / np.maximum(a, eps), 0.0, 1.0), 0.0)
    else:
        moving = a > eps
        denom = a * e - b * b
        s = np.where(moving & (denom > eps), np.clip((b * f - c * e) / np.where(denom > eps, denom, 1.0), 0.0, 1.0), 0.0)
        t = (b * s + f) / e
        # Clamp t to the wire and recompute s for that t
        t_lo, t_hi = t < 0.0, t > 1.0
        t = np.clip(t, 0.0, 1.0)
        s_new = np.where(moving, np.clip((t * b - c) / np.where(moving, a, 1.0), 0.0, 1.0), 0.0)
        s = np.where(t_lo | t_hi, s_new, s)
    closest = (P0 + s[:, None] * d1) - (Q0[None, :] + t[:, None] * d2[None, :])
    return np.einsum('ij,ij->i', closest, closest) <= wire_radius ** 2


def check_wire_collision_3d(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    p_start: Sequence[float],
    p_end: Sequence[float],
    wire_radius: float,
) -> np.ndarray:
    """
    Vectorized sub-grid continuous collision test for a finite cylindrical wire.
    Computes exact orthogonal distance from particles (x, y, z) to line segment p_start -> p_end.

    Parameters
    ----------
    x, y, z : np.ndarray
        1D arrays of particle coordinates in meters.
    p_start : Sequence[float]
        (x, y, z) starting point of cylinder axis.
    p_end : Sequence[float]
        (x, y, z) ending point of cylinder axis.
    wire_radius : float
        Physical radius of the wire conductor in meters.

    Returns
    -------
    np.ndarray (bool)
        Boolean mask of length len(x) where True indicates the particle is within wire_radius.
    """
    if len(x) == 0:
        return np.zeros(0, dtype=bool)

    p1 = np.asarray(p_start, dtype=np.float64)
    p2 = np.asarray(p_end, dtype=np.float64)
    axis = p2 - p1
    axis_len_sq = float(np.dot(axis, axis))

    if axis_len_sq < 1e-12:
        dist_sq = (x - p1[0])**2 + (y - p1[1])**2 + (z - p1[2])**2
        return dist_sq <= (wire_radius ** 2)

    dx = x - p1[0]
    dy = y - p1[1]
    dz = z - p1[2]

    # Projection parameter t clamped to [0.0, 1.0]
    t = np.clip((dx * axis[0] + dy * axis[1] + dz * axis[2]) / axis_len_sq, 0.0, 1.0)

    # Closest point on segment
    proj_x = p1[0] + t * axis[0]
    proj_y = p1[1] + t * axis[1]
    proj_z = p1[2] + t * axis[2]

    dist_perp_sq = (x - proj_x)**2 + (y - proj_y)**2 + (z - proj_z)**2
    return dist_perp_sq <= (wire_radius ** 2)

