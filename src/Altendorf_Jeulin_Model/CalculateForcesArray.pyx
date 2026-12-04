# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""
Force computation of the packing on flat arrays (FiberArrays + LinkedCells).

Same physics as CalculateForces.calculate_forces, which stays as the
readable reference implementation and is used to test this module.
"""
import numpy as np
from libc.math cimport sqrt, tan, acos, cos, round, fabs
from libc.float cimport DBL_EPSILON

from Altendorf_Jeulin_Model.FiberArrays import FiberArrays
from Altendorf_Jeulin_Model.utils.SpatialHashingLinked import LinkedCells
from Altendorf_Jeulin_Model.utils.utils cimport clip, unit_vector

cdef double PI = 3.141592653589793
MIN_REPULSION_DISTANCE = 6


cdef inline double smoothing_factor(double x, double x_s, double x_e) noexcept nogil:
    """Cut-off smoothing: 0 below x_s, 1 above x_e, half cosine in between."""
    if x < x_s:
        return 0
    elif x > x_e:
        return 1
    return 0.5 * (1 - cos((x - x_s) / (x_e - x_s) * PI))

cdef inline void repulsion_force(
    int i, int j, double[:, ::1] pos, double[::1] radius,
    int[::1] fiber_id, int[::1] ball_id,
    double[:, ::1] force, double[::1] overlap, double[::1] optim_sum,
    double* image_size, bint is_periodic, int min_repulsion_distance,
    double hardcore_ratio, double repulsion_factor, double tau,
) noexcept nogil:
    """
    Repulsion between balls i and j: both are pushed apart by tau * overlap / 2
    if they are closer than repulsion_factor * hardcore_ratio * (r_i + r_j).
    Balls of the same fiber less than min_repulsion_distance apart are skipped.
    """
    cdef double d[3]
    cdef double dist2 = 0, dist, r_sum, overlap_true, overlap_soft, strength
    cdef int k
    if fiber_id[i] == fiber_id[j] and abs(ball_id[i] - ball_id[j]) < min_repulsion_distance:
        return
    for k in range(3):
        d[k] = pos[j, k] - pos[i, k]
        if is_periodic:   # nearest periodic image
            d[k] -= image_size[k] * round(d[k] / image_size[k])
        dist2 += d[k] * d[k]
    dist = sqrt(dist2)
    r_sum = radius[i] + radius[j]
    overlap_true = hardcore_ratio * r_sum - dist
    overlap_soft = repulsion_factor * hardcore_ratio * r_sum - dist
    if overlap_soft <= 0:
        return
    strength = tau * overlap_soft / 2.0
    if dist > 0:
        strength /= dist
    for k in range(3):
        force[i, k] -= strength * d[k]
        force[j, k] += strength * d[k]
    overlap[i] = max(overlap[i], overlap_true)
    overlap[j] = max(overlap[j], overlap_true)
    optim_sum[i] += overlap_soft * overlap_soft / 4.0
    optim_sum[j] += overlap_soft * overlap_soft / 4.0


cdef inline void spring_force(
    int i, int j, double dist_should, double[:, ::1] pos,
    double[:, ::1] force, double[::1] neighbor_dist, double[::1] optim_sum,
    double rho, double x_s, double x_e,
) noexcept nogil:
    """
    Spring between chain neighbours i and j, applied to ball i only:
    pulls or pushes i towards distance dist_should from j.
    """
    cdef double u[3]
    cdef double dist_is, displaced, s_f
    cdef int k
    dist_is = unit_vector(pos, i, j, u)
    displaced = dist_is - dist_should
    s_f = smoothing_factor(fabs(displaced) / dist_should, x_s, x_e) * rho * displaced
    for k in range(3):
        force[i, k] += u[k] * s_f
    neighbor_dist[i] = dist_is
    optim_sum[i] += s_f * s_f / (rho * rho)


cdef inline void angle_force(
    int i, double[:, ::1] pos, double[::1] angle0,
    double[:, ::1] force, double[::1] angle_diff, double[::1] optim_sum,
    double rho, double alpha_s, double alpha_e,
) noexcept nogil:
    """
    Bending force at interior ball i (neighbours i-1 and i+1): moves i
    towards the chord of its neighbours until the angle equals angle0[i].
    Same geometric construction as CalculateForces.calculate_angle_force.
    """
    cdef double a[3], u_prev[3], u_next[3], m[3]
    cdef double length_prev, d, alpha, h1, h2, z, z0, t0, f
    cdef int k, prev = i - 1, nxt = i + 1
    unit_vector(pos, prev, nxt, a)
    length_prev = unit_vector(pos, prev, i, u_prev)
    unit_vector(pos, i, nxt, u_next)

    # m: foot of ball i on the chord from prev to next
    d = length_prev * (a[0] * u_prev[0] + a[1] * u_prev[1] + a[2] * u_prev[2])
    for k in range(3):
        m[k] = pos[prev, k] + d * a[k]
    alpha = PI - acos(clip(u_prev[0] * u_next[0] + u_prev[1] * u_next[1] + u_prev[2] * u_next[2]))
    if fabs(alpha - angle0[i]) < 1e-6:
        return
    h1 = fabs(d)
    h2 = sqrt((m[0] - pos[nxt, 0]) ** 2 + (m[1] - pos[nxt, 1]) ** 2 + (m[2] - pos[nxt, 2]) ** 2)
    z = sqrt((m[0] - pos[i, 0]) ** 2 + (m[1] - pos[i, 1]) ** 2 + (m[2] - pos[i, 2]) ** 2)
    if z <= DBL_EPSILON * (h1 + h2):      # i lies on the chord
        return

    # z0: distance from the chord at which the angle would be angle0
    t0 = tan(angle0[i])
    if t0 < 0:
        z0 = (h1 + h2 - sqrt((h1 + h2) ** 2 + 4 * h1 * h2 * t0 * t0)) / (2 * t0)
    else:
        z0 = (h1 + h2 + sqrt((h1 + h2) ** 2 + 4 * h1 * h2 * t0 * t0)) / (2 * t0)
    f = smoothing_factor(angle0[i] - alpha, alpha_s, alpha_e) / z * rho * (z - z0) / 2.0
    for k in range(3):
        force[i, k] += (m[k] - pos[i, k]) * f
    angle_diff[i] = angle0[i] - alpha
    optim_sum[i] += f * f / (rho * rho)

def add_repulsion_forces(arrays, grid, double hardcore_ratio, double repulsion_factor,
                         double tau, int min_repulsion_distance):
    """
    Repulsion for every pair of balls, found with the linked cells:
    each ball against the balls after it in its own cell and against all
    balls in the 13 forward neighbour cells.
    """
    cdef double[:, ::1] pos = arrays.pos, force = arrays.force
    cdef double[::1] radius = arrays.radius, overlap = arrays.overlap, optim_sum = arrays.optim_sum
    cdef int[::1] fiber_id = arrays.fiber_id, ball_id = arrays.ball_id
    cdef int[::1] head = grid.head, next = grid.next
    cdef int[:, ::1] neighbors = grid.neighbors
    cdef double image_size[3]
    cdef bint is_periodic = grid.is_periodic
    cdef int c, k, nc, i, j, n_cells = grid.n_cells
    for k in range(3):
        image_size[k] = grid.image_size[k]

    with nogil:
        for c in range(n_cells):
            i = head[c]
            while i != -1:
                j = next[i]                     # rest of the own cell
                while j != -1:
                    repulsion_force(i, j, pos, radius, fiber_id, ball_id, force, overlap, optim_sum,
                              image_size, is_periodic, min_repulsion_distance,
                              hardcore_ratio, repulsion_factor, tau)
                    j = next[j]
                for k in range(13):             # forward neighbour cells
                    nc = neighbors[c, k]
                    if nc == -1:
                        continue
                    j = head[nc]
                    while j != -1:
                        repulsion_force(i, j, pos, radius, fiber_id, ball_id, force, overlap, optim_sum,
                                  image_size, is_periodic, min_repulsion_distance,
                                  hardcore_ratio, repulsion_factor, tau)
                        j = next[j]
                i = next[i]


def add_chain_forces(arrays, double rho, double x_s, double x_e, double alpha_s, double alpha_e):
    """
    Spring forces to both chain neighbours and the bending force, for every ball.
    Ball i has a next neighbour if fiber_id[i + 1] == fiber_id[i]
    and a previous one if fiber_id[i - 1] == fiber_id[i].
    """
    cdef double[:, ::1] pos = arrays.pos, force = arrays.force
    cdef double[::1] radius = arrays.radius, angle0 = arrays.angle0
    cdef double[::1] neighbor_dist = arrays.neighbor_dist, angle_diff = arrays.angle_diff
    cdef double[::1] optim_sum = arrays.optim_sum
    cdef int[::1] fiber_id = arrays.fiber_id
    cdef int i, n = arrays.n_balls
    cdef bint has_next, has_prev

    with nogil:
        for i in range(n):
            has_next = i + 1 < n and fiber_id[i + 1] == fiber_id[i]
            has_prev = i > 0 and fiber_id[i - 1] == fiber_id[i]
            if has_next:
                spring_force(i, i + 1, radius[i] / 2.0, pos, force, neighbor_dist, optim_sum, rho, x_s, x_e)
            if has_prev:
                spring_force(i, i - 1, radius[i - 1] / 2.0, pos, force, neighbor_dist, optim_sum, rho, x_s, x_e)
            if has_next and has_prev:
                angle_force(i, pos, angle0, force, angle_diff, optim_sum, rho, alpha_s, alpha_e)

def contact_pairs_from_shortlist(arrays, shortlist):
    """
    Translates a shortlist of contact edges ((fiber_i, ball_i), (fiber_j, ball_j))
    into rows of the arrays. Done once before the packing.

    :param arrays: FiberArrays
    :param shortlist: iterable of edges, e.g. find_contact_candidates(...)
    :return: np.ndarray, int[n_edges, 2]
        global ball indices (i, j) of each edge
    """
    pairs = np.empty((len(shortlist), 2), dtype=np.intc)
    for e, ((f1, b1), (f2, b2)) in enumerate(shortlist):
        pairs[e, 0] = arrays.global_index(f1, b1)
        pairs[e, 1] = arrays.global_index(f2, b2)
    return pairs


def add_contact_forces(arrays, grid, int[:, ::1] contact_pairs, double contact_distance, double rho):
    """
    Contact attraction along every edge of the shortlist.

    :return: float
        sum of the residual gaps (shortlist_distance_sum)
    """
    cdef double[:, ::1] pos = arrays.pos, force = arrays.force
    cdef double[::1] radius = arrays.radius, optim_sum = arrays.optim_sum
    cdef double image_size[3]
    cdef bint is_periodic = grid.is_periodic
    cdef int e, k
    cdef double distance_sum = 0
    for k in range(3):
        image_size[k] = grid.image_size[k]
    with nogil:
        for e in range(contact_pairs.shape[0]):
            distance_sum += contact_force(contact_pairs[e, 0], contact_pairs[e, 1], pos, radius,
                                          force, optim_sum, image_size, is_periodic,
                                          contact_distance, rho)
    return distance_sum


def remove_tense_links(arrays, grid, contact_pairs, double contact_distance):
    """
    Tension reduction: keeps only the shortlist edges whose balls are in
    contact, i.e. with surface gap in [0, contact_distance].
    Counterpart of the test_in_contact loop in run_force_biased_contactpp.

    :return: np.ndarray, int[n_kept, 2]
        the remaining edges
    """
    pairs = np.asarray(contact_pairs)
    pos, radius = np.asarray(arrays.pos), np.asarray(arrays.radius)
    d = pos[pairs[:, 1]] - pos[pairs[:, 0]]
    if grid.is_periodic:
        box = np.asarray(grid.image_size)
        d -= box * np.round(d / box)
    gap = np.linalg.norm(d, axis=1) - radius[pairs[:, 0]] - radius[pairs[:, 1]]
    keep = (gap >= 0) & (gap <= contact_distance)
    return np.ascontiguousarray(pairs[keep])


def reset_state(arrays):
    """Sets the per-step state (force, overlap, ...) to its initial value."""
    np.asarray(arrays.force)[:] = 0
    np.asarray(arrays.overlap)[:] = 0
    np.asarray(arrays.neighbor_dist)[:] = np.asarray(arrays.radius) / 2.0
    np.asarray(arrays.angle_diff)[:] = 0
    np.asarray(arrays.optim_sum)[:] = 0


def summarize(arrays, shortlist_distance_sum=0.0):
    """
    The same statistics as CalculateForces.calculate_forces returns:
    (total_force_norm, max_force_norm, total_overlap, total_neighbor_dist,
     total_angle_diff, shortlist_distance_sum, optim_sum)
    """
    force = np.asarray(arrays.force)
    return (
        float(np.linalg.norm(force.sum(axis=0))),
        float(np.linalg.norm(force, axis=1).max(initial=0)),
        float(np.max(arrays.overlap, initial=0)),
        float(np.max(arrays.neighbor_dist, initial=0)),
        float(np.max(np.abs(arrays.angle_diff), initial=0)),
        float(shortlist_distance_sum),
        float(np.sum(arrays.optim_sum)),
    )


def calculate_forces_arrays(
    arrays, grid, double hardcore_ratio = 1.0, double repulsion_factor = 1.1,
    double tau = 0.25, double rho = 0.25,
    double alpha_s = 1*PI/180, double alpha_e = 2*PI/180,
    double x_s = 0.25, double x_e = 0.5,
    int min_repulsion_distance = MIN_REPULSION_DISTANCE,
    contact_pairs = None, double contact_distance = 0.0,
    bint recovery = True,
):
    """
    Computes all forces of one packing step on the arrays.
    Counterpart of CalculateForces.calculate_forces (without contact forces).

    :param arrays: FiberArrays
        the fiber system; force, overlap, ... are overwritten
    :param grid: LinkedCells
        grid with cells at least 2 * repulsion_factor * hardcore_ratio * r_max wide;
        rebuilt here from the current positions
    :return: tuple
        same statistics as CalculateForces.calculate_forces
    :param recovery: bool
        whether to add the spring and angle forces (default True);
        False gives repulsion (and contact) only, e.g. for an end step
    """
    cdef double shortlist_distance_sum = 0.0
    reset_state(arrays)
    grid.build(arrays.pos)
    add_repulsion_forces(arrays, grid, hardcore_ratio, repulsion_factor, tau, min_repulsion_distance)
    if recovery:
        add_chain_forces(arrays, rho, x_s, x_e, alpha_s, alpha_e)
    if contact_pairs is not None and len(contact_pairs) > 0:
        shortlist_distance_sum = add_contact_forces(arrays, grid, contact_pairs, contact_distance, rho)
    return summarize(arrays, shortlist_distance_sum)


def apply_forces_arrays(arrays):
    """Moves every ball by its accumulated force. Counterpart of apply_forces."""
    np.asarray(arrays.pos)[:] += np.asarray(arrays.force)

cdef inline double contact_force(
    int i, int j, double[:, ::1] pos, double[::1] radius,
    double[:, ::1] force, double[::1] optim_sum,
    double* image_size, bint is_periodic, double contact_distance, double rho,
) noexcept nogil:
    """
    Contact attraction between balls i and j of a shortlist edge: pulls both
    towards each other if their surfaces are apart (gap > 0).
    Same as CalculateForces.calculate_contact_force_periodic.

    :return: double
        residual gap max(0, gap - contact_distance), 0 if in contact
    """
    cdef double d[3]
    cdef double dist2 = 0, dist, gap, strength, optim_summand
    cdef int k
    for k in range(3):
        d[k] = pos[j, k] - pos[i, k]                  # from i to j
        if is_periodic:   # nearest periodic image
            d[k] -= image_size[k] * round(d[k] / image_size[k])
        dist2 += d[k] * d[k]
    dist = sqrt(dist2)
    gap = dist - radius[i] - radius[j]
    if gap <= 0:
        return 0
    strength = gap / 2.0 * smoothing_factor(gap, contact_distance / 2.0, contact_distance)
    if dist > 0:
        strength /= dist
    optim_summand = strength * strength
    strength *= rho
    for k in range(3):
        force[i, k] += strength * d[k]
        force[j, k] -= strength * d[k]
    optim_sum[i] += optim_summand
    optim_sum[j] += optim_summand
    return max(0.0, gap - contact_distance)