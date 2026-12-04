# cython: language_level=3, infer_type=True
import numpy as np

import Altendorf_Jeulin_Model.Fiber as Fiber
from Altendorf_Jeulin_Model.utils.io_utils import print_stats, print_stats_row, write_gad
from Altendorf_Jeulin_Model.FiberArrays import FiberArrays
from Altendorf_Jeulin_Model.utils.SpatialHashingLinked import LinkedCells
from Altendorf_Jeulin_Model.CalculateForcesArray import (calculate_forces_arrays, apply_forces_arrays,
                                                         contact_pairs_from_shortlist, remove_tense_links)

def run_force_biased(
    fs: list[Fiber],
    image_size,
    tau: float,
    rho: float,
    alpha_s: float,
    alpha_e: float,
    use_end_step_radius: bool = True,
    use_end_step_repulsion: bool = True,
    output_path: str = "examples/outputs/",
    verbose: bool = True,
    is_periodic: bool = True,
    shortlist = [],
    hardcore_ratio: float = 1.0,
    contact_distance: float = 1.0,
    method: str = "AJ++",
    boundary_size: int = 0,
    output_step_size: int = 100,
    max_steps: int = 1000,
    tol: float = 1e-3,
    dir_matrix = np.diag([1,1,1]),
    x_s: float = 0.05, x_e: float = 0.1,
):
    """
    Dispatcher for all force-biased packing variants.

    Selects the appropriate packing algorithm based on *method* and forwards
    all remaining parameters.  For non-periodic systems, *boundary_size* voxels
    are added to each side of *image_size* before the algorithm runs.

        :param fs: list[Fiber]
        Fiber system to be packed.
    :param image_size: array-like of int, shape (3,)
        Size of the image domain in each spatial dimension (micrometers).
    :param tau: float
        Step size of the repulsion force (1 = each ball moves by half the overlap,
        as in Altendorf & Jeulin).
    :param rho: float
        Weight of the recovery (spring and angle) forces relative to the repulsion.
    :param use_end_step_radius: bool (default: False)
        Only ``"AJ"``: after the packing, reduce the radius of every fiber by half
        its largest overlap, which removes all remaining overlaps.
    :param use_end_step_repulsion: bool (default: False)
        ``"AJ"`` and ``"AJ++"``: after the packing, apply repulsion only (no spring
        and angle forces) until the largest overlap is below 1e-9 times the smallest radius.
    :param output_path: str (default: ``"examples/outputs/"``)
        Directory path for intermediate ``.gad`` snapshots of the current
        fiber system and the final ``results.csv`` statistics file.
    :param verbose: bool (default: True)
        If ``True``, prints per-step statistics and writes intermediate
        ``.gad`` snapshots of the current fiber system.
    :param is_periodic: bool (default: True)
        Whether to apply periodic boundary conditions.
    :param shortlist: list (default: [])
        Pre-computed contact shortlist (ball-pair edges, e.g. from
        ``find_contact_candidates``). Only used by ``"Contact++"``.
    :param hardcore_ratio: float (default: 1.0)
        Ball centres must be at least ``hardcore_ratio * (r_i + r_j)`` apart.
    :param contact_distance: float (default: 1.0)
        Maximum surface-to-surface distance for two balls to be considered
        in contact. Only used by ``"Contact++"``.
    :param method: str (default: ``"AJ++"``)
        Packing algorithm to use. One of:

        * ``"AJ"``        – original Altendorf–Jeulin stop criteria (total force and
          overlap below 0.1 times the smallest radius).
        * ``"AJ++"``      – stops as soon as no ball overlaps any more.
        * ``"Contact++"`` – packing with additional contact forces along the shortlist.
        * any other str   – ``"AJ++"``
    :param boundary_size: int (default: 0)
        Width of the boundary layer (voxels) added around the domain when
        *is_periodic* is ``False``.
    :param output_step_size: int (default: 100)
        Number of iteration steps between statistics snapshots and saving the current fiber system.
    :param max_steps: int (default: 1000)
        Maximum number of packing iterations.
    :param tol: float (default: 1e-3)
        Relative-change tolerance of the ``"Contact++"`` stop criterion.
    :param dir_matrix: array-like, shape (3, 3), default ``np.diag([1, 1, 1])``
        Direction matrix used for orientation statistics in the verbose output.
    :param alpha_s: float (default: pi/180)
        Start angle for the angle-force cut-off smoothing window (radians).
        Altendorf & Jeulin use 0.1 degrees, which over-constrains the curvature
        of dense systems; larger values (up to 4-5 degrees) relax it.
    :param alpha_e: float (default: 2pi/180)
        End angle for the angle-force cut-off smoothing window (radians).
    :param x_s: float (default: 0.05)
        Start distance ratio for the spring-force cut-off smoothing window.
    :param x_e: float (default: 0.1)
        End distance ratio for the spring-force cut-off smoothing window.
    """
    boundary_size_vec = np.array([boundary_size, boundary_size, boundary_size])
    if not is_periodic:
        image_size = image_size + 2 * boundary_size_vec
    if method == "AJ":
        run_force_biased_AJ(fs, image_size, use_end_step_radius, use_end_step_repulsion, output_path, verbose,
                            is_periodic, hardcore_ratio, output_step_size, max_steps, dir_matrix=dir_matrix,
                            tau=tau, rho=rho, alpha_s=alpha_s, alpha_e=alpha_e, x_s=x_s, x_e=x_e)
    elif method == "AJ++":
        run_force_biased_AJpp(fs, image_size, use_end_step_repulsion, output_path, verbose, is_periodic,
                              hardcore_ratio = hardcore_ratio, output_step_size=output_step_size, max_steps=max_steps,
                              dir_matrix=dir_matrix, tau=tau, rho=rho, alpha_s=alpha_s, alpha_e=alpha_e,
                              x_s=x_s, x_e=x_e)
    elif method == "Contact++":
        run_force_biased_contactpp(fs, image_size, output_path, verbose, is_periodic, shortlist,
                                   hardcore_ratio = hardcore_ratio, contact_distance=contact_distance,
                                   output_step_size=output_step_size, max_steps=max_steps, dir_matrix=dir_matrix,
                                   tol=tol, tau=tau, rho=rho, alpha_s=alpha_s, alpha_e=alpha_e, x_s=x_s, x_e=x_e)
    else:
        run_force_biased_AJpp(fs, image_size, use_end_step_repulsion, output_path, verbose, is_periodic,
                              hardcore_ratio = hardcore_ratio, output_step_size=output_step_size, max_steps=max_steps,
                              dir_matrix=dir_matrix, tau=tau, rho=rho, alpha_s=alpha_s, alpha_e=alpha_e,
                              x_s=x_s, x_e=x_e)

def run_force_biased_AJ(
    fs: list[Fiber],
    image_size,
    use_end_step_radius: bool = True,
    use_end_step_repulsion: bool = False,
    output_path: str = "examples/outputs/",
    verbose: bool = True,
    is_periodic: bool = True,
    hardcore_ratio: float = 1.0,
    output_step_size: int = 100,
    max_steps: int = 1000,
    dir_matrix = np.diag([1,1,1]),
    tau: float = 1,
    rho: float = 0.2,
    alpha_s: float = 0.1*np.pi/180, alpha_e: float = 0.2*np.pi/180,
    x_s: float = 0.05, x_e: float = 0.1,
    repulsion_factor: float = 1.0,
):
    """
    Force-biased packing with the stop criteria of Altendorf & Jeulin: stops once the
    total force is below 0.002 * max(image_size) * (number of fibers) and the largest
    overlap is below 0.1 times the smallest radius. Remaining overlaps can be removed
    by the end steps.

    ...
    :param use_end_step_radius: bool (default: False)
        After the packing, reduce the radius of every fiber by half its largest
        overlap (the end step of Altendorf & Jeulin).
    :param use_end_step_repulsion: bool (default: True)
        After the packing, apply repulsion only until the largest overlap is below
        1e-9 times the smallest radius. Runs before the radius end step.
    :param hardcore_ratio: float (default: 1.0)
        Ball centres must be at least ``hardcore_ratio * (r_i + r_j)`` apart.
    :param max_steps: int (default: 1000)
        Maximum number of packing iterations.
    :param dir_matrix: array-like, shape (3, 3), default ``np.diag([1, 1, 1])``
        Direction matrix used for orientation statistics in the verbose output.
    :param tau: float (default: 1)
        Step size of the repulsion force (1 = half the overlap, as in Altendorf & Jeulin).
    :param rho: float (default: 0.2)
        Weight of the recovery (spring and angle) forces relative to the repulsion.
    :param alpha_s: float (default: pi/180)
        Start angle for the angle-force cut-off smoothing window (radians).
    :param alpha_e: float (default: 2pi/180)
        End angle for the angle-force cut-off smoothing window (radians).
    :param x_s: float (default: 0.25)
        Start distance ratio for the spring-force cut-off smoothing window.
    :param x_e: float (default: 0.5)
        End distance ratio for the spring-force cut-off smoothing window.
    :param repulsion_factor: float (default: 1.0)
        Balls repel each other below ``repulsion_factor * hardcore_ratio * (r_i + r_j)``.
    :return: int
        number of packing steps
    """
    rows = []
    arrays = FiberArrays(fs)
    max_radius = np.max(arrays.radius)
    min_radius = np.min(arrays.radius)
    # cells must be at least as wide as the largest interaction distance
    grid = LinkedCells(image_size, 2 * repulsion_factor * hardcore_ratio * max_radius,
                       arrays.n_balls, is_periodic=is_periodic)
    force_params = dict(hardcore_ratio=hardcore_ratio, repulsion_factor=repulsion_factor,
                        tau=tau, rho=rho, alpha_s=alpha_s, alpha_e=alpha_e, x_s=x_s, x_e=x_e)

    (total_force_strength, max_force_strength, overlap, neighbor_dist, angle_diff,
     shortlist_distance_sum, optim_sum) = calculate_forces_arrays(arrays, grid, **force_params)
    if optim_sum < 1:
        optim_sum = 1
    prev_optim_sum = optim_sum*optim_sum
    if verbose:
        arrays.write_back(fs)
        rows.append(print_stats_row(fs, 0, overlap, neighbor_dist,
                                    shortlist_distance_sum, optim_sum, 0, image_size, dir_matrix, is_periodic))

    end_force_biased = 0.002 * max(image_size) * max(1, len(fs))
    for i in range(1, max_steps):
        if total_force_strength < end_force_biased and overlap < 0.1 * min_radius:
            break
        apply_forces_arrays(arrays)
        prev_optim_sum = optim_sum
        (total_force_strength, max_force_strength, overlap, neighbor_dist, angle_diff,
         shortlist_distance_sum, optim_sum) = calculate_forces_arrays(arrays, grid, **force_params)
        if verbose and i % output_step_size == 0:
            arrays.write_back(fs)
            rows.append(print_stats_row(fs, i, overlap, neighbor_dist,
                                        shortlist_distance_sum, optim_sum, abs(optim_sum - prev_optim_sum)/optim_sum,
                                        image_size, dir_matrix, is_periodic))
            write_gad(fs, output_path + "model.gad", image_size, is_periodic=is_periodic)
    if use_end_step_repulsion:
        end_steps, stats = end_step_repulsion_arrays(arrays, grid, force_params, tol=1e-9 * min_radius)
        overlap = stats[2]
        if verbose:
            print(f"end step repulsion: {end_steps} steps, overlap {overlap:.3g}")
    if use_end_step_radius:
        shrink = end_step_radius_arrays(arrays, hardcore_ratio)
        if verbose:
            print(f"end step radius: largest reduction {shrink.max():.3g}")
    arrays.write_back(fs)
    if verbose:
        rows.append(print_stats_row(fs, i, overlap, neighbor_dist,
                                    shortlist_distance_sum, optim_sum, abs(optim_sum - prev_optim_sum)/optim_sum,
                                    image_size, dir_matrix, is_periodic))
        write_gad(fs, output_path + "model.gad", image_size, is_periodic=is_periodic)
        print_stats(output_path + "results.csv", rows)
    return i


def run_force_biased_AJpp(
    fs: list[Fiber],
    image_size,
    use_end_step_repulsion: bool = True,
    output_path: str = "examples/outputs/",
    verbose: bool = True,
    is_periodic: bool = True,
    hardcore_ratio: float = 1.0,
    output_step_size: int = 100,
    max_steps: int = 1000,
    dir_matrix = np.diag([1,1,1]),
    tau: float = 0.25,
    rho: float = 0.25,
    alpha_s: float = 1*np.pi/180, alpha_e: float = 2*np.pi/180,
    x_s: float = 0.05, x_e: float = 0.1,
    repulsion_factor: float = 1.1,
):
    """
    AJ++: force-biased packing that stops as soon as no two balls overlap
    (largest overlap below machine precision). The repulsion acts up to
    ``repulsion_factor`` times the hard-core distance, which makes this reachable.
    Forces are computed on flat arrays (FiberArrays, LinkedCells); the Ball objects
    in fs are only updated for output and at the end.

    :param fs: list[Fiber]
        Fiber system to be packed.
    :param image_size: array-like of int, shape (3,)
        Size of the image domain in each spatial dimension (micrometers).
    :param use_end_step_repulsion: bool (default: True)
        After the packing, apply repulsion only until the largest overlap is below
        1e-9 times the smallest radius.
    :param output_path: str (default: ``"examples/outputs/"``)
        Directory path for intermediate ``.gad`` snapshots of the current
        fiber system and the final ``results.csv`` statistics file.
    :param verbose: bool (default: True)
        If ``True``, prints per-step statistics and writes intermediate
        ``.gad`` snapshots of the current fiber system.
    :param is_periodic: bool (default: True)
        Whether to apply periodic boundary conditions.
    :param hardcore_ratio: float (default: 1.0)
        Ball centres must be at least ``hardcore_ratio * (r_i + r_j)`` apart.
    :param output_step_size: int (default: 100)
        Number of iteration steps between statistics snapshots and saving the current fiber system.
    :param max_steps: int (default: 1000)
        Maximum number of packing iterations.
    :param dir_matrix: array-like, shape (3, 3), default ``np.diag([1, 1, 1])``
        Direction matrix used for orientation statistics in the verbose output.
    :param tau: float (default: 0.25)
        Step size of the repulsion force.
    :param rho: float (default: 0.25)
        Weight of the recovery (spring and angle) forces relative to the repulsion.
    :param alpha_s: float (default: pi/180)
        Start angle for the angle-force cut-off smoothing window (radians).
    :param alpha_e: float (default: 2pi/180)
        End angle for the angle-force cut-off smoothing window (radians).
    :param x_s: float (default: 0.25)
        Start distance ratio for the spring-force cut-off smoothing window.
    :param x_e: float (default: 0.5)
        End distance ratio for the spring-force cut-off smoothing window.
    :param repulsion_factor: float (default: 1.1)
        Balls repel each other below ``repulsion_factor * hardcore_ratio * (r_i + r_j)``;
        the final gap between fibers is about ``2 (repulsion_factor - 1) r``.
    :return: int
        number of packing steps
    """
    rows = []
    arrays = FiberArrays(fs)
    max_radius = np.max(arrays.radius)
    min_radius = np.min(arrays.radius)
    # cells must be at least as wide as the largest interaction distance
    grid = LinkedCells(image_size, 2 * repulsion_factor * hardcore_ratio * max_radius,
                       arrays.n_balls, is_periodic=is_periodic)
    force_params = dict(hardcore_ratio=hardcore_ratio, repulsion_factor=repulsion_factor,
                        tau=tau, rho=rho, alpha_s=alpha_s, alpha_e=alpha_e, x_s=x_s, x_e=x_e)

    (total_force_strength, max_force_strength, overlap, neighbor_dist, angle_diff,
     shortlist_distance_sum, optim_sum) = calculate_forces_arrays(arrays, grid, **force_params)
    if optim_sum < 1:
        optim_sum = 1
    prev_optim_sum = optim_sum*optim_sum
    if verbose:
        arrays.write_back(fs)
        rows.append(print_stats_row(fs, 0, overlap, neighbor_dist,
                                    shortlist_distance_sum, optim_sum, 0, image_size, dir_matrix, is_periodic))
    eps = np.finfo(float).eps

    for i in range(1, max_steps):
        if overlap < eps:
            break
        apply_forces_arrays(arrays)
        prev_optim_sum = optim_sum
        (total_force_strength, max_force_strength, overlap, neighbor_dist, angle_diff,
         shortlist_distance_sum, optim_sum) = calculate_forces_arrays(arrays, grid, **force_params)
        if verbose and i % output_step_size == 0:
            arrays.write_back(fs)
            rows.append(print_stats_row(fs, i, overlap, neighbor_dist,
                                        shortlist_distance_sum, optim_sum, abs(optim_sum - prev_optim_sum)/optim_sum,
                                        image_size, dir_matrix, is_periodic))
            write_gad(fs, output_path + "model.gad", image_size, is_periodic=is_periodic)
    if use_end_step_repulsion:
        end_steps, stats = end_step_repulsion_arrays(arrays, grid, force_params, tol=1e-9 * min_radius)
        overlap = stats[2]
        if verbose:
            print(f"end step repulsion: {end_steps} steps, overlap {overlap:.3g}")
    arrays.write_back(fs)
    if verbose:
        rows.append(print_stats_row(fs, i, overlap, neighbor_dist,
                                    shortlist_distance_sum, optim_sum, abs(optim_sum - prev_optim_sum)/optim_sum,
                                    image_size, dir_matrix, is_periodic))
        write_gad(fs, output_path + "model.gad", image_size, is_periodic=is_periodic)
        print_stats(output_path + "results.csv", rows)
    return i

def run_force_biased_contactpp(
    fs: list[Fiber],
    image_size,
    output_path: str = "examples/outputs/",
    verbose: bool = True,
    is_periodic: bool = True,
    shortlist = [],
    hardcore_ratio: float = 1.0,
    contact_distance: float = 0.0,
    output_step_size: int = 100,
    steps_tension_reduction: int = 500,
    max_steps: int = 1000,
    tol: float = 1e-3,
    dir_matrix = np.diag([1,1,1]),
    tau: float = 0.25,
    rho: float = 0.25,
    alpha_s: float = 1*np.pi/180, alpha_e: float = 2*np.pi/180,
    x_s: float = 0.25, x_e: float = 0.5,
    contact_after_reduction: bool = False,
):
    """
    Contact++: force-biased packing with additional contact forces that pull the
    ball pairs of the shortlist together. At step *steps_tension_reduction*, the
    edges whose balls are not in contact or overlap are removed from the shortlist,
    and the repulsion range grows from 1.05 to 1.1 times the hard-core distance.
    Stops when the objective changes by less than *tol* and no balls overlap.

    :param fs: list[Fiber]
        Fiber system to be packed.
    :param image_size: array-like of int, shape (3,)
        Size of the image domain in each spatial dimension (micrometers).
    :param output_path: str (default: ``"examples/outputs/"``)
        Directory path for intermediate ``.gad`` snapshots of the current
        fiber system and the final ``results.csv`` statistics file.
    :param verbose: bool (default: True)
        If ``True``, prints per-step statistics and writes intermediate
        ``.gad`` snapshots of the current fiber system
    :param is_periodic: bool (default: True)
        Whether to apply periodic boundary conditions.
    :param shortlist: list (default: [])
        Pre-computed contact shortlist (ball-pair edges).
    :param hardcore_ratio: float (default: 1.0)
        Fraction of each ball's radius that may not be penetrated.
    :param contact_distance: float (default: 0.0)
        Maximum surface-to-surface distance for two balls to be considered
        in contact.
    :param output_step_size: int (default: 100)
        Number of iteration steps between statistics snapshots and saving the current fiber system.
    :param steps_tension_reduction: int (default: 500)
        Iteration step at which tense edges are removed from the shortlist,
        i.e., those that are still not in contact or whose balls are overlapping.
    :param max_steps: int (default: 1000)
        Maximum number of packing iterations.
    :param tol: float (default: 1e-3)
        Relative-change tolerance for the AJ++ and Contact++ stop criteria.
    :param dir_matrix: array-like, shape (3, 3), default ``np.diag([1, 1, 1])``
        Direction matrix used for orientation statistics in the verbose output.
    :param tau: float (default: 0.25)
        Step size of the repulsion force
    :param rho: float (default: 0.25)
        Step size of the recovery forces
    :param alpha_s: float (default: pi/180)
        Start angle for the angle-force cut-off smoothing window (radians).
    :param alpha_e: float (default: 2pi/180)
        End angle for the angle-force cut-off smoothing window (radians).
    :param x_s: float (default: 0.25)
        Start distance ratio for the spring-force cut-off smoothing window.
    :param x_e: float (default: 0.5)
        End distance ratio for the spring-force cut-off smoothing window.
    :param contact_after_reduction: bool (default: False)
        Whether the contact forces of the remaining shortlist edges stay active after
        the tension reduction. False: no contact forces from *steps_tension_reduction* on.
    :return: int
        number of packing steps
    """
    rows = []
    arrays = FiberArrays(fs)
    max_radius = np.max(arrays.radius)
    # cells for the largest repulsion range used below (repulsion_factor 1.1)
    grid = LinkedCells(image_size, 2 * 1.1 * hardcore_ratio * max_radius,
                       arrays.n_balls, is_periodic=is_periodic)
    contact_pairs = contact_pairs_from_shortlist(arrays, shortlist)
    params = dict(hardcore_ratio=hardcore_ratio, tau=tau, rho=rho,
                  alpha_s=alpha_s, alpha_e=alpha_e, x_s=x_s, x_e=x_e,
                  contact_distance=contact_distance)

    def step(i):
        # before the tension reduction: contact forces with repulsion_factor 1.05
        if i < steps_tension_reduction:
            return calculate_forces_arrays(arrays, grid, repulsion_factor=1.05,
                                           contact_pairs=contact_pairs, **params)
        return calculate_forces_arrays(arrays, grid, repulsion_factor=1.1,
                                       contact_pairs=contact_pairs if contact_after_reduction else None,
                                       **params)

    (total_force_strength, max_force_strength, overlap, neighbor_dist, angle_diff,
     shortlist_distance_sum, optim_sum) = step(0)
    if optim_sum < 1:
        optim_sum = 1
    prev_optim_sum = optim_sum*optim_sum
    if verbose:
        arrays.write_back(fs)
        rows.append(print_stats_row(fs, 0, overlap, neighbor_dist,
                                    shortlist_distance_sum, optim_sum, 0,
                                    image_size, dir_matrix, is_periodic))
    eps = np.finfo(float).eps

    for i in range(1, max_steps):
        if abs(optim_sum - prev_optim_sum)/optim_sum < tol and overlap < eps:
            break
        if i == steps_tension_reduction:
            contact_pairs = remove_tense_links(arrays, grid, contact_pairs, contact_distance)
            if verbose:
                print("remove tense links:", len(contact_pairs), "edges left")
        apply_forces_arrays(arrays)
        prev_optim_sum = optim_sum
        (total_force_strength, max_force_strength, overlap, neighbor_dist, angle_diff,
         shortlist_distance_sum, optim_sum) = step(i)
        if verbose and i % output_step_size == 0:
            arrays.write_back(fs)
            rows.append(print_stats_row(fs, i, overlap, neighbor_dist,
                                        shortlist_distance_sum, optim_sum, abs(optim_sum - prev_optim_sum)/optim_sum,
                                        image_size, dir_matrix, is_periodic))
            write_gad(fs, output_path + "model.gad", image_size, is_periodic=is_periodic)

    arrays.write_back(fs)
    if verbose:
        rows.append(print_stats_row(fs, i, overlap, neighbor_dist,
                                    shortlist_distance_sum, optim_sum, abs(optim_sum - prev_optim_sum)/optim_sum,
                                    image_size, dir_matrix, is_periodic))
        write_gad(fs, output_path + "model.gad", image_size, is_periodic=is_periodic)
        print_stats(output_path + "results.csv", rows)
    return i


def end_step_repulsion_arrays(arrays, grid, force_params, tol, max_steps=1000):
    """
    End step: repulsion only (spring and angle forces off) until the largest
    overlap is below tol, or for at most max_steps steps.

    :param arrays: FiberArrays
    :param grid: LinkedCells
    :param force_params: dict
        parameters of calculate_forces_arrays (hardcore_ratio, repulsion_factor, tau, ...)
    :param tol: float
        overlap at which to stop, e.g. 1e-9 * min_radius
    :param max_steps: int (default: 1000)
    :return: (int, tuple)
        number of steps and the statistics of calculate_forces_arrays
    """
    stats = calculate_forces_arrays(arrays, grid, recovery=False, **force_params)
    steps = 0
    while stats[2] >= tol and steps < max_steps:
        apply_forces_arrays(arrays)
        stats = calculate_forces_arrays(arrays, grid, recovery=False, **force_params)
        steps += 1
    return steps, stats


def end_step_radius_arrays(arrays, hardcore_ratio):
    """
    End step of Altendorf & Jeulin: reduces the radius of every fiber by half
    its largest overlap, which removes all remaining overlaps.

    Uses arrays.overlap of the last force computation, so call it directly
    after calculate_forces_arrays at the current positions.
    For a pair with overlap d = h (r_i + r_j) - dist, shrinking both radii by
    at least d / (2h) gives h (r_i + r_j) - d - dist = 0.

    :param arrays: FiberArrays
        radius is modified in place
    :param hardcore_ratio: float
    :return: np.ndarray
        radius reduction of each fiber
    """
    start = np.asarray(arrays.fiber_start)
    overlap = np.maximum(np.asarray(arrays.overlap), 0)
    shrink = np.maximum.reduceat(overlap, start[:-1]) / (2 * hardcore_ratio)
    np.asarray(arrays.radius)[:] -= np.repeat(shrink, np.diff(start))
    return shrink