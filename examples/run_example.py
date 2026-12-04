import time
import Altendorf_Jeulin_Model.FiberModel as fm
import numpy as np
import scipy.stats
from Altendorf_Jeulin_Model.utils.utils import cut_border
from Altendorf_Jeulin_Model.utils.rv_utils import schladitz_distribution, acg_distribution

import Altendorf_Jeulin_Model.utils.io_utils as io
from Altendorf_Jeulin_Model.ForceBiased import run_force_biased
from Altendorf_Jeulin_Model.utils.io_utils import (
    print_fiber_positions_to_file,
)
from Altendorf_Jeulin_Model.ContactModel import (
    find_contact_areas,
    find_contact_candidates
)
from Altendorf_Jeulin_Model.utils.Statistics import volume_fraction
from Altendorf_Jeulin_Model.PoissonLines import simulate_poisson_lines


def main():
    example_AJ_finite()
    example_AJ_endless()
    example_poisson_lines()

def direction_distribution(rng):
    beta = 0.1
    return schladitz_distribution(beta, rng)

def direction_distribution_acg(rng):
    A = np.array(
        [[1.697, 0.023, -0.028], [0.023, 0.873, -0.031], [-0.028, -0.031, 0.324]]
    )
    return acg_distribution(A, rng)

def example_AJ_finite():
    print("This is the Altendorf-Jeulin model")
    image_size = np.array([612, 612, 612])
    N = 50
    L = 2550
    R = 8.5

    # create a fiber system
    start_time = time.time()
    fs = fm.initialize_fiber_system(
        N, L, R, direction_distribution, image_size, seed=43
    )
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Fiber initialization - Elapsed time: {elapsed_time:.6f} seconds")
    vf = volume_fraction(fs, image_size, True)
    print(f"volume fraction {vf:.3f}")

    # pack the fibers
    start_time = time.time()
    run_force_biased(
        fs,
        image_size,
        tau=0.25,
        rho=0.25,
        alpha_s=np.pi/180,
        alpha_e=2*np.pi/180,
        verbose=True,
        hardcore_ratio=1.0,
        output_step_size=10,
        method="AJ++",
        dir_matrix=np.diag([1, 1, 1 / 0.1**2]),
    )
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"AJ++ Packing - Elapsed time: {elapsed_time:.6f} seconds")
    vf = volume_fraction(fs, image_size, True)
    print(f"volume fraction {vf:.3f}")

    n_cc, n_clots, n_contacts, contact_surface = find_contact_areas(fs, image_size, is_periodic=True,
                                                                    contact_distance= 0.1*R)
    print("connected components: ", n_cc, "clots: ", n_clots, " contacts: ", n_contacts,
          " contact surface: ", contact_surface)
    shortlist = find_contact_candidates(fs, image_size, is_periodic = True, interaction_distance=0.1*R)
    print("shortlist has ", len(shortlist), " elements")
    start_time = time.time()
    run_force_biased(
        fs,
        image_size,
        tau=0.25,
        rho=0.25,
        alpha_s=np.pi/180,
        alpha_e=2*np.pi/180,
        verbose=True,
        shortlist=shortlist,
        hardcore_ratio=0.9,
        output_step_size=10,
        contact_distance=0.1 * R,
        method="Contact++",
        tol=1e-3,
    )
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Contact++ Packing - Elapsed time: {elapsed_time:.6f} seconds")
    start_time = time.time()
    n_cc, n_clots, n_contacts, contact_surface = find_contact_areas(fs, image_size, is_periodic=True,
                                                                    contact_distance=0.1*R)
    end_time = time.time()
    elapsed_time = end_time - start_time
    print("connected components: ", n_cc, "clots: ", n_clots, " contacts: ", n_contacts,
          " contact surface: ", contact_surface, " in ", elapsed_time, "s")

    io.save_fibers_as_image(
        fs, domain=image_size, path="examples/outputs/AJ_model.tif", is_periodic=True
    )
    print_fiber_positions_to_file(fs, "examples/outputs/fibers.txt")
    io.write_gad(
        fs,
        "examples/outputs/AJ_model.gad",
        (100,100,100),
        1e-06,
        is_periodic=True,
    )


def example_AJ_endless():
    print("This is the Altendorf-Jeulin model for endless fibers")
    image_size = np.array([1800, 1800, 1800])
    boundary_size = 50
    VV = 0.12
    R = 8.5 #np.random.normal(loc=8.5, scale=1.0)
    L = np.sqrt(3) / 2 * VV * (image_size[0] + 2 * boundary_size) ** 2 / R**2
    mu = 3 / 4 * np.pi * L * (image_size[0] + 2 * boundary_size) / image_size[0]
    A = np.array(
        [[1.697, 0.023, -0.028], [0.023, 0.873, -0.031], [-0.028, -0.031, 0.324]]
    )

    # create a fiber system
    start_time = time.time()
    fs = fm.initialize_fiber_system_endless(
        mu,
        R,
        direction_distribution_acg,
        image_size,
        boundary_size,
        100,
        100,
        seed = 42
    )
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Fiber initialization - Elapsed time: {elapsed_time:.6f} seconds")
    vf = volume_fraction(fs, image_size, False)
    print(f"volume fraction {vf:.3f}")

    # pack the fibers
    boundary_size = 100
    start_time = time.time()
    run_force_biased(
        fs,
        image_size,
        tau=0.25,
        rho=0.25,
        alpha_s=np.pi/180,
        alpha_e=2*np.pi/180,
        is_periodic=False,
        verbose=True,
        hardcore_ratio=1.0,
        boundary_size=boundary_size,
        output_step_size=10,
        method="AJ++",
    )
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"AJ++ Packing - Elapsed time: {elapsed_time:.6f} seconds")

    start_time = time.time()
    n_cc, n_clots, n_contacts, contact_surface = find_contact_areas(fs, image_size, is_periodic = False,
                                                                    contact_distance=0.1*R, boundary_size=boundary_size)
    end_time = time.time()
    elapsed_time = end_time - start_time
    print("connected components: ", n_cc, "clots: ", n_clots, " contacts: ", n_contacts, " contact surface: ",
        contact_surface, " in ", elapsed_time, "s")

    start_time = time.time()
    shortlist = find_contact_candidates(fs, image_size, is_periodic=False, interaction_distance=0.2*R,
                                        boundary_size=boundary_size)
    end_time = time.time()
    elapsed_time = end_time - start_time
    print("shortlist has ", len(shortlist), " elements", " in ", elapsed_time, "s")
    start_time = time.time()
    run_force_biased(
        fs,
        image_size,
        tau=0.25,
        rho=0.25,
        alpha_s=np.pi/180,
        alpha_e=2*np.pi/180,
        is_periodic=False,
        verbose=True,
        shortlist=shortlist,
        hardcore_ratio=0.9,
        contact_distance=0.1 * R,
        boundary_size=boundary_size,
        output_step_size=10,
        method="Contact++",
        tol=1e-3,
    )
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Contact++ Packing - Elapsed time: {elapsed_time:.6f} seconds")
    start_time = time.time()
    n_cc, n_clots, n_contacts, contact_surface = find_contact_areas(fs, image_size, is_periodic=False,
                                                                    contact_distance=0.1*R, boundary_size=boundary_size)
    end_time = time.time()
    elapsed_time = end_time - start_time
    print("connected components: ", n_cc, "clots: ", n_clots, " contacts: ", n_contacts, " contact surface: ",
          contact_surface, " in ", elapsed_time, "s")

    io.save_fibers_as_image(
        fs,
        scale=4,
        domain=image_size,
        path="examples/outputs/AJ_model_endless.tif",
        is_periodic=False,
    )
    fs_cut = cut_border(fs, image_size, boundary_size)
    io.save_fibers_as_small_graph("examples/outputs/nonwoven", fs_cut)
    io.write_gad(fs, "examples/outputs/AJ_model_endless.gad", image_size, 4e-06, is_periodic=False)


def example_poisson_lines():
    print("This is a Poisson line process in 3D")
    image_size = (400, 400, 400)
    VV = 0.15
    R = 17 / 2.0
    L = np.sqrt(3) / 2 * VV * image_size[0] ** 2 / R**2
    mu = 3/4*np.pi * L

    lines = simulate_poisson_lines(mu, R, direction_distribution_acg, image_size)
    io.save_lines_as_image(lines, image_size, "examples/outputs/lines.tif", scale=4)

if __name__ == "__main__":
    main()
