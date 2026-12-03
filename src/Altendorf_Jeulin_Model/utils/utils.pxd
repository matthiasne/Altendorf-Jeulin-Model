# cython: boundscheck=False
cimport numpy as cnp
from Altendorf_Jeulin_Model.Fiber cimport Ball

cdef void cartesian_to_spherical(double x, double y, double z, double *r, double *theta, double *phi) noexcept nogil

cdef void rot(double mu_x, double mu_y, double mu_z, double n_x, double n_y, double n_z, double cos_alpha,
              double sin_alpha, double * cross_x, double * cross_y, double * cross_z) noexcept
cdef double cnormalized(double * ax, double * ay, double * az) noexcept nogil
cdef double cdistance_ball(Ball a, Ball b) noexcept nogil
cdef double cdistance3(double ax, double ay, double az, double bx, double by, double bz) noexcept nogil
cdef double cdirection(Ball a, Ball b, double * dir_x, double * dir_y, double * dir_z) noexcept

cpdef cnp.ndarray discretize_spheres_periodic(
        object fiber_system,
        int i_x, int i_y, int i_z,
        float scale
)
cpdef cnp.ndarray discretize_spheres_nonperiodic(
        object fiber_system,
        int i_x, int i_y, int i_z,
        float scale
)
cdef double clip(double val) noexcept nogil
cdef double unit_vector(double[:, ::1] pos, int a, int b, double* u) noexcept nogil

