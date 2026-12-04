# cython: language_level=3, boundscheck=False, wraparound=False
import numpy as np

from Altendorf_Jeulin_Model.Fiber cimport Ball


cdef class FiberArrays:
    """
    The fiber system stored as flat arrays, one row per ball.

    Balls are numbered globally by i = 0, ..., n_balls - 1, fiber after fiber,
    so the balls of fiber f are the rows fiber_start[f], ..., fiber_start[f+1] - 1.
    Ball i and ball i + 1 are neighbours in a chain if and only if
    fiber_id[i] == fiber_id[i + 1].

    Geometry (constant or updated by the packing):
    :param pos: double[n_balls, 3]
        ball centres
    :param radius: double[n_balls]
        ball radii
    :param angle0: double[n_balls]
        target bending angle at each ball (pi = straight, also at fiber ends)
    :param fiber_id: int[n_balls]
        index of the fiber a ball belongs to
    :param ball_id: int[n_balls]
        index of a ball within its fiber
    :param fiber_start: int[n_fibers + 1]
        first global ball index of each fiber; the last entry is n_balls

    Per-step state (reset to zero before every force computation):
    :param force: double[n_balls, 3]
        accumulated displacement of each ball
    :param overlap: double[n_balls]
        largest overlap of a ball with any other ball
    :param neighbor_dist: double[n_balls]
        distance to the next ball in the chain
    :param angle_diff: double[n_balls]
        target minus realised bending angle
    :param optim_sum: double[n_balls]
        contribution of each ball to the objective
    """
    cdef public double[:, ::1] pos, force
    cdef public double[::1] radius, angle0, overlap, neighbor_dist, angle_diff, optim_sum
    cdef public int[::1] fiber_id, ball_id, fiber_start
    cdef public int n_balls, n_fibers

    def __init__(self, fiber_system):
        """
        Copies a fiber system (list[Fiber]) into flat arrays.

        :param fiber_system: list[Fiber]
            the fiber system; not modified
        """
        cdef Ball ball
        cdef int i = 0
        self.n_fibers = len(fiber_system)
        self.n_balls = sum(len(fiber.balls) for fiber in fiber_system)

        self.pos = np.empty((self.n_balls, 3))
        self.radius = np.empty(self.n_balls)
        self.angle0 = np.empty(self.n_balls)
        self.fiber_id = np.empty(self.n_balls, dtype=np.intc)
        self.ball_id = np.empty(self.n_balls, dtype=np.intc)
        self.fiber_start = np.empty(self.n_fibers + 1, dtype=np.intc)

        for f, fiber in enumerate(fiber_system):
            self.fiber_start[f] = i
            for b, ball in enumerate(fiber.balls):
                self.pos[i, 0] = ball.coordinate[0]
                self.pos[i, 1] = ball.coordinate[1]
                self.pos[i, 2] = ball.coordinate[2]
                self.radius[i] = ball.radius
                self.angle0[i] = ball.angle
                self.fiber_id[i] = f
                self.ball_id[i] = b
                i += 1
        self.fiber_start[self.n_fibers] = i

        self.force = np.zeros((self.n_balls, 3))
        self.overlap = np.zeros(self.n_balls)
        self.neighbor_dist = np.zeros(self.n_balls)
        self.angle_diff = np.zeros(self.n_balls)
        self.optim_sum = np.zeros(self.n_balls)

    def write_back(self, fiber_system):
        """
        Copies positions and per-step state back into the Ball objects.

        Only needed when the objects are used, e.g. for output or at the end
        of the packing - not in every step.

        :param fiber_system: list[Fiber]
            the fiber system the arrays were created from; modified in place
        """
        cdef Ball ball
        cdef int i = 0
        for fiber in fiber_system:
            for ball in fiber.balls:
                ball.coordinate[0] = self.pos[i, 0]
                ball.coordinate[1] = self.pos[i, 1]
                ball.coordinate[2] = self.pos[i, 2]
                ball.radius = self.radius[i]
                ball.force[0] = self.force[i, 0]
                ball.force[1] = self.force[i, 1]
                ball.force[2] = self.force[i, 2]
                ball.overlap = self.overlap[i]
                ball.neighbor_dist = self.neighbor_dist[i]
                ball.angle_diff = self.angle_diff[i]
                ball.optim_sum = self.optim_sum[i]
                i += 1

    def global_index(self, int fiber_label, int ball_label):
        """
        Global row of ball ball_label in fiber fiber_label,
        e.g. to translate (fiber, ball) pairs of a contact shortlist.
        """
        return self.fiber_start[fiber_label] + ball_label
