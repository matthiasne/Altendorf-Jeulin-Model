# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
import numpy as np
from libc.math cimport floor, sqrt


cdef class LinkedCells:
    """
    Linked-cell list: which balls lie in which grid cell, stored in two
    integer arrays instead of a list of lists.

    head[c] is the first ball in cell c (or -1 if the cell is empty), and
    next[i] is the ball after ball i in the same cell (or -1 if i is the last).

    :param division: int[3]
        number of cells in x, y and z
    :param cell_width: double[3]
        cell size in x, y and z (at least min_cell_size)
    :param head: int[n_cells]
        first ball of each cell, -1 if empty
    :param next: int[n_balls]
        next ball in the same cell, -1 at the end of a cell
    :param neighbors: int[n_cells, 13]
        forward neighbour cells of each cell, -1 if there is none
    """
    cdef public int[3] division
    cdef public double[3] cell_width, image_size
    cdef public int n_cells
    cdef public bint is_periodic
    cdef public int[::1] head, next
    cdef public int[:, ::1] neighbors

    def __init__(self, image_size, double min_cell_size, int n_balls, bint is_periodic = True):
        """
        :param image_size: array-like of shape (3,)
            size of the domain
        :param min_cell_size: double
            smallest allowed cell width; at least 2 * repulsion_factor * hardcore_ratio * r_max
        :param n_balls: int
            number of balls that will be stored
        :param is_periodic: bool
            periodic boundaries (default: True)
        """
        cdef int d
        self.is_periodic = is_periodic
        for d in range(3):
            self.image_size[d] = image_size[d]
            self.division[d] = max(1, int(floor(image_size[d] / min_cell_size)))
            self.cell_width[d] = image_size[d] / self.division[d]

        self.n_cells = self.division[0] * self.division[1] * self.division[2]
        self.head = np.full(self.n_cells, -1, dtype=np.intc)
        self.next = np.full(n_balls, -1, dtype=np.intc)
        self.neighbors = self._forward_neighbors()


    def _forward_neighbors(self):
        """
        The 13 forward neighbours (dx, dy, dz) of every cell, i.e. those with
        dx > 0, or dx == 0 and dy > 0, or dx == dy == 0 and dz > 0.
        Together with the cell itself this covers every pair of
        neighbouring cells exactly once.
        """
        offsets = [(dx, dy, dz)
                   for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                   if (dx, dy, dz) > (0, 0, 0)]       # lexicographic: 13 offsets
        nx, ny, nz = self.division[0], self.division[1], self.division[2]
        table = np.full((self.n_cells, 13), -1, dtype=np.intc)
        for c in range(self.n_cells):
            ix, iy, iz = c % nx, (c // nx) % ny, c // (nx * ny)
            for k, (dx, dy, dz) in enumerate(offsets):
                jx, jy, jz = ix + dx, iy + dy, iz + dz
                if self.is_periodic:
                    jx, jy, jz = jx % nx, jy % ny, jz % nz
                elif not (0 <= jx < nx and 0 <= jy < ny and 0 <= jz < nz):
                    continue
                table[c, k] = jx + jy * nx + jz * nx * ny
        return table

    cdef inline int cell_of(self, double x, double y, double z) noexcept nogil:
        """
        Flat index of the cell containing the point (x, y, z).
        Periodic: the point is wrapped into the box first.
        Non-periodic: points outside the box go to the nearest boundary cell.
        """
        cdef int ix = self._axis_index(x, 0)
        cdef int iy = self._axis_index(y, 1)
        cdef int iz = self._axis_index(z, 2)
        return ix + iy * self.division[0] + iz * self.division[0] * self.division[1]

    cdef inline int _axis_index(self, double x, int d) noexcept nogil:
        cdef int i
        if self.is_periodic:
            x = x - floor(x / self.image_size[d]) * self.image_size[d]
        i = <int>floor(x / self.cell_width[d])
        if i < 0:
            i = 0
        if i > self.division[d] - 1:   # also catches x == image_size from rounding
            i = self.division[d] - 1
        return i

    cpdef void build(self, double[:, ::1] pos) noexcept:
        """
        Sorts all balls into their cells. Called once per packing step,
        after the positions have changed.
        
        :param pos: double[n_balls, 3]
            ball centres (FiberArrays.pos)
        """
        cdef int i, c
        with nogil:
            self.head[:] = -1
            for i in range(pos.shape[0]):
                c = self.cell_of(pos[i, 0], pos[i, 1], pos[i, 2])
                self.next[i] = self.head[c]    # put ball i in front of the cell's list
                self.head[c] = i