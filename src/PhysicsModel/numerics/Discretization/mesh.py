"""
Uniform structured meshes.

Pure geometry of the grid: no knowledge of what the domain physically is.
"""

import numpy as np


class UniformMeshPseudo2D:
    """Uniform pseudo-2D mesh on the rectangle `[0, Lx] x [0, Ly]`.

    The two directions are discretized differently, because they are
    typically solved differently: the `x` direction is meant to be marched
    cell by cell, so `x` holds its `Nx + 1` cell faces, while the `y`
    direction is meant to be solved implicitly node by node, so `y` holds
    its `Ny` nodes. Every `x` cell owns its own copy of the `y` line.

    The mesh is created from its spacings only; the domain size is set
    afterwards with `build(Lx, Ly)`, typically by the model that knows the
    geometry. Until then `Nx`, `Ny`, `x` and `y` are not available.
    """

    def __init__(self, dx, dy=None, Lx=None, Ly=None, lumped=False):
        """Define the mesh spacings (and optionally build it right away).

        Args:
            dx (float): Target `x` spacing. The realized spacing divides
                `Lx` evenly.
            dy (float): Distance between neighbouring `y` nodes. Ignored
                (and may be omitted) when `lumped` is True.
            Lx (float): Domain length in the `x` (marching) direction; if
                given together with `Ly`, the mesh is built immediately.
            Ly (float): Domain length in the `y` (implicit) direction.
            lumped (bool): If True, the `y` direction is a single node at
                `y = 0` whose cell spans the whole `[0, Ly]`, i.e. `Ny = 1`
                and `dy = Ly` (lumped capacitance).
        """
        if dy is None and not lumped:
            raise ValueError("dy is required unless lumped=True")
        self.dx_target = dx
        self.dy_target = dy
        self.lumped = lumped
        if Lx is not None and Ly is not None:
            self.build(Lx, Ly)

    def build(self, Lx, Ly):
        """Size the mesh to the domain `[0, Lx] x [0, Ly]`.

        Can be called again for another domain; the target spacings given at
        construction are reused.

        Args:
            Lx (float): Domain length in the `x` (marching) direction.
            Ly (float): Domain length in the `y` (implicit) direction.

        Returns:
            UniformMeshPseudo2D: The mesh itself.
        """
        self.Lx = Lx
        self.Ly = Ly

        # x direction: cells, addressed by their faces.
        self.Nx = max(1, round(Lx / self.dx_target))
        self.dx = Lx / self.Nx
        self.x = np.linspace(0.0, Lx, self.Nx + 1)

        # y direction: nodes.
        if self.lumped:
            # One node, owning the whole y extent.
            self.dy = Ly
            self.Ny = 1
            self.y = np.zeros(1)
            return self

        self.dy = self.dy_target
        self.Ny = int(Ly / self.dy) + 1
        self.y = np.linspace(0.0, Ly, self.Ny)
        return self

    def left(self):
        """Return the first `y` node index (at `y = 0`).

        Returns:
            int: Index of the first node.
        """
        return 0

    def right(self):
        """Return the last `y` node index (at `y = Ly`).

        Returns:
            int: Index of the last node.
        """
        return self.Ny - 1

    def interior_indices(self):
        """Return all interior `y` node indices.

        Returns:
            numpy.ndarray: Integer array of interior node indices.
        """
        return np.arange(1, self.Ny - 1)
