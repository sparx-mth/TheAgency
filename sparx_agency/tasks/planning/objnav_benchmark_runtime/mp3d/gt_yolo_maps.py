"""Evaluator-only spatial measurements, in the same world ENU metres for every start."""
from dataclasses import dataclass

import numpy as np

from sparx_agency.tasks.planning.objnav_benchmark_runtime.habitat.stair_connectors import floor_levels, triangles


@dataclass
class HouseGrid:
    origin: np.ndarray        # ENU x,y of lower-left cell edge
    cell: float
    heights: np.ndarray       # ascending physical storeys, not episode-local floor IDs
    mask: np.ndarray          # [storey, north, east], cell centre intersects a navmesh triangle

    def floor(self, z):
        return np.searchsorted((self.heights[:-1] + self.heights[1:]) / 2, z)

    @classmethod
    def from_mesh(cls, vertices, cell):
        tris = triangles(vertices)  # Habitat x,y(up),z
        levels = floor_levels(tris)
        if not levels:
            raise ValueError('No area-supported storey in this scene navmesh')
        xy = -tris[:, :, [2, 0]]
        origin = (np.floor(xy.min(axis=(0, 1)) / cell) - 1) * cell
        w, h = np.ceil((xy.max(axis=(0, 1)) - origin) / cell).astype(int) + 1
        grid = cls(origin, cell, np.array([r['height_m'] for r in levels]), np.zeros((len(levels), h, w), bool))
        # Rasterize *centres*, interpolating the stair/ramp height before assigning a storey.
        for points, zs in zip((xy-origin)/cell, tris[:, :, 1]):
            a, b, c = points
            u, v = b-a, c-a
            det = u[0]*v[1] - u[1]*v[0]
            if abs(det) < 1e-10:
                continue
            x0, y0 = np.ceil(points.min(axis=0)-.5-1e-9).astype(int)
            x1, y1 = np.floor(points.max(axis=0)-.5+1e-9).astype(int)
            yy, xx = np.mgrid[y0:y1+1, x0:x1+1]
            dx, dy = xx+.5-a[0], yy+.5-a[1]
            s, t = (dx*v[1]-dy*v[0])/det, (u[0]*dy-u[1]*dx)/det
            ok = (s >= -1e-9) & (t >= -1e-9) & (s+t <= 1+1e-9)
            z = zs[0] + s[ok]*(zs[1]-zs[0]) + t[ok]*(zs[2]-zs[0])
            grid.mask[grid.floor(z), yy[ok], xx[ok]] = True
        if not grid.mask.any():
            raise ValueError('Grid resolution leaves no navigable cells')
        return grid

    def traffic(self, poses):
        """Count the start and subsequent cell entries, not frames spent turning or standing."""
        poses = np.asarray(poses, dtype=float)
        if poses.ndim != 2 or poses.shape[1] != 3 or not np.isfinite(poses).all() or not len(poses):
            raise ValueError('Expected a nonempty world xyz trajectory')
        x, y = np.floor((poses[:, :2]-self.origin)/self.cell).astype(int).T
        if x.min() < 0 or y.min() < 0 or x.max() >= self.mask.shape[2] or y.max() >= self.mask.shape[1]:
            raise ValueError('Trajectory outside the common navmesh bounds; check the coordinate frame')
        ids = np.ravel_multi_index((self.floor(poses[:, 2]), y, x), self.mask.shape)
        entries = ids[np.r_[True, ids[1:] != ids[:-1]]]
        counts = np.bincount(entries, minlength=self.mask.size).reshape(self.mask.shape)
        return counts, np.maximum(counts-1, 0)  # subtract first entry *per episode*, before aggregation

    def coverage(self, journal, floors, cutoff):
        """Percent of whole-house navmesh centres ever observed free by a decision, inclusive.

        Each delta uses that observation's atlas elevations. The policy grid is centred on the
        spawn, not on our house grid; sample at common cell centres rather than adding areas.
        """
        origin, res = journal['origin'], float(journal['resolution_m'])
        shape = tuple(journal['shape']); seen = np.zeros_like(self.mask)
        for slot, fid in enumerate(journal['floor_ids']):
            if fid < 0:
                continue
            prefix = 'slot_%d_observed_' % slot
            if prefix+'steps' not in journal:
                prefix = 'slot_%d_grid_' % slot
            steps, offsets, indices, values = (journal[prefix+k] for k in ('steps','offsets','index','values'))
            free = {}
            for k, step in enumerate(steps):
                if step > cutoff:
                    break
                part = slice(offsets[k], offsets[k+1]); added = indices[part][values[part] == 0]
                if not len(added):
                    continue
                if not 0 <= step < len(floors) or int(fid) not in floors[int(step)]:
                    raise ValueError(f'No physical floor binding for map {fid} at decision {step}')
                level = self.floor(floors[int(step)][int(fid)])
                if level not in free:
                    free[level] = np.zeros(np.prod(shape), bool)
                free[level][added] = True
            for level, local in free.items():
                yy, xx = np.nonzero(self.mask[level]); points = self.origin + (np.column_stack((xx, yy))+.5)*self.cell
                x, y = np.floor((points-origin)/res).astype(int).T
                ok = (x >= 0) & (y >= 0) & (x < shape[1]) & (y < shape[0])
                seen[level, yy[ok], xx[ok]] |= local[y[ok]*shape[1]+x[ok]]
        return 100 * np.count_nonzero(seen) / self.mask.sum()
