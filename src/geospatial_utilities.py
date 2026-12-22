"""Geometry helpers."""

import math

import geopandas as gpd
import numpy as np
from scipy import spatial
import shapely


def voronoi_finite_polygons_2d(
    voronoi: spatial.Voronoi, radius: float | None = None
) -> tuple[list[list[int]], np.ndarray]:
    """Closes the open regions at the edge of a Voronoi diagram.

    Args:
        voronoi: Two-dimensional diagram.
        radius: Distance at which open regions are closed. By default the
            extent of the points.

    Returns:
        The vertex indices of each region, in the order of the points, and the
        coordinates of all vertices.

    Raises:
        ValueError: The diagram is not two-dimensional.
    """
    if voronoi.points.shape[1] != 2:
        raise ValueError("Requires 2D input")
    if radius is None:
        radius = np.ptp(voronoi.points)
    center = voronoi.points.mean(axis=0)
    vertices = voronoi.vertices.tolist()

    ridges_per_point = {}
    for (point, other), (start, end) in zip(
        voronoi.ridge_points, voronoi.ridge_vertices, strict=True
    ):
        ridges_per_point.setdefault(point, []).append((other, start, end))
        ridges_per_point.setdefault(other, []).append((point, start, end))

    regions = []
    for point, region_index in enumerate(voronoi.point_region):
        region = voronoi.regions[region_index]
        if all(vertex >= 0 for vertex in region):
            regions.append(region)
            continue
        closed = [vertex for vertex in region if vertex >= 0]
        for other, start, end in ridges_per_point[point]:
            if start >= 0 and end >= 0:
                continue
            tangent = voronoi.points[other] - voronoi.points[point]
            tangent /= np.linalg.norm(tangent)
            normal = np.array([-tangent[1], tangent[0]])
            midpoint = voronoi.points[[point, other]].mean(axis=0)
            direction = np.sign(np.dot(midpoint - center, normal)) * normal
            known = voronoi.vertices[max(start, end)]
            closed.append(len(vertices))
            vertices.append((known + direction * radius).tolist())
        regions.append(_sort_around_center(closed, vertices))
    return regions, np.asarray(vertices)


def _sort_around_center(
    region: list[int], vertices: list[list[float]]
) -> list[int]:
    """Orders the vertices of a region counterclockwise."""
    corners = np.asarray([vertices[vertex] for vertex in region])
    offsets = corners - corners.mean(axis=0)
    order = np.argsort(np.arctan2(offsets[:, 1], offsets[:, 0]))
    return np.array(region)[order].tolist()


def bearings(lines: np.ndarray) -> np.ndarray:
    """Returns the direction of each line in degrees, from 0 to 180.

    Args:
        lines: Array of LineStrings.

    Returns:
        Direction from the first to the last point: 0 is east-west, 90 is
        north-south.
    """
    start, end = shapely.get_point(lines, 0), shapely.get_point(lines, -1)
    delta_x = shapely.get_x(end) - shapely.get_x(start)
    delta_y = shapely.get_y(end) - shapely.get_y(start)
    return np.degrees(np.arctan2(delta_y, delta_x)) % 180


def angle_between(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Returns the angle between directions in degrees, from 0 to 90."""
    difference = np.abs(first - second) % 180
    return np.where(difference > 90, 180 - difference, difference)


def split_in_cells(
    region: gpd.GeoDataFrame, cell_size_m: float = 1000
) -> list[shapely.Geometry]:
    """Cuts a region into square cells, clipped at its border.

    Args:
        region: Area to cut.
        cell_size_m: Side of a cell.

    Returns:
        The cells that overlap the region, column by column.
    """
    min_x, min_y, max_x, max_y = region.total_bounds
    outline = region.unary_union
    columns = math.ceil((max_x - min_x) / cell_size_m)
    rows = math.ceil((max_y - min_y) / cell_size_m)
    cells = [
        shapely.Polygon(
            [
                (min_x + column * cell_size_m, min_y + row * cell_size_m),
                (min_x + (column + 1) * cell_size_m, min_y + row * cell_size_m),
                (
                    min_x + (column + 1) * cell_size_m,
                    min_y + (row + 1) * cell_size_m,
                ),
                (min_x + column * cell_size_m, min_y + (row + 1) * cell_size_m),
            ]
        ).intersection(outline)
        for column in range(columns)
        for row in range(rows)
    ]
    return [cell for cell in cells if not cell.is_empty]
