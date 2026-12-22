"""Finds the Strava segments that run along a separated path.

Strava and Brussels Mobility draw the same street slightly differently. A
segment is therefore matched to a path when enough of its length lies within a
buffer around the path and both run in about the same direction. How well a
selection covers the paths is scored in cells of 1 km. Where the score is too
low, other settings are tried.
"""

import dataclasses

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from src import config
from src import geospatial_utilities

BUFFERS_M = (1, 2, 4, 8, 12, 16, 20)
MIN_RATIOS = (0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
MAX_ANGLES_DEG = (2, 4, 6, 8, 10, 12, 16, 20, 25, 30, 35, 40, 50, 60, 70, 80)
SIGMAS_M = (4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20)
SCORES = ("precision_pct", "recall_pct", "f1_score")

# Room for small position errors in both sources.
TOLERANCE_M = 1
SAMPLE_SPACING_M = 1
# Metres over which the weight of a point falls off beyond sigma.
WEIGHT_DECAY_M = 2.0
# Segments per quarter circle, as in the buffers of shapely geometries.
QUAD_SEGMENTS = 16


@dataclasses.dataclass(frozen=True)
class Settings:
    """Settings that decide whether a segment matches a path."""

    buffer_m: float
    min_ratio: float
    max_angle_deg: float


def _single_lines(geometries: gpd.GeoSeries) -> np.ndarray:
    """Splits geometries into LineStrings and drops everything else."""
    parts = shapely.get_parts(geometries.to_numpy())
    return parts[shapely.get_type_id(parts) == shapely.GeometryType.LINESTRING]


def _buffer(lines: np.ndarray, distance_m: float) -> np.ndarray:
    """Draws a zone with round ends around each line."""
    return shapely.buffer(lines, distance_m, quad_segs=QUAD_SEGMENTS)


@dataclasses.dataclass(frozen=True)
class Pairs:
    """Segments and paths that lie close enough together to compare.

    Attributes:
        edges: Segment of each pair.
        paths: Path of each pair.
        edge_index: Position of the segment of each pair.
        edge_count: Number of segments, including those without any pair.
        angles_deg: Angle between the segment and the path.
    """

    edges: np.ndarray
    paths: np.ndarray
    edge_index: np.ndarray
    edge_count: int
    angles_deg: np.ndarray

    def overlap(self, buffer_m: float) -> tuple[np.ndarray, np.ndarray]:
        """Compares the pairs for one buffer size.

        Args:
            buffer_m: Size of the buffer around segments and paths.

        Returns:
            The share of the segment that lies along the path, and whether the
            segment comes close to any path at all.
        """
        zones = _buffer(self.paths, buffer_m + TOLERANCE_M)
        lengths = shapely.length(shapely.intersection(self.edges, zones))
        ratios = lengths / shapely.length(self.edges)
        edge_zones = shapely.buffer(
            self.edges,
            buffer_m,
            quad_segs=QUAD_SEGMENTS,
            cap_style="flat",
        )
        touches = shapely.intersects(
            _buffer(self.paths, TOLERANCE_M), edge_zones
        )
        is_close = np.zeros(self.edge_count, dtype=bool)
        is_close[self.edge_index[touches]] = True
        return ratios, is_close

    def matches(
        self,
        ratios: np.ndarray,
        is_close: np.ndarray,
        min_ratio: float,
        max_angle_deg: float,
    ) -> np.ndarray:
        """Decides per segment whether it matches one of its paths.

        Args:
            ratios: First output of `overlap`.
            is_close: Second output of `overlap`.
            min_ratio: Smallest share of the segment along the path.
            max_angle_deg: Largest angle between segment and path.

        Returns:
            One flag per segment.
        """
        fits = (ratios >= min_ratio) & (self.angles_deg <= max_angle_deg)
        matched = np.zeros(self.edge_count, dtype=bool)
        matched[self.edge_index[fits]] = True
        return matched & is_close


def find_pairs(edges: gpd.GeoSeries, paths: gpd.GeoSeries) -> Pairs:
    """Finds all segments and paths within reach of the largest buffer."""
    edge_lines = edges.to_numpy()
    path_lines = _single_lines(paths)
    reach = _buffer(edge_lines, max(BUFFERS_M) + TOLERANCE_M)
    edge_index, path_index = shapely.STRtree(path_lines).query(reach)
    paired_edges, paired_paths = edge_lines[edge_index], path_lines[path_index]
    return Pairs(
        edges=paired_edges,
        paths=paired_paths,
        edge_index=edge_index,
        edge_count=len(edge_lines),
        angles_deg=geospatial_utilities.angle_between(
            geospatial_utilities.bearings(paired_edges),
            geospatial_utilities.bearings(paired_paths),
        ),
    )


def match_edges(
    edges: gpd.GeoSeries, paths: gpd.GeoSeries, settings: Settings
) -> np.ndarray:
    """Finds the segments that run along a path.

    Args:
        edges: Strava segments.
        paths: Separated paths.
        settings: When a segment counts as running along a path.

    Returns:
        One flag per segment.
    """
    pairs = find_pairs(edges, paths)
    ratios, is_close = pairs.overlap(settings.buffer_m)
    return pairs.matches(
        ratios, is_close, settings.min_ratio, settings.max_angle_deg
    )


def sample_points(lines: shapely.Geometry) -> np.ndarray:
    """Places a point every metre along a (Multi)LineString."""
    parts = shapely.get_parts(lines)
    counts = np.ceil(shapely.length(parts) / SAMPLE_SPACING_M).astype(int)
    distances = np.concatenate([np.arange(count) for count in counts])
    return shapely.line_interpolate_point(
        np.repeat(parts, counts), distances * SAMPLE_SPACING_M
    )


def weights(distances_m: np.ndarray, sigma_m: float) -> np.ndarray:
    """Weighs points: 1 up to sigma, then falling off like a bell curve."""
    excess = np.maximum(distances_m - sigma_m, 0)
    return np.exp(-0.5 * (excess / WEIGHT_DECAY_M) ** 2)


def _f1(precision: float, recall: float) -> float:
    """Combines precision and recall in one score."""
    total = precision + recall
    return 2 * precision * recall / total if total else 0.0


@dataclasses.dataclass(frozen=True)
class Distances:
    """Distances between a selection of segments and the paths, in metres."""

    from_selection: np.ndarray
    from_paths: np.ndarray

    def scores(self, sigma_m: float) -> dict[str, float]:
        """Scores how well the selection and the paths cover each other."""
        precision = weights(self.from_selection, sigma_m).mean()
        recall = weights(self.from_paths, sigma_m).mean()
        return dict(
            zip(
                SCORES,
                (precision, recall, _f1(precision, recall)),
                strict=True,
            )
        )


def measure_distances(
    selection: gpd.GeoSeries, paths: gpd.GeoSeries
) -> Distances:
    """Measures from each metre of the selection to the paths and back."""
    selected, target = selection.unary_union, paths.unary_union
    shapely.prepare([selected, target])
    return Distances(
        from_selection=shapely.distance(sample_points(selected), target),
        from_paths=shapely.distance(sample_points(target), selected),
    )


@dataclasses.dataclass(frozen=True)
class Cell:
    """The segments and paths inside one cell of the grid."""

    edges: gpd.GeoSeries
    paths: gpd.GeoSeries


def cut_cell(
    cell: shapely.Geometry, edges: gpd.GeoDataFrame, paths: gpd.GeoDataFrame
) -> Cell:
    """Cuts out the part of the segments and paths inside a cell."""
    nearby_edges = edges.geometry.iloc[
        np.sort(edges.sindex.query(cell, predicate="intersects"))
    ]
    nearby_paths = paths.geometry.iloc[
        np.sort(paths.sindex.query(cell, predicate="intersects"))
    ]
    clipped = nearby_edges.clip(cell).explode(index_parts=False)
    is_line = clipped.geom_type == "LineString"
    return Cell(edges=clipped[is_line], paths=nearby_paths.clip(cell))


def make_grid(
    region: gpd.GeoDataFrame, paths: gpd.GeoDataFrame, min_length_m: float = 10
) -> gpd.GeoDataFrame:
    """Cuts the region into cells and flags those that contain paths."""
    grid = gpd.GeoDataFrame(
        geometry=geospatial_utilities.split_in_cells(region), crs=region.crs
    )
    inside = grid.intersection(paths.unary_union)
    grid["infrastructure"] = inside.length > min_length_m
    return grid


def score_grid(
    grid: gpd.GeoDataFrame,
    edges: gpd.GeoDataFrame,
    selected: np.ndarray,
    paths: gpd.GeoDataFrame,
    sigma_m: float,
) -> pd.DataFrame:
    """Scores a selection of segments in every cell with paths."""
    selection = edges[selected]
    scores = {}
    for index, geometry in grid.geometry.items():
        cell = cut_cell(geometry, selection, paths)
        if len(cell.edges) and len(cell.paths):
            scores[index] = measure_distances(cell.edges, cell.paths).scores(
                sigma_m
            )
    return pd.DataFrame.from_dict(scores, orient="index").reindex(grid.index)


def load_ranked_settings(sigma_m: int) -> list[Settings]:
    """Loads the settings for the whole region, best score first."""
    path = config.MATCHING_DIR / f"edge_infra_match_sigma{sigma_m}.csv"
    table = pd.read_csv(path)
    ranked = table.nlargest(len(table), "f1_score_clippedgauss")
    return [
        Settings(row.buffer_value_m, row.min_ratio, row.max_angle_deg)
        for row in ranked.itertuples()
    ]


@dataclasses.dataclass(frozen=True)
class CellResult:
    """The first match of a cell that scores well enough."""

    sigma_m: int
    edge_index: pd.Index
    scores: dict[str, float]


def refine_cell(
    cell: Cell, settings_per_sigma: dict[int, list[Settings]], min_score: float
) -> CellResult | None:
    """Matches one cell, allowing more distance until the score suffices.

    Many settings select the same segments. The distances of a selection are
    therefore measured once and reused.

    Args:
        cell: Segments and paths to match.
        settings_per_sigma: Settings to try for each sigma, strictest first.
        min_score: Score to exceed.

    Returns:
        The first sufficient match, or None if there is none.
    """
    pairs = find_pairs(cell.edges, cell.paths)
    overlaps, distances = {}, {}
    for sigma_m, settings in settings_per_sigma.items():
        for option in settings:
            if option.buffer_m not in overlaps:
                overlaps[option.buffer_m] = pairs.overlap(option.buffer_m)
            matched = pairs.matches(
                *overlaps[option.buffer_m],
                option.min_ratio,
                option.max_angle_deg,
            )
            if not matched.any():
                continue
            key = matched.tobytes()
            selection = cell.edges[matched]
            if key not in distances:
                distances[key] = measure_distances(selection, cell.paths)
            scores = distances[key].scores(sigma_m)
            if scores["f1_score"] > min_score:
                return CellResult(sigma_m, selection.index, scores)
    return None
