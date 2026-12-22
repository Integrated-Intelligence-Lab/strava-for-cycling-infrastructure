from shapely.ops import nearest_points
from tqdm import tqdm
from shapely import LineString, Polygon
import numpy as np
import math

def find_closest_segment(point, line_segments):
    min_distance = float('inf')
    closest_segment = None
    for idx, line in tqdm(line_segments.iterrows()):
        nearest_point = nearest_points(point, line.geometry)[1]
        distance = point.distance(nearest_point)
        if distance < min_distance:
            min_distance = distance
            closest_segment = idx
    return closest_segment

def voronoi_finite_polygons_2d(vor, radius=None):
    """
    Reconstruct infinite voronoi regions in a 2D diagram to finite
    regions.

    Parameters
    ----------
    vor : Voronoi
        Input diagram
    radius : float, optional
        Distance to 'points at infinity'.

    Returns
    -------
    regions : list of tuples
        Indices of vertices in each revised Voronoi regions.
    vertices : list of tuples
        Coordinates for revised Voronoi vertices. Same as coordinates
        of input vertices, with 'points at infinity' appended to the
        end.

    """

    if vor.points.shape[1] != 2:
        raise ValueError("Requires 2D input")

    new_regions = []
    new_vertices = vor.vertices.tolist()

    center = vor.points.mean(axis=0)
    if radius is None:
        radius = vor.points.ptp().max()

    # Construct a map containing all ridges for a given point
    all_ridges = {}
    for (p1, p2), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices):
        all_ridges.setdefault(p1, []).append((p2, v1, v2))
        all_ridges.setdefault(p2, []).append((p1, v1, v2))

    # Reconstruct infinite regions
    for p1, region in enumerate(vor.point_region):
        vertices = vor.regions[region]

        if all(v >= 0 for v in vertices):
            # finite region
            new_regions.append(vertices)
            continue

        # reconstruct a non-finite region
        ridges = all_ridges[p1]
        new_region = [v for v in vertices if v >= 0]

        for p2, v1, v2 in ridges:
            if v2 < 0:
                v1, v2 = v2, v1
            if v1 >= 0:
                # finite ridge: already in the region
                continue

            # Compute the missing endpoint of an infinite ridge

            t = vor.points[p2] - vor.points[p1] # tangent
            t /= np.linalg.norm(t)
            n = np.array([-t[1], t[0]])  # normal

            midpoint = vor.points[[p1, p2]].mean(axis=0)
            direction = np.sign(np.dot(midpoint - center, n)) * n
            far_point = vor.vertices[v2] + direction * radius

            new_region.append(len(new_vertices))
            new_vertices.append(far_point.tolist())

        # sort region counterclockwise
        vs = np.asarray([new_vertices[v] for v in new_region])
        c = vs.mean(axis=0)
        angles = np.arctan2(vs[:,1] - c[1], vs[:,0] - c[0])
        new_region = np.array(new_region)[np.argsort(angles)]

        # finish
        new_regions.append(new_region.tolist())

    return new_regions, np.asarray(new_vertices)

def bearing(line: LineString) -> float:
    """Return bearing in degrees, wrapped to 0-180 (parallel direction)."""
    x0, y0 = line.coords[0]
    x1, y1 = line.coords[-1]
    ang = math.degrees(math.atan2(y1 - y0, x1 - x0)) % 180
    return ang                  # 0° = E/W, 90° = N/S

def angle_diff(a, b):
    """Smallest absolute difference of two bearings (0-90 °)."""
    d = abs(a - b) % 180
    return 180 - d if d > 90 else d


def create_polysplit_region(region,polygon_size = 1000):
    # Get the bounding box of the region
    xmin, ymin, xmax, ymax = region.total_bounds

    # Set the desired grid cell size (in the same units as the CRS, e.g., meters)
    grid_size = polygon_size

    # Build grid cells and clip them by the Brussels region
    polys = []
    region_union = region.unary_union
    x_coord = xmin
    while x_coord < xmax:
        y_coord = ymin
        while y_coord < ymax:
            cell = Polygon([
                (x_coord, y_coord),
                (x_coord + grid_size, y_coord),
                (x_coord + grid_size, y_coord + grid_size),
                (x_coord, y_coord + grid_size)
            ])
            cell_clipped = cell.intersection(region_union)
            if not cell_clipped.is_empty:
                polys.append(cell_clipped)
            y_coord += grid_size
        x_coord += grid_size
    return polys  

def top30_strokes_iterative(
        edges_full,
        n_start: int = 300,
        n_step: int = 100,
        length_min: float = 250,
        max_iter: int = 20,
        verbose: bool = True,
        return_candidates: bool = False,
):
    """
    Iteratively adds the next `n_step` most-trafficked edges, rebuilds COINS strokes,
    and stops when the 30 busiest >= length_min strokes are stable.

    Parameters
    ----------
    edges_full : GeoDataFrame
        Strava edges with an `edge_uid` and a `strava_trips` column.
    return_candidates : bool
        If True, also return all strokes built in the final iteration
        (with their length and median trips), e.g. for plotting. The number
        of edges used in that iteration is stored in `.attrs["n_edges"]`.

    Returns
    -------
    strokes_gdf : GeoDataFrame
        Geometry + attributes of the final top-30 strokes.
    edges_gdf   : GeoDataFrame
        All edges that belong to those strokes (complete geometry).
    candidate_strokes_gdf : GeoDataFrame, optional
        All strokes of the final iteration (only if `return_candidates`).
    """
    import momepy

    # 0 ── prepare a view of edges sorted by volume
    edges_sorted = edges_full.sort_values("strava_trips", ascending=False).reset_index(drop=True)

    # book-keeping
    prev_top_ids = set()
    used_n = n_start
    count = 0
    for it in tqdm(range(1, max_iter + 1)):
        candidate_edges = edges_sorted.head(used_n).copy()

        # 1 ── build strokes on current subset
        coins = momepy.COINS(candidate_edges, angle_threshold=160)
        candidate_edges["stroke_index"] = coins.stroke_attribute().values
        stroke_gdf = coins.stroke_gdf()
        stroke_gdf["length"] = stroke_gdf.length

        # 2 ── aggregate traffic per stroke + filter by length
        stroke_stats = (
            candidate_edges.groupby("stroke_index")["strava_trips"]
                           .median()
                           .to_frame("median_total_strava_trips")
                           .join(stroke_gdf["length"])
        )
        top30 = (stroke_stats.query(f"length > {length_min}")
                             .nlargest(30, "median_total_strava_trips"))

        top_ids = set(top30.index)

        if verbose:
            print(f"iter {it:>2}: edges = {used_n:>4}  "
                  f"unique strokes = {len(stroke_stats):>5}  "
                  f"top-30 stable = {top_ids == prev_top_ids}")

        # 3 ── stop when top set unchanged
        if top_ids == prev_top_ids:
            count += 1
        else:
            count = 0

        prev_top_ids = top_ids
        used_n += n_step                             # grow the subset and repeat
        if count >= 1:
            break

    # 4 ── once stable, pull *all* edges that belong to the final strokes
    final_edges = edges_full[edges_full.edge_uid.isin(
                     candidate_edges[candidate_edges.stroke_index.isin(top_ids)].edge_uid)
                 ].copy()
    final_edges['stroke_index'] = final_edges['edge_uid'].map(candidate_edges.set_index('edge_uid')['stroke_index'])
    final_strokes = stroke_gdf.loc[list(top_ids)].copy()
    final_strokes = final_strokes.join(
        stroke_stats.loc[list(top_ids), ["median_total_strava_trips"]]
    )

    if return_candidates:
        candidate_strokes = stroke_gdf.join(stroke_stats[["median_total_strava_trips"]])
        candidate_strokes.attrs["n_edges"] = len(candidate_edges)
        return final_strokes, final_edges, candidate_strokes
    return final_strokes, final_edges
