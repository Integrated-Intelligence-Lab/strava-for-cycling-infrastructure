# %%
from scipy.spatial import Voronoi
import numpy as np
from src.geospatial_utilities import voronoi_finite_polygons_2d
from src.loading_datasets import loading_bike_counters, loading_brussels_shape
import os
# Load environment variables
from dotenv import load_dotenv
load_dotenv()
DATA_PATH = os.getenv("DATA_PATH")
SAVE_PATH = os.getenv("RESULTS_PATH")
import matplotlib.pyplot as plt
from shapely.geometry import Polygon

plt.style.use('thesis_b5')
full_width_inch, full_height_inch = plt.rcParams['figure.figsize']
LABEL_OFFSET_DISTANCE = 500.0
LABEL_SIDE_NUDGE_DISTANCE = 450.0


bike_counters_gpd = loading_bike_counters()

#We create an array containing the coordinates of the counters. From this list we can create the Voronoi tessalation of the space
bike_counters_locations_array =  np.array(bike_counters_gpd.geometry.apply(lambda geom: [geom.x, geom.y] if geom else [None, None]).tolist())
bike_counters_locations_array_vor = Voronoi(bike_counters_locations_array)

bcwl_vor_regions, bcwl_vor_vertices = voronoi_finite_polygons_2d(bike_counters_locations_array_vor)

np.save(f'{DATA_PATH}/brussels/voronoi_vertices_counterbased.npy',bcwl_vor_vertices)
bike_counters_gpd["voronoi_region"] = bcwl_vor_regions

# Vertices is one long list of the coordinates of the vertices between voronoi regions. The bcwl_vor_regions contains, for each region,
# a list of indices used to index bcwl_vor_vertices in order to draw the outlines of the region. The order of regions is the same as the 
# order of the bike counters when iterating through the bike_counters_with_locations dataframe.

# %%
brussels_region_shape, _ = loading_brussels_shape()

minx, miny, maxx, maxy = brussels_region_shape.total_bounds


fig_voronoi_brussels, ax_voronoi_brussels = plt.subplots(figsize = (full_width_inch/2.5,full_width_inch/2.5))
_ = brussels_region_shape.plot(ax=ax_voronoi_brussels, color='#F7F9FA', edgecolor='black',linewidth = 0.1) # Brussels municipalities

fig_voronoi_brussels.patch.set_facecolor("#F7F9FA")  # entire figure / canvas
"""
for row in bike_counters_gpd.iterrows():
    #Plot the regions    
    region = row[1]["voronoi_region"]
    polygon = bcwl_vor_vertices[region]
    geometrical_polygon = Polygon(polygon)
    #Plot the counters
    ax_voronoi_brussels.plot(*geometrical_polygon.exterior.xy,color = 'red',linewidth = 0.2)
    ax_voronoi_brussels.fill(*zip(*polygon), alpha=0.4,color = '#F7F9FA')

    point = row[1]["geometry"]
    point_x, point_y = point.coords[0]
    ax_voronoi_brussels.plot(point_x, point_y, 'o', color='blue',markersize =1.5)  # Bike counter locations
    center_polygon = geometrical_polygon.centroid
    
    # Move labels away from the point while keeping them inside the same Voronoi region.
    direction = np.array([center_polygon.x - point_x, center_polygon.y - point_y])
    direction_norm = np.linalg.norm(direction)
    if direction_norm > 0:
        # Use a fixed shift toward the interior of the Voronoi region.
        offset = min(LABEL_OFFSET_DISTANCE, 0.8 * direction_norm)
        label_x, label_y = np.array([point_x, point_y]) + (direction / direction_norm) * offset
    else:
        label_x, label_y = point_x, point_y

    counter_id = row[1]["id"]
    if counter_id in [13,16,12]:
        label_x -= LABEL_SIDE_NUDGE_DISTANCE
    elif counter_id == 9:
        label_x += LABEL_SIDE_NUDGE_DISTANCE
    elif counter_id == 17:
        label_y -= 350
    elif counter_id == 18:
        label_y += 290
    elif counter_id == 10:
        label_x -= 150

    ax_voronoi_brussels.text(label_x, label_y, row[1]["id"], fontsize=7, ha='center', va='center')
    """
_ = ax_voronoi_brussels.set_xlim(minx-150,maxx+150)
_ = ax_voronoi_brussels.set_ylim(miny-150,maxy+150)

_ = ax_voronoi_brussels.set_xticks([])
_ = ax_voronoi_brussels.set_yticks([])

_ = [i.set_linewidth(0.1) for i in ax_voronoi_brussels.spines.values()]

_ = ax_voronoi_brussels.spines['top'].set_visible(False)
_ = ax_voronoi_brussels.spines['right'].set_visible(False)
_ = ax_voronoi_brussels.spines['bottom'].set_visible(False)
_ = ax_voronoi_brussels.spines['left'].set_visible(False)

fig_voronoi_brussels.subplots_adjust(bottom=0.0, top=1.0, right=0.99,left=0.01)
fig_voronoi_brussels.savefig(f'{SAVE_PATH}/figures/main/TEST_figure_1_voronoi_regions_bike_counters.png',dpi=300)

