from argparse import ArgumentParser

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from owslib.wms import WebMapService
from scipy.spatial.distance import pdist, squareform

from precip_gstat.config_reader import read_config
from precip_gstat.data_utils import load_station_data, project_coords
from precip_gstat.viz import PARULA_COLOURS

# ================ ARGUMENT PARSER ======================
parser = ArgumentParser()
parser.add_argument("-v", "--verbose", action="store_true")

args = parser.parse_args()
print(args)

verbose = False
if args.verbose:
    print("verbosity is on")
    verbose = bool(args.verbose)

# ================= INITIALIZATION =======================
sns.set_theme(
    context="talk",
    style="ticks",
    palette="colorblind",
    rc={"axes.linewidth": 1.2, "grid.alpha": 0.3, "grid.linestyle": "--"},
)

# ================== DATA LOADING ========================
# Load the stations data: am i able to load everything or not?
df, metadata = load_station_data(
    configuration=read_config("config.toml"), verbose=verbose
)

print(
    f"The data has shape {df.shape} and the metadata has shape {metadata.shape}\n > The metadata has columns: {metadata.columns} \n > The df has columns {df.columns}"
)

# ============ DESCRIPTION OF THE GAUGE NETWORK =================

# Map of the stations on a terrain map of Switzerland
md_smn = metadata[metadata["network"] == "smn"]
md_precip = metadata[metadata["network"] == "smn-precip"]

fig, ax = plt.subplots(figsize=(20, 10), subplot_kw={"projection": ccrs.PlateCarree()})

ax.scatter(
    x=md_smn["lon"],
    y=md_smn["lat"],
    s=40,
    marker="^",
    label="smn",
    c="#00FFFA",
)
ax.scatter(
    x=md_precip["lon"],
    y=md_precip["lat"],
    s=40,
    marker="^",
    label="smn-precip",
    c="#FE6100",
)

wms = WebMapService("https://wms.geo.admin.ch/", version="1.3.0")
ax.add_wms(wms, layers=["ch.swisstopo.swissalti3d-reliefschattierung"])  # type: ignore
for artist in ax.get_images():
    artist.set_rasterized(True)

gl = ax.gridlines(  # type: ignore
    crs=ccrs.PlateCarree(),
    draw_labels=True,
    linewidth=0.5,
    color="gray",
    alpha=0.3,
    linestyle="--",
)
gl.top_labels = False
gl.right_labels = False
ax.spines["geo"].set_visible(False)
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig("output/map_smn_network.pdf", dpi=500)

# Histogram of Intergauge distance on all the network
# project to Mercator
metadata["x"], metadata["y"] = project_coords(metadata.lon.values, metadata.lat.values)  # type:ignore
md_smn["x"], md_smn["y"] = project_coords(md_smn.lon.values, md_smn.lat.values)  # type:ignore

# construct the distance matrix
dists = pdist(metadata[["x", "y"]], metric="euclidean") / 1000.0  # in km
dists_smn = pdist(md_smn[["x", "y"]], metric="euclidean") / 1000.0  # in km
# display the histogram of the distances
plt.figure(figsize=(15, 8))
sns.histplot(dists, color=PARULA_COLOURS[1], label="smn+smn-precip", legend=True)
sns.histplot(dists_smn, color=PARULA_COLOURS[20], label="smn", alpha=0.7, legend=True)
plt.xlabel("Gauges interdistance [km]")
plt.ylabel("Number of pairs")
plt.grid(True, axis="y", linestyle="--", alpha=0.3)
plt.legend()
sns.despine()
plt.savefig("output/gauges_interdistances.pdf", format="pdf", dpi=500)

# Now the closest gauge
mat_dists = squareform(dists)
mat_dists_smn = squareform(dists_smn)
mat_dists[mat_dists == 0] = 1e8
mat_dists_smn[mat_dists_smn == 0] = 1e8
min_dists_smn = np.min(mat_dists_smn, axis=0)
min_dists = np.min(mat_dists, axis=0)
plt.figure(figsize=(15, 8))
sns.histplot(
    min_dists_smn,
    color=PARULA_COLOURS[20],
    label="smn",
    legend=True,
    alpha=0.7,
    element="step",
)
sns.histplot(
    min_dists,
    color=PARULA_COLOURS[1],
    label="smn + smn-precip",
    alpha=0.5,
    legend=True,
    element="step",
)

hdr_all = r"$\mathbf{\text{smn}\ +\ \text{smn-precip}}$"
hdr_smn = r"$\mathbf{\text{smn}}$"
text = (
    f"{hdr_all}:\n"
    f"Number of stations: {len(min_dists)}\n"
    f"Mean N-N distance: {np.mean(min_dists):.2f} km\n"
    f"Std of N-N distance: {np.std(min_dists):.2f} km\n\n"
    f"{hdr_smn}:\n"
    f"Number of stations: {len(min_dists_smn)}\n"
    f"Mean N-N distance: {np.mean(min_dists_smn):.2f} km\n"
    f"Std of N-N distance: {np.std(min_dists_smn):.2f} km"
)
plt.text(30, 16, text)
plt.legend()
plt.xlabel("Distance to the nearest gauge [km]")
plt.ylabel("Number of stations")
plt.grid(True, axis="y", linestyle="--", alpha=0.3)
sns.despine()
plt.savefig("output/gauge_nn_dist.pdf", format="pdf", dpi=500)

# elevation of the stations
plt.figure(figsize=(15, 10))
sns.histplot(metadata, x="station_height_masl", color=PARULA_COLOURS[20])
plt.xlabel("Station elevation [m]")
sns.despine()
plt.text(
    2600,
    66,
    f"Mean:{metadata['station_height_masl'].mean():.1f}m\nStd:{metadata['station_height_masl'].std():.1f}m",
)
plt.savefig("output/gauges_elevation.pdf", format="pdf", dpi=500)

# ============ TIME SERIES STATS ======================

# cumulative distribution of the station time series lenghts

smn_precip_infos = pd.read_csv(
    "/home/lea/Documents/Data/meteoswiss-weather-stations/ogd-smn-precip_meta_datainventory.csv",
    sep=";",
    encoding="windows-1252",
)

smn_infos = pd.read_csv(
    "/home/lea/Documents/Data/meteoswiss-weather-stations/ogd-smn_meta_datainventory.csv",
    sep=";",
    encoding="windows-1252",
)

station_info = pd.concat([smn_precip_infos, smn_infos]).reset_index(
    drop=True
)  # .set_index("station_abbr", drop=True)


station_info = station_info.merge(
    metadata[["station_abbr", "lon", "lat", "network"]], on="station_abbr"
)

station_info = station_info.reset_index(drop=False)

# convert all dates to datetime type
station_info["data_since"] = pd.to_datetime(
    station_info["data_since"], format="%d.%m.%Y %H:%M"
)
station_info["data_till"] = pd.to_datetime(
    station_info["data_till"], format="%d.%m.%Y %H:%M"
)

# we are going to loop over all the variables of interest and compute (and plot) the number of stations recording this variable over the years
fig, axes = plt.subplots(2, 1, sharex=True, figsize=(15, 15))

maxyear = 2026
minyear = 1981
for var, ax in zip(["rre150z0", "rre150h0"], axes):
    print("===============", var, "====================")
    # Filter only the variable var
    station_info_var = station_info[station_info["parameter_shortname"] == var].copy()
    print(
        f"Stations that do not have this variable at all: {
            station_info.loc[
                ~station_info['station_abbr'].isin(station_info_var['station_abbr']),
                'station_abbr',
            ].unique()
        }"
    )

    years = pd.date_range(f"{minyear}", f"{maxyear}", freq="YS")
    grid = station_info_var.merge(
        pd.DataFrame({"year": years}),
        how="cross",  # each year=one row
    )
    grid["active"] = (grid["data_since"] < grid["year"] + pd.DateOffset(years=1)) & (
        grid["data_till"].isna() | (grid["data_till"] >= grid["year"])
    )
    counts = (
        grid[grid["active"]]
        .groupby([grid["year"].dt.year, "network"], observed=False)
        .size()
        .unstack(fill_value=0)
    )
    # Let us add zeros for the years between 1981 and 2026
    # when no station recorded this variables
    missing_years = []
    for y in years:
        y = int(y.year)
        if not (y in counts.index.values):
            missing_years.append(
                pd.DataFrame({"year": [y], "smn": [0], "smn-precip": [0]}).set_index(
                    "year", drop=True
                )
            )
    if len(missing_years) > 0:
        missing_years = pd.concat(missing_years)
        counts = pd.concat([missing_years, counts])
    counts.plot(
        kind="bar", stacked=True, color=[PARULA_COLOURS[1], PARULA_COLOURS[20]], ax=ax
    )
    ax.set_ylabel("Number of stations")
    if var == "rre150z0":
        title = "Stations with time-series of 10-minute rainfall data"
    else:
        title = "Stations with time-series of 1h rainfall data"
    ax.set_title(title)
    ax.set_xlabel("Year")
    ax.grid()
    ax.legend()
plt.locator_params(axis="x", nbins=23)
plt.xticks(rotation=45)
sns.despine()
plt.savefig("output/stations_over_years.pdf")
plt.close()
