import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from pyproj import Transformer


def load_station_data(
    configuration, verbose: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    A data loader for meteoswiss stations data and metadata
    Inputs:
    ---
    - config : a config dict containing the data loading options
    - verbose : verbosity, boolean, default to False
    Outputs:
    ---
    - df : pandas dataframe containing the stations data properly formatted
    - metadata : pandas dataframe of the stations metadata
    """
    # ============================
    # Metadata
    # ============================
    config = configuration["PRECIP_DATA"]

    meta_data_list: list[pd.DataFrame] = []
    if config["smn-precip"]:
        md = pd.read_csv(
            f"{config['data_folder']}ogd-smn-precip_meta_stations.csv",
            sep=";",
            encoding="windows-1252",
        )
        md["network"] = "smn-precip"
        meta_data_list.append(md)
    if config["smn"]:
        md = pd.read_csv(
            f"{config['data_folder']}ogd-smn_meta_stations.csv",
            sep=";",
            encoding="windows-1252",
        )
        md["network"] = "smn"
        meta_data_list.append(md)
    meta_data = pd.concat(meta_data_list).reset_index(drop=True)

    mask = np.ones(len(meta_data), dtype=bool)

    if len(config["lat_range"]) > 0:
        mask = (
            mask
            & (meta_data.station_coordinates_wgs84_lat >= config["lat_range"][0])
            & (meta_data.station_coordinates_wgs84_lat < config["lat_range"][1])
        )
    if len(config["lon_range"]) > 0:
        mask = (
            mask
            & (meta_data.station_coordinates_wgs84_lon >= config["lon_range"][0])
            & (meta_data.station_coordinates_wgs84_lon < config["lon_range"][1])
        )

    if verbose:
        print("Loaded metadata successfully")

    stations = meta_data.loc[mask, "station_abbr"].tolist()

    if len(config["stations"]) > 0:
        stations = config["stations"]
    # ============================
    # Load the data
    # ============================
    # 1. read the dataset file architecture
    dataset = ds.dataset(
        f"{config['data_folder']}partitioned_parquets/{config['res']}/",
        partitioning="hive",
    )  #  hive very important here since we partiontioned the dataset

    # 2. load only the data that we want
    if verbose:
        print("Loading the precip data...")
    df = dataset.to_table(
        columns=config["variables"], filter=ds.field("station_abbr").isin(stations)
    ).to_pandas()
    if verbose:
        print("...finished")
    # 3. add the coordinates of the stations to the dataframe
    if config["merge_all_data"]:
        if verbose:
            print("merging all data...")
        df = df.merge(
            meta_data[
                [
                    "station_abbr",
                    "station_coordinates_wgs84_lon",
                    "station_coordinates_wgs84_lat",
                ]
            ],
            on="station_abbr",
            how="left",
        ).rename(
            columns={
                "station_coordinates_wgs84_lat": "lat",
                "station_coordinates_wgs84_lon": "lon",
            },
        )
        if verbose:
            print("...done")
    else:
        meta_data.rename(
            columns={
                "station_coordinates_wgs84_lat": "lat",
                "station_coordinates_wgs84_lon": "lon",
            },
            inplace=True,
        )
    # rename the time column bc reference_timestamp is annoying to type
    df.rename(columns={"reference_timestamp": "t"}, inplace=True)
    if verbose:
        print("returning the dataframes")
    return df, meta_data


def project_coords(lons: np.ndarray, lats: np.ndarray, epsg="EPSG:3857"):
    """Project lon/lat coordinates to the given epsg projection"""
    transformer = Transformer.from_crs("EPSG:4326", epsg, always_xy=True)
    xs, ys = transformer.transform(lons, lats)
    return xs, ys
