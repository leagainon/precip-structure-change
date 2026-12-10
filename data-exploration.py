from argparse import ArgumentParser

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from precip_gstat.config_reader import read_config
from precip_gstat.data_utils import load_station_data
from precip_gstat.stats_utils import fit_censored
from src.precip_gstat.viz import PARULA_COLOURS

# ================= INITIALIZATION =======================

parser = ArgumentParser()
parser.add_argument("-v", "--verbose", action="store_true")
parser.add_argument("-s", "--season", action="store_true")

args = parser.parse_args()
print(args)

verbose = False
if args.verbose:
    print("verbosity is on")
    verbose = bool(args.verbose)
if args.season:
    print("computation will be conditioned on the season")
    season = bool(args.season)
else:
    season = False
sns.set_theme(
    context="talk",
    style="ticks",
    palette="colorblind",
    rc={"axes.linewidth": 1.2, "grid.alpha": 0.3, "grid.linestyle": "--"},
)

# ================== DATA LOADING ========================
# Load the stations data:
config = read_config("config.toml")
df, metadata = load_station_data(configuration=config, verbose=verbose)
fp_out = config["OUTPUT"]["output_fp"]

precip_var = config["PRECIP_DATA"]["variables"][-1]
dry_spell = config["EVENTS"]["dry_spell"]
precip_th = config["EVENTS"]["precip_th"]
precip_res = 0.1  # the data resolution

# based on how i built my configuration reader, the timestamps are always in a column 't'
# and the name of the variable of interest must be the same as the **last** one in the "variables" field of the config file.
# -> only keep valid observations of the variable of interest
df = df[~pd.isna(df[precip_var])]

# If we want, we can condition this computation on the season:

if season:
    summer_months = [5, 6, 7, 8, 9]
    mask = df["t"].dt.month.isin(summer_months)
    df.loc[mask, "season"] = "summer"
    df.loc[~mask, "season"] = "winter"
else:
    df["season"] = "none"

# ================== DATA DISTRIBUTION ====================
for s in df["season"].unique():
    print("season:", s)

    df_s = df[df["season"] == s]
    print(
        f"The data (season {s}) has shape {df_s.shape} and the metadata has shape {metadata.shape}"
    )
    print("Data has columns", list(df_s.columns), "(with dummy index)")
    print("Description of the df:\n", df_s.describe())

    # Rainfall is strongly intermittent: lots of zeros.
    # What is the proportion of non zero amounts in our data?
    df_pos = df_s[df_s[precip_var] > 0.0]

    print(
        f"The precipitation amounts {precip_var} contain {1 - len(df_s[df_s[precip_var] > 0]) / len(df_s):.2f}% of zeros."
    )
    print(
        f"The positive precipitation amounts start at value {df_pos[precip_var].min()}"
    )

    # Time to plot the precip amount distribution:

    # Let us be careful about the bins definition:
    #  1. the gauges measure P at 0.1 resolution
    #  2. smn gauges are tipping buckets: it floors the precipitation amount
    #     (a true amount of 0.019 mm will only result in a 0.1 measurement, and the 0.9 left will either evaporate or be counted in the next event (carry-over error)...)
    # -> we will take into account the first fact, and only partially the 2nd (floor) as we cannot assess the amount of precipitation at time t propagated at t+1

    # Compute the number of tips per interval ( and apply rint to remove float noise)
    n = np.rint(df_pos[precip_var] / precip_res).astype(int)

    ## Compute the in edges in agreement with that fact that gauges floor the P amount
    ## The bins should be left-inclusive and right-exclusive, starting at 0.1 (the min observable amount)
    ## and we expect a gamma or lognormal distribution: let's define the bins on the log scale, with no bin smaller than the resolution
    ## Note: the bins will not have all the same width. First bins will only contain one tip value and the last bins will contain more tips.
    ##       so we will not look at the histogram counts but frequency or density!

    k = np.unique(
        np.round(np.geomspace(1, n.max() + 1, 60)).astype(int)
    )  # integer edges, last = max+1

    edges = precip_res * k
    bins = np.log10(edges)

    ## Now we can center the tips to avoid problems (ow all obs will be on the edges and it can yield floating point problems)
    ## and we convert it back to precip amounts.
    xmid = (n + 0.5) * precip_res

    ## we plot the density (h of rectangles = probability/bin_width, such that the total area is 1.)
    fig, ax = plt.subplots(figsize=(12, 7))

    sns.histplot(
        xmid,
        log_scale=True,
        bins=bins,
        stat="density",
        color=PARULA_COLOURS[1],
        label="Observed",
        ax=ax,
    )

    # Let us fit some distributions to the data with
    # a careful MLE approach taking into account the fact that data
    # is binned and starts at 0.1. i.e we want to minimze the negative loglikelihood
    # in which the terms for each class are P(n<= tips < n+1 | theta,(x>=0.1) )
    # and in logscale!!
    grid = np.geomspace(precip_res, edges[-1], 400)

    for dname, d in [("gamma", stats.gamma), ("weibull", stats.weibull_min)]:
        # fit the distribution carefully...
        f = fit_censored(n, d, precip_res)
        p = (f["shape"], 0, f["scale"])
        s0 = d.sf(precip_res, *p)  # P(P >= 0.1): truncation normaliser

        print(
            f"{dname:8s} ({f['shape']:.3f},{f['scale']:.3f}), AIC={f['aic']:.1f} ok={f['success']}"
        )
        # density of log10(P) given P >= 0.1, same units as the histogram
        (line,) = ax.plot(
            grid,
            d.pdf(grid, *p) * grid * np.log(10) / s0,
            label=f"{dname}, ({f['shape']:.2f},{f['scale']:.2f}), AIC {f['aic']:.3E}",
        )
        # model bin-averaged density
        bar = (
            (d.cdf(edges[1:], *p) - d.cdf(edges[:-1], *p))
            / s0
            / np.diff(np.log10(edges))
        )
        ax.stairs(
            bar, edges, color=line.get_color(), ls="--", lw=1
        )  # fitted on truncated data

    ax.legend()

    sns.despine()
    plt.grid()
    ax.set_ylabel(r"Probability density [decade$^{-1}$]")
    plt.xlabel("Precipitation amount [mm]")

    fp_out_ = f"{fp_out}_{precip_var}"
    if s != "none":
        fp_out_ = f"{fp_out_}_{s}"
    plt.savefig(f"{fp_out_}_pos_hist.pdf", format="pdf", dpi=500)
    plt.close()

    # plot the time series of cumulated amount of precip per year over the years
    df_s["year"] = df_s["t"].dt.year
    df_s_cum = (
        df_s[["year", "station_abbr", precip_var]]
        .groupby(["station_abbr", "year"])
        .sum()
    )
    df_s_cum = df_s_cum.reset_index(level="year")
    for station in df_s_cum.index.unique():
        # plot the cumulated precip amounts per station and per year
        plt.figure(figsize=(13, 7))
        sns.lineplot(
            df_s_cum[df_s_cum.index == station],
            x="year",
            y=precip_var,
            marker="o",
        )
        plt.xlabel("Year")
        plt.ylabel(f"{precip_var} [mm]")
        sns.despine()
        plt.grid()
        str_out = precip_var
        if s != "none":
            str_out = f"{str_out}_{s}"
        plt.savefig(
            f"output/ts_stations/yearly/{station}_{str_out}.pdf", format="pdf", dpi=500
        )
        plt.close()

    # Plot the mean duration of consecutive records of precip
    df_s = df_s.sort_values(by=["station_abbr", "t"]).copy()
    # Identify precipitation events
    df_s["P"] = df_s[precip_var] > precip_th
    # Identify groups of consecutive precipitation events
    # with the logic of incrementing a number only when False are encountered: all non zero P consecutive
    # timesteps will have the same identifier "event_idx"
    df_s["event_idx"] = (~df_s["P"]).groupby(df_s["station_abbr"]).cumsum()

    # and now we can filter these consecutive non zero blocks, and measure the
    # duration they have.
    event_duration = (
        df_s[df_s["P"]]
        .groupby(["station_abbr", "event_idx"])["t"]
        .agg(lambda x: x.max() - x.min())
    ).to_frame("d")
    event_duration["mins"] = event_duration["d"].dt.total_seconds().div(60).astype(int)
    print(
        f"mean duration of consecutive non zero measurements is: {event_duration['d'].mean()}"
    )

    d_min = 60
    d_max = event_duration["mins"].max()

    bins = np.log10(np.linspace(d_min, d_max, int((d_max - d_min) / 60 + 1)))
    event_duration["m_mid"] = event_duration["mins"] + 30

    plt.figure(figsize=(12, 7))
    sns.histplot(
        event_duration,
        x="m_mid",
        bins=bins,
        color=PARULA_COLOURS[1],
        stat="density",
        log_scale=True,
    )
    plt.xlabel(
        f"Duration of consecutive recordings of {precip_var}>{precip_th} [minutes]"
    )
    plt.grid()
    sns.despine()
    plt.ylabel("Density")
    plt.tight_layout()
    plt.savefig(f"{fp_out_}_event_duration.pdf", format="pdf", dpi=500)
