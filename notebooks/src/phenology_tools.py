"""
phenology_tools.py  --  the toolbox of Session 3 (phenology)
=============================================================
Geoprocesamiento · Maestría en Geomática · Universidad Nacional de Colombia

A small module with ONLY the functions that the Session 3 notebook
(week13_session3_phenology.ipynb) needs. They come from ts_tools.py of
Sessions 1 and 2, unchanged. Use it in the notebook with

    from src import phenology_tools as pt

and read the help of any function with  help(pt.function_name).

The phenology itself (filling and smoothing, separating seasons, the three
rules to estimate the dates) is NOT here: it is written step by step inside
the notebook, because understanding it is the aim of the session.

How this file is organised (search for the lines made of "=" signs):
    PART 1  The MODIS cube: read it from the HDF5 file, or build it once
            from Planetary Computer if the file does not exist (needs internet)
    PART 2  From a point (latitude, longitude) to the pixel of the cube
    PART 3  Trends of a series of dates: Mann-Kendall and Sen's slope
"""

# The specialised libraries (h5py, pystac_client, odc.stac, scipy) are imported
# INSIDE the functions that need them, so `import phenology_tools` works even if
# one of them is missing: you only get an error when you call that function.
import numpy as np
import pandas as pd

EPOCH = pd.Timestamp("1970-01-01")   # origin of the time axis stored in the file (CF convention)


# =============================================================================
# PART 1 · The MODIS cube: read it, or build it once
# =============================================================================

MODIS_COLLECTION = "modis-13Q1-061"
MODIS_FILL = -3000            # value of "no data" in the NDVI band of MOD13Q1 / MYD13Q1
AQUA_OFFSET_DAYS = 8          # Aqua (MYD13Q1) composites start 8 days after Terra's (MOD13Q1)

def to_days(times):
    """Convert dates into 'days since 1970-01-01' (the CF convention used in the file).

    Parameters
    ----------
    times : list or pandas.DatetimeIndex
        The dates to convert.

    Returns
    -------
    numpy array of float64: one number per date (fractions = hours of the day).
    """
    return np.asarray((pd.DatetimeIndex(times) - EPOCH) / pd.Timedelta(days=1), dtype="float64")


def from_days(days):
    """Convert 'days since 1970-01-01' back into dates (the opposite of ``to_days``).

    Parameters
    ----------
    days : numbers (list or numpy array)

    Returns
    -------
    pandas.DatetimeIndex
    """
    return pd.DatetimeIndex(EPOCH + pd.to_timedelta(np.asarray(days, dtype="float64"), unit="D")).round("s")


def save_cube_hdf5(path, cube, chunks=(48, 40, 40), attrs=None,
                   title="Sentinel-2 L2A NDVI cube (Week 8 reference cube E3)"):
    """Write the NDVI cube, its coordinates and its provenance to an HDF5 file.

    File layout:
        /                 global attributes (title, CRS, grid, decisions...)
        /x, /y            pixel-centre coordinates (metres)
        /time             days since 1970-01-01 (one value per layer)
        /ndvi             (time, y, x) float32, chunked, compressed, NaN = no data
        /provenance/...   one 1-D dataset per column of the provenance table

    Parameters
    ----------
    path : str
        Name of the file to create, e.g. "saldana_ndvi_cube.h5".
        WARNING: an existing file with this name is overwritten.
    cube : dict
        The dictionary returned by ``build_ndvi_cube``.
    chunks : tuple of 3 int, optional (default (48, 40, 40))
        Chunk shape (time, y, x). The default is designed for READING TIME
        SERIES: one chunk holds about a year of dates for 40 x 40 pixels, so a
        pixel series is read from a single chunk.
    attrs : dict, optional
        Extra global attributes to store (for example the CRS and the rules).
    title : str, optional
        A one-line description of the file, stored as the global attribute "title".

    Returns
    -------
    None. The file is written to disk.
    """
    import h5py

    ndvi = cube["ndvi"].astype("float32")
    n_t, ny, nx = ndvi.shape
    # A chunk cannot be larger than a FIXED dimension (y and x), so we cut it if needed.
    # Time can grow (maxshape None), so its chunk may be longer than today's number of dates.
    chunks = (chunks[0], min(chunks[1], ny), min(chunks[2], nx))

    with h5py.File(path, "w") as f:                       # "w" = create a new file
        # --- global attributes: what this file is and how it was made -------------
        f.attrs["title"] = title
        f.attrs["created"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
        for key, value in (attrs or {}).items():
            f.attrs[key] = value

        # --- coordinates -----------------------------------------------------------
        dx = f.create_dataset("x", data=cube["x"])
        dx.attrs["units"] = "m"
        dx.attrs["long_name"] = "x (easting) of pixel centre"
        dy = f.create_dataset("y", data=cube["y"])
        dy.attrs["units"] = "m"
        dy.attrs["long_name"] = "y (northing) of pixel centre"

        dt = f.create_dataset("time", data=to_days(cube["time"]),
                              maxshape=(None,), chunks=(chunks[0],))   # can grow with new dates
        dt.attrs["units"] = "days since 1970-01-01 00:00:00"
        dt.attrs["calendar"] = "standard"

        # --- the data --------------------------------------------------------------
        dn = f.create_dataset(
            "ndvi",
            data=ndvi,
            chunks=chunks,                     # how the cube is cut into blocks on disk
            maxshape=(None, ny, nx),           # the time axis can grow later (new images)
            compression="gzip",                # lossless compression of every chunk...
            compression_opts=4,                # ...with a medium level (1 fast - 9 small)
            shuffle=True,                      # reorder the bytes first: gzip works better
            fillvalue=np.nan,                  # value of parts never written
        )
        dn.attrs["long_name"] = "NDVI, cloud-masked (SCL classes in clear_classes), one layer per day"
        dn.attrs["units"] = "1"
        dn.attrs["valid_range"] = np.array([-1.0, 1.0], dtype="float32")

        # --- provenance: one 1-D dataset per column, aligned with /time --------------
        g = f.create_group("provenance")
        for column in cube["provenance"].columns:
            values = cube["provenance"][column].to_numpy()   # always a plain numpy array
            if values.dtype.kind in ("O", "U"):              # text (any pandas version) -> bytes (what HDF5 stores)
                values = values.astype("S")
            g.create_dataset(column, data=values, maxshape=(None,), chunks=(chunks[0],))


def load_cube_hdf5(path):
    """Read the whole cube back from an HDF5 file written by ``save_cube_hdf5``.

    Parameters
    ----------
    path : str
        The HDF5 file.

    Returns
    -------
    dict with the same keys as ``build_ndvi_cube``: "ndvi", "time", "x", "y",
    "provenance", plus "attrs" (the global attributes as a dictionary).
    """
    import h5py

    with h5py.File(path, "r") as f:
        cube = {
            "ndvi": f["ndvi"][:],                          # [:] = read everything into memory
            "time": from_days(f["time"][:]),
            "x": f["x"][:],
            "y": f["y"][:],
            "attrs": dict(f.attrs),
        }
        prov = {}
        for column in f["provenance"]:
            values = f["provenance"][column][:]
            if values.dtype.kind == "S":                   # bytes -> normal text
                values = values.astype(str)
            prov[column] = values
        cube["provenance"] = pd.DataFrame(prov)
    return cube


def modis_period(dates, step_days=None):
    """Number of the composite inside its year.

    MODIS composites restart every year on 1 January. With ONE satellite (16-day
    steps) the periods are 1 ... 23 (days of year 1, 17, ..., 353). With Terra AND
    Aqua (8-day steps, Aqua shifted by 8 days) they are 1 ... 46. The last period of
    the year is shorter, so the "period" is the NUMBER of the composite, not a fixed
    number of days.

    Parameters
    ----------
    dates : pandas.DatetimeIndex
        The start date of each composite.
    step_days : int, optional (16 or 8)
        Days between consecutive composites. Default: guessed from the dates
        (8 if the typical spacing is 12 days or less, else 16).

    Returns
    -------
    numpy array of int, values 1 ... 23 (16-day) or 1 ... 46 (8-day).
    """
    dates = pd.DatetimeIndex(dates)
    if step_days is None:
        spacing = np.median(np.diff(np.unique(dates.values)).astype("timedelta64[D]").astype(int)) if len(dates) > 1 else 16
        step_days = 8 if spacing <= 12 else 16
    return (dates.dayofyear.values - 1) // step_days + 1


def modis_time_axis(first_year, last_year, platform="both"):
    """The complete, regular list of composite start dates between two years.

    Parameters
    ----------
    first_year, last_year : int
    platform : str ("terra", "aqua" or "both")
        "terra": days of year 1, 17, ...; "aqua": 9, 25, ...; "both": every 8 days.

    Returns
    -------
    pandas.DatetimeIndex. Used to give the cube a REGULAR time axis: a composite
    missing from the catalogue (for example Aqua before July 2002) becomes a layer
    of NaN instead of disappearing, so that moving averages and decompositions
    stay aligned with the seasons.
    """
    starts = {"terra": [0], "aqua": [AQUA_OFFSET_DAYS], "both": [0, AQUA_OFFSET_DAYS]}[platform]
    out = []
    for year in range(first_year, last_year + 1):
        jan1 = pd.Timestamp(f"{year}-01-01")
        for doy0 in range(0, 366, 16):
            for off in starts:
                d = jan1 + pd.Timedelta(days=doy0 + off)
                if d.year == year:
                    out.append(d)
    return pd.DatetimeIndex(sorted(out))


def _snap_to_composite(times, offset_days):
    """Date of the composite start (day 1 + offset + 16k of the year) that contains each time."""
    out = []
    for t in pd.DatetimeIndex(times):
        doy0 = t.dayofyear - 1 - offset_days
        if doy0 < 0:                                       # belongs to the last composite of the previous year
            prev = pd.Timestamp(f"{t.year - 1}-01-01")
            last = ((prev.replace(month=12, day=31).dayofyear - 1 - offset_days) // 16) * 16 + offset_days
            out.append(prev + pd.Timedelta(days=last))
        else:
            out.append(pd.Timestamp(f"{t.year}-01-01") + pd.Timedelta(days=(doy0 // 16) * 16 + offset_days))
    return pd.DatetimeIndex(out)


def load_modis_cube(bbox, period, crs="EPSG:32618", resolution=250, platform="both",
                    good_classes=(0, 1)):
    """Search and load MODIS 16-day NDVI (MOD13Q1 Terra / MYD13Q1 Aqua, v061) as an NDVI cube.

    Parameters
    ----------
    bbox : list of 4 numbers
        [west, south, east, north] in degrees (WGS 84).
    period : str
        Time range, e.g. "2001-01-01/2015-12-31".
    crs : str, optional (default "EPSG:32618", UTM 18 N)
        Coordinate system of the output grid. MODIS is distributed on a
        sinusoidal grid; odc-stac reprojects it to this CRS.
    resolution : number, optional (default 250)
        Pixel size of the output grid, in metres (native MODIS resolution).
    platform : str, optional ("terra", "aqua" or "both"; default "both")
        "terra" = MOD13Q1, since February 2000, composites starting on day 1, 17, ...
        "aqua"  = MYD13Q1, since July 2002, composites starting on day 9, 25, ...
        "both"  = the two series interleaved: one composite every 8 days. Twice
        the observations, but from two satellites that do not measure exactly
        alike (Terra passes in the morning, Aqua in the afternoon): the
        provenance keeps the platform of every layer so the difference can be checked.
    good_classes : tuple of int, optional (default (0, 1))
        Classes of the "pixel reliability" band that we keep:
        0 = good, 1 = marginal, 2 = snow/ice, 3 = cloudy. The rest become NaN.

    Returns
    -------
    dict with the same keys as ``build_ndvi_cube`` (Session 1):
        "ndvi" (time, y, x) float32 on a REGULAR time axis (missing composites = NaN layers),
        "time", "x", "y", "provenance" (date, period, platform, clear_fraction).
    """
    import pystac_client
    import planetary_computer
    import odc.stac

    catalog = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1",
                                        modifier=planetary_computer.sign_inplace)
    wanted = ["terra", "aqua"] if platform == "both" else [platform]
    layers, grid = {}, None
    for plat in wanted:
        items = list(catalog.search(collections=[MODIS_COLLECTION], bbox=bbox, datetime=period,
                                    query={"platform": {"eq": plat}}).items())
        if not items:
            continue
        data = odc.stac.load(items, bands=["250m_16_days_NDVI", "250m_16_days_pixel_reliability"],
                             bbox=bbox, crs=crs, resolution=resolution, groupby="solar_day",
                             chunks={}).sortby("time").compute()
        raw = data["250m_16_days_NDVI"].values.astype("float32")
        rel = data["250m_16_days_pixel_reliability"].values
        ndvi = np.where(raw == MODIS_FILL, np.nan, raw * 1e-4).astype("float32")   # digital numbers -> NDVI
        ndvi[~np.isin(rel, good_classes)] = np.nan                                  # unreliable -> NaN
        starts = _snap_to_composite(data["time"].values, AQUA_OFFSET_DAYS if plat == "aqua" else 0)
        for k, d in enumerate(starts):
            layers[d] = (ndvi[k], plat)
        grid = (data["x"].values.astype("float64"), data["y"].values.astype("float64"), ndvi.shape[1:])
    if not layers:
        raise ValueError("No MODIS items found: check bbox, period and platform.")
    x, y, shape = grid
    first, last = pd.Timestamp(period.split("/")[0]).year, pd.Timestamp(period.split("/")[1]).year
    axis = modis_time_axis(first, last, platform)          # the REGULAR time axis
    cube = np.full((len(axis),) + shape, np.nan, dtype="float32")
    plat_of = []
    for k, d in enumerate(axis):
        if d in layers:
            cube[k] = layers[d][0]; plat_of.append(layers[d][1])
        else:
            plat_of.append("aqua" if (d.dayofyear - 1) % 16 == AQUA_OFFSET_DAYS else "terra")
    prov = pd.DataFrame({"date": axis.strftime("%Y-%m-%d"),
                         "period": modis_period(axis, 8 if platform == "both" else 16),
                         "platform": plat_of,
                         "clear_fraction": np.isfinite(cube).mean(axis=(1, 2))})
    return {"ndvi": cube, "time": axis, "x": x, "y": y, "provenance": prov}


def get_modis_file(path, bbox, period, crs="EPSG:32618", platform="both", title="MODIS NDVI"):
    """Return the MODIS cube saved in `path`; build and save it first if the file does not exist.

    Parameters
    ----------
    path : str
        Name of the HDF5 file (e.g. "saldana_modis_ndvi_2001_2015_terra_aqua.h5").
    bbox : list [west, south, east, north] in degrees
    period : str "YYYY-MM-DD/YYYY-MM-DD"
    crs : str, optional, the projection of the cube (metres)
    platform : "terra", "aqua" or "both" (both = one composite every 8 days)
    title : str, written into the file

    Returns
    -------
    dict with "ndvi" (time, y, x), "time", "x", "y", "provenance", "attrs"
    """
    import os
    if not os.path.exists(path):
        print("The file does not exist: building it from Planetary Computer (several minutes)...")
        cube = load_modis_cube(bbox, period, crs=crs, resolution=250, platform=platform, good_classes=(0, 1))
        attrs = {"crs": crs, "resolution_m": 250.0, "bbox_wgs84": str(bbox), "period": period,
                 "source": "MOD13Q1 (Terra) + MYD13Q1 (Aqua) v061, Microsoft Planetary Computer",
                 "mask_rule": "pixel_reliability in (0, 1) kept; 2 (snow) and 3 (cloudy) -> NaN",
                 "scale_rule": "NDVI = DN x 0.0001; DN = -3000 -> NaN",
                 "time_axis": "regular axis; a missing composite is a layer of NaN"}
        n_years = len(np.unique(pd.DatetimeIndex(cube["time"]).year))
        save_cube_hdf5(path, cube, chunks=(min(len(cube["time"]), 46 * n_years), 20, 20), attrs=attrs, title=title)
    return load_cube_hdf5(path)

# =============================================================================
# PART 2 · From a point (latitude, longitude) to the pixel of the cube
# =============================================================================

_A, _F, _K0 = 6378137.0, 1 / 298.257223563, 0.9996          # WGS 84 ellipsoid, UTM scale factor
_E2 = _F * (2 - _F)
_EP2 = _E2 / (1 - _E2)

def _utm_zone(crs):
    """Zone number and hemisphere of a WGS 84 / UTM code: "EPSG:32618" -> (18, "N")."""
    code = int(str(crs).upper().replace("EPSG:", ""))
    if 32601 <= code <= 32660:
        return code - 32600, "N"
    if 32701 <= code <= 32760:
        return code - 32700, "S"
    raise ValueError(f"{crs} is not a WGS 84 / UTM projection (EPSG:326xx or EPSG:327xx)")


def lonlat_to_utm(lon, lat, crs="EPSG:32618"):
    """(longitude, latitude) in degrees -> UTM metres (x, y). The inverse of `utm_to_lonlat`."""
    zone, hemi = _utm_zone(crs)
    phi = np.radians(np.asarray(lat, dtype="float64"))
    lam = np.radians(np.asarray(lon, dtype="float64")) - np.radians((zone - 1) * 6 - 180 + 3)
    n = _A / np.sqrt(1 - _E2 * np.sin(phi) ** 2)
    t = np.tan(phi) ** 2
    c = _EP2 * np.cos(phi) ** 2
    a = np.cos(phi) * lam
    m = _A * ((1 - _E2 / 4 - 3 * _E2 ** 2 / 64 - 5 * _E2 ** 3 / 256) * phi
              - (3 * _E2 / 8 + 3 * _E2 ** 2 / 32 + 45 * _E2 ** 3 / 1024) * np.sin(2 * phi)
              + (15 * _E2 ** 2 / 256 + 45 * _E2 ** 3 / 1024) * np.sin(4 * phi) - (35 * _E2 ** 3 / 3072) * np.sin(6 * phi))
    x = _K0 * n * (a + (1 - t + c) * a ** 3 / 6 + (5 - 18 * t + t ** 2 + 72 * c - 58 * _EP2) * a ** 5 / 120) + 500000.0
    y = _K0 * (m + n * np.tan(phi) * (a ** 2 / 2 + (5 - t + 9 * c + 4 * c ** 2) * a ** 4 / 24
                                      + (61 - 58 * t + t ** 2 + 600 * c - 330 * _EP2) * a ** 6 / 720))
    if hemi == "S":
        y = y + 10000000.0
    return x, y


def _cube_crs(cube, crs=None):
    return crs or cube.get("attrs", {}).get("crs", "EPSG:32618")


def lonlat_to_pixel(cube, lon, lat, crs=None):
    """The (row, col) of the cube pixel that contains the point (longitude, latitude).

    Raises an error if the point falls outside the cube.
    """
    x, y = lonlat_to_utm(lon, lat, _cube_crs(cube, crs))
    xs, ys = np.asarray(cube["x"]), np.asarray(cube["y"])
    half_x, half_y = abs(xs[1] - xs[0]) / 2, abs(ys[1] - ys[0]) / 2
    col, row = int(np.argmin(np.abs(xs - x))), int(np.argmin(np.abs(ys - y)))
    if abs(xs[col] - x) > half_x or abs(ys[row] - y) > half_y:
        raise ValueError(f"The point ({lat:.5f}, {lon:.5f}) is outside the cube window.")
    return row, col

# =============================================================================
# PART 3 · Trends of a series of dates: Mann-Kendall and Sen's slope
# =============================================================================

def mann_kendall(x):
    """Mann-Kendall test for a MONOTONIC trend (Mann, 1945; Kendall, 1975).

    It compares every pair of values (i before j) and counts how many times the
    later one is larger minus how many times it is smaller:
        S = sum_{i<j} sign(x_j - x_i)
    With no trend and independent values, S is centred on 0 with variance
        Var(S) = [n(n-1)(2n+5) - sum_ties t(t-1)(2t+5)] / 18
    and Z = (S - sign(S)) / sqrt(Var(S)) follows a standard normal distribution.

    It assumes NOTHING about normality or linearity; it DOES assume that the
    values are independent (no autocorrelation) and have no seasonal cycle.

    Parameters
    ----------
    x : array-like
        The series in time order. NaN values are dropped.

    Returns
    -------
    dict with "n", "S", "var_S", "Z", "p" (two-sided), "tau" (Kendall's tau, -1..1)
    and "trend" ("increasing", "decreasing" or "no trend" at alpha = 0.05).
    """
    from scipy.stats import norm
    x = np.asarray(x, dtype="float64")
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 3:
        return {"n": n, "S": np.nan, "var_S": np.nan, "Z": np.nan, "p": np.nan, "tau": np.nan, "trend": "too short"}
    diff = np.sign(x[None, :] - x[:, None])               # diff[i, j] = sign(x_j - x_i)
    S = np.triu(diff, k=1).sum()                           # only pairs with i < j
    _, counts = np.unique(x, return_counts=True)           # groups of tied values
    ties = counts[counts > 1]
    var_S = (n * (n - 1) * (2 * n + 5) - np.sum(ties * (ties - 1) * (2 * ties + 5))) / 18.0
    Z = 0.0 if S == 0 else (S - np.sign(S)) / np.sqrt(var_S)
    p = 2 * (1 - norm.cdf(abs(Z)))
    tau = S / (n * (n - 1) / 2)
    trend = "no trend" if p >= 0.05 else ("increasing" if S > 0 else "decreasing")
    return {"n": n, "S": float(S), "var_S": float(var_S), "Z": float(Z), "p": float(p), "tau": float(tau), "trend": trend}


def sens_slope(x, t=None, alpha=0.05):
    """Theil-Sen slope: the MEDIAN of the slopes between all pairs of values.

        beta = median{ (x_j - x_i) / (t_j - t_i) : i < j }

    Because it is a median, a few extreme values (an El Nino year, a residual
    cloud) barely move it.

    Parameters
    ----------
    x : array-like
        The values.
    t : array-like, optional
        The time of each value (e.g. the year). Default: 0, 1, 2, ...
        The slope is in units of x per unit of t (e.g. NDVI per year).
    alpha : float, optional (default 0.05)
        For the confidence interval of the slope (Gilbert, 1987, method).

    Returns
    -------
    dict with "slope", "intercept" (so that x ~ intercept + slope * t),
    "low" and "high" (confidence interval of the slope).
    """
    from scipy.stats import norm
    x = np.asarray(x, dtype="float64")
    t = np.arange(len(x), dtype="float64") if t is None else np.asarray(t, dtype="float64")
    ok = ~np.isnan(x)
    x, t = x[ok], t[ok]
    n = len(x)
    if n < 3:
        return {"slope": np.nan, "intercept": np.nan, "low": np.nan, "high": np.nan}
    i, j = np.triu_indices(n, k=1)
    slopes = np.sort((x[j] - x[i]) / (t[j] - t[i]))
    slope = np.median(slopes)
    intercept = np.median(x - slope * t)
    var_S = n * (n - 1) * (2 * n + 5) / 18.0
    c = norm.ppf(1 - alpha / 2) * np.sqrt(var_S)
    N = len(slopes)
    lo_i, hi_i = int(np.floor((N - c) / 2)), int(np.ceil((N + c) / 2))
    low = slopes[max(lo_i, 0)]
    high = slopes[min(hi_i, N - 1)]
    return {"slope": float(slope), "intercept": float(intercept), "low": float(low), "high": float(high)}
