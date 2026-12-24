# %% [markdown]
# # GO 9652 NIRISS AMI, all three filters (F380M, F430M, F480M)
#
# * Science: Obs 11 (NGC 2903). Calibrator: Obs 39 (HD 83434, `PSF_NGC2903`).
# * Reduces each filter: Detector1 -> Image2 (calints) -> AmiAnalyze (defaults, but the science
#   peak pixel is fixed at ds9 (46, 41)) -> AmiNormalize (science / calibrator, same filter).
# * Puts every OIFITS observable (value + error) into Pandas data frames, one per observable
#   (`OI_VIS`, `OI_VIS2`, `OI_T3`, `OI_Q4`) per dataset per filter, and writes them to disk.
# * Shows the same plots as before for each filter, plus cross-filter summaries.
#
# Run as a script or cell by cell. Steps are skipped if their output exists.
# Needs `MAST_API_TOKEN` in the environment only if the uncal files must be downloaded.

# %%
import os
import time
from pathlib import Path

os.environ.setdefault("CRDS_PATH", str(Path.home() / "crds_cache"))
os.environ.setdefault("CRDS_SERVER_URL", "https://jwst-crds.stsci.edu")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits

try:
    from IPython import get_ipython
    from IPython.display import display

    if get_ipython() is None:  # plain script: print text tables instead
        display = None
except ImportError:
    display = None

ROOT = Path("/Users/anand/data/go9652")
PROPOSAL, SCI_OBS, CAL_OBS = "9652", "011", "039"

# filter -> (science base name, calibrator base name); exposure 03102/03104/03106 = F480M/F380M/F430M
FILTERS = {
    "F380M": ("jw09652011001_03104_00001_nis", "jw09652039001_03104_00001_nis"),
    "F430M": ("jw09652011001_03106_00001_nis", "jw09652039001_03106_00001_nis"),
    "F480M": ("jw09652011001_03102_00001_nis", "jw09652039001_03102_00001_nis"),
}

# Science peak pixel, SAOimage/ds9 1-based (x, y) -> numpy [y-1, x-1]; AmiAnalyze trims 4 refpix rows first.
SAO_X, SAO_Y = 46, 41
REFPIX_ROWS = 4

DIRS = {
    "sci": ROOT / "output",
    "cal": ROOT / "output_cal",
    "norm": ROOT / "output_norm",
    "tab": ROOT / "tables",
    "fig": ROOT / "figures_allfilters",
}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)


# %% [markdown]
# ## 1. Download (only if the uncal files are missing)

# %%
def download_uncal(token=None):
    from astroquery.mast import Observations

    if token:
        Observations.login(token=token)
    obs = Observations.query_criteria(obs_collection="JWST", proposal_id=PROPOSAL)
    for n in (SCI_OBS, CAL_OBS):
        out = ROOT / f"obs{n}"
        out.mkdir(parents=True, exist_ok=True)
        sel = obs[np.array([o[7:10] == n for o in obs["obs_id"]])]
        unc = Observations.filter_products(
            Observations.get_product_list(sel), productSubGroupDescription="UNCAL"
        )
        unc = unc[[str(f).endswith("_uncal.fits") for f in unc["productFilename"]]]
        Observations.download_products(unc, download_dir=str(out), flat=True)


def uncal_path(obs, base):
    return ROOT / f"obs{obs}" / f"{base}_uncal.fits"


if not all(uncal_path(o, b).exists() for s, c in FILTERS.values() for o, b in ((SCI_OBS, s), (CAL_OBS, c))):
    download_uncal(os.environ.get("MAST_API_TOKEN"))


# %% [markdown]
# ## 2. Header check: mode, filter, target for every exposure

# %%
rows = []
for filt, (sci, cal) in FILTERS.items():
    for role, obs, base in (("science", SCI_OBS, sci), ("calibrator", CAL_OBS, cal)):
        h = fits.getheader(uncal_path(obs, base))
        assert h["FILTER"] == filt and h["EXP_TYPE"] == "NIS_AMI", (base, h["FILTER"])
        rows.append(
            dict(role=role, file=base, filter=h["FILTER"], pupil=h["PUPIL"], subarray=h["SUBARRAY"],
                 targprop=h["TARGPROP"], targname=h["TARGNAME"], nints=h["NINTS"], ngroups=h["NGROUPS"])
        )
headers = pd.DataFrame(rows)
TARGETS = {r["role"]: r["targprop"] for r in rows}  # e.g. science -> NGC2903, calibrator -> PSF_NGC2903
display(headers) if display else print(headers.to_string())


# %% [markdown]
# ## 3. Reduction functions (Detector1 -> Image2 -> AmiAnalyze -> AmiNormalize)

# %%
def run_detector1_image2(uncal, outdir):
    from jwst.pipeline import Detector1Pipeline, Image2Pipeline

    base = Path(uncal).name.replace("_uncal.fits", "")
    if not (outdir / f"{base}_calints.fits").exists():
        t = time.time()
        Detector1Pipeline.call(str(uncal), save_results=True, output_dir=str(outdir))
        # AMI needs per-integration products, so Image2 runs on the rateints file.
        Image2Pipeline.call(str(outdir / f"{base}_rateints.fits"), save_results=True, output_dir=str(outdir))
        print(f"{base}: Detector1 + Image2 {time.time() - t:.0f} s")
    return outdir / f"{base}_calints.fits"


def peak_finder(manual_sao=None):
    """Wrap jwst.ami.utils.min_distance_to_edge; optionally force the peak; print the peak used."""
    from jwst.ami import utils

    original = utils.min_distance_to_edge

    def finder(img):
        if manual_sao:
            px, py = manual_sao[1] - 1 - REFPIX_ROWS, manual_sao[0] - 1
            r = min(px, py, img.shape[0] - px - 1, img.shape[1] - py - 1)
            out = (px, py, r)
        else:
            out = original(img)
        print(f"   AMI peak (trimmed-frame row, col, half-width) = {tuple(int(v) for v in out)}"
              f"  -> full-frame [row, col] = [{int(out[0]) + REFPIX_ROWS}, {int(out[1])}]")
        return out

    return original, finder


def run_ami_analyze(calints, outdir, manual_sao=None):
    from jwst.ami import utils
    from jwst.ami.ami_analyze_step import AmiAnalyzeStep

    oi = outdir / Path(calints).name.replace("_calints.fits", "_ami-oi.fits")
    if not oi.exists():
        original, finder = peak_finder(manual_sao)
        utils.min_distance_to_edge = finder
        try:
            t = time.time()
            AmiAnalyzeStep.call(str(calints), save_results=True, output_dir=str(outdir))
            print(f"{oi.name}: AmiAnalyze {time.time() - t:.0f} s")
        finally:
            utils.min_distance_to_edge = original
    return oi


def run_ami_normalize(sci_oi, cal_oi, outdir):
    from jwst.ami.ami_normalize_step import AmiNormalizeStep

    norm = outdir / Path(sci_oi).name.replace("_ami-oi.fits", "_aminorm-oi.fits")
    if not norm.exists():
        AmiNormalizeStep.call(str(sci_oi), str(cal_oi), save_results=True,
                              output_dir=str(outdir), suffix="aminorm-oi")
    return norm


# %% [markdown]
# ## 4. Reduce all three filters

# %%
PRODUCTS = {}  # filter -> dict(sci_multi=..., cal_multi=..., norm=...)
for filt, (sci, cal) in FILTERS.items():
    print(f"=== {filt} ===")
    sci_calints = run_detector1_image2(uncal_path(SCI_OBS, sci), DIRS["sci"])
    cal_calints = run_detector1_image2(uncal_path(CAL_OBS, cal), DIRS["cal"])
    # science: manual peak (automatic peak fails on this faint, extended source); calibrator: automatic
    sci_oi = run_ami_analyze(sci_calints, DIRS["sci"], manual_sao=(SAO_X, SAO_Y))
    cal_oi = run_ami_analyze(cal_calints, DIRS["cal"])
    norm_oi = run_ami_normalize(sci_oi, cal_oi, DIRS["norm"])
    PRODUCTS[filt] = dict(
        sci_multi=Path(str(sci_oi).replace("_ami-oi", "_amimulti-oi")),
        cal_multi=Path(str(cal_oi).replace("_ami-oi", "_amimulti-oi")),
        norm=norm_oi,
    )


# %% [markdown]
# ## 5. OIFITS -> Pandas
# One long-format frame per observable. For each complex observable the columns are
# amplitude, phase (deg), amplitude error, phase error:
#
# | table | amplitude | phase | row index |
# |---|---|---|---|
# | `OI_VIS`  | `visamp` (fringe amplitude) | `visphi` | baseline (hole pair) |
# | `OI_T3`   | `t3amp` (triple-product / closure amplitude) | `t3phi` (closure phase) | triangle (3 holes) |
# | `OI_Q4`   | `q4amp` (quad closure amplitude) | `q4phi` | quad (4 holes) |
# | `OI_VIS2` | `vis2` (squared visibility, real) | none | baseline |
#
# `integration` is the integration number for `amimulti-oi` data and `<NA>` for the single
# calibrated `aminorm-oi` set. The per-integration files store zeros for the errors (none were
# computed), which are replaced by NaN. Calibrated errors come from `AmiNormalize`.

# %%
TABLE_SPECS = {
    "OI_VIS": dict(amp="VISAMP", phi="VISPHI", names=("visamp", "visphi")),
    "OI_T3": dict(amp="T3AMP", phi="T3PHI", names=("t3amp", "t3phi")),
    "OI_Q4": dict(amp="Q4AMP", phi="Q4PHI", names=("q4amp", "q4phi")),
    "OI_VIS2": dict(amp="VIS2DATA", phi=None, names=("vis2", None)),
}


def _err_or_nan(a):
    a = np.asarray(a, dtype=float)
    return np.full_like(a, np.nan) if not np.any(a) else np.where(a == 0, np.nan, a)


def oifits_to_frames(path):
    """Return {table_name: DataFrame} for one amimulti-oi or aminorm-oi file."""
    frames = {}
    with fits.open(path) as hdul:
        for tab, spec in TABLE_SPECS.items():
            d = hdul[tab].data
            amp_n, phi_n = spec["names"]
            cols = {"amp": np.asarray(d[spec["amp"]], dtype=float)}
            cols["amp_err"] = _err_or_nan(d[spec["amp"].replace("DATA", "") + "ERR"
                                             if spec["amp"] == "VIS2DATA" else spec["amp"] + "ERR"])
            if spec["phi"]:
                cols["phi"] = np.asarray(d[spec["phi"]], dtype=float)
                cols["phi_err"] = _err_or_nan(d[spec["phi"] + "ERR"])
            sta = np.asarray(d["STA_INDEX"])
            nrow = sta.shape[0]
            multi = cols["amp"].ndim == 2
            nint = cols["amp"].shape[1] if multi else 1
            df = pd.DataFrame(
                {
                    "integration": pd.array(np.tile(np.arange(nint), nrow) if multi else [pd.NA] * nrow,
                                            dtype="Int64"),
                    "index": np.repeat(np.arange(nrow), nint),
                    "stations": np.repeat(["-".join(map(str, s)) for s in sta], nint),
                }
            )
            for key, arr in cols.items():
                name = {"amp": amp_n, "phi": phi_n, "amp_err": f"{amp_n}_err",
                        "phi_err": f"{phi_n}_err" if phi_n else None}[key]
                df[name] = arr.reshape(-1)
            frames[tab] = df
    return frames


def frame_filename(label, filt, tab):
    return DIRS["tab"] / f"{label}_{filt}_{tab}.csv"


# %% [markdown]
# ## 6. Pandas field formatting
# Display formats (the CSV files on disk keep full precision).

# %%
FORMATS = {
    "visamp": "{:.4f}", "visamp_err": "{:.4f}", "visphi": "{:.2f}", "visphi_err": "{:.2f}",
    "vis2": "{:.4f}", "vis2_err": "{:.4f}",
    "t3amp": "{:.4f}", "t3amp_err": "{:.4f}", "t3phi": "{:.2f}", "t3phi_err": "{:.2f}",
    "q4amp": "{:.3f}", "q4amp_err": "{:.3f}", "q4phi": "{:.2f}", "q4phi_err": "{:.2f}",
}


def styled(df, na_rep="–"):
    """Styler with the per-column precision from FORMATS (angles in deg: 2 dp, amplitudes: 3-4 dp)."""
    return df.style.format({c: f for c, f in FORMATS.items() if c in df.columns}, na_rep=na_rep).hide(axis="index")


def show(df, n=8, title=None):
    if title:
        print(title)
    head = df.head(n)
    if display:
        display(styled(head))
    else:
        fm = {c: (lambda x, f=f: f.format(x)) for c, f in FORMATS.items() if c in head.columns}
        print(head.to_string(index=False, formatters=fm), "\n")


# %% [markdown]
# ## 7. Build and write all data frames
# File names: `<label>_<filter>_<table>.csv` with label `NGC2903` (science, uncalibrated),
# `PSF_NGC2903` (calibrator) and `normalized_NGC2903` (calibrated science).
# Also `..._<table>_integration_mean.csv` with the mean and standard error of the mean over
# integrations, for the two per-integration datasets.

# %%
def integration_mean_sem(df):
    """Mean and standard error of the mean over integrations for every numeric column."""
    val = [c for c in df.columns if c not in ("integration", "index", "stations") and not c.endswith("_err")]
    g = df.groupby(["index", "stations"], sort=False)[val]
    mean, sem = g.mean(), g.sem()
    out = pd.concat([mean, sem.add_suffix("_sem")], axis=1).reset_index()
    return out.rename(columns={f"{c}_sem": f"{c}_err" for c in val})


LABELS = {
    "sci_multi": TARGETS["science"],
    "cal_multi": TARGETS["calibrator"],
    "norm": f"normalized_{TARGETS['science']}",
}
FRAMES = {}  # (dataset, filter, table) -> DataFrame
MEANS = {}  # (dataset, filter, table) -> DataFrame (mean/sem over integrations)
for filt, prod in PRODUCTS.items():
    for ds, path in prod.items():
        for tab, df in oifits_to_frames(path).items():
            FRAMES[(ds, filt, tab)] = df
            df.to_csv(frame_filename(LABELS[ds], filt, tab), index=False)
            if ds != "norm":
                MEANS[(ds, filt, tab)] = m = integration_mean_sem(df)
                m.to_csv(DIRS["tab"] / f"{LABELS[ds]}_{filt}_{tab}_integration_mean.csv", index=False)
print(f"wrote {len(list(DIRS['tab'].glob('*.csv')))} csv files to {DIRS['tab']}")
sorted(p.name for p in DIRS["tab"].glob("*F480M*"))


# %% [markdown]
# ## 8. Look at the tables (F480M shown; change `FILT` to inspect others)

# %%
FILT = "F480M"
for tab in TABLE_SPECS:
    show(FRAMES[("sci_multi", FILT, tab)], title=f"{LABELS['sci_multi']}  {FILT}  {tab}  (per integration)")
    show(FRAMES[("norm", FILT, tab)], title=f"{LABELS['norm']}  {FILT}  {tab}  (calibrated)")

# %% [markdown]
# Integration mean ± standard error for the science and calibrator closure phases (F480M):

# %%
show(MEANS[("sci_multi", FILT, "OI_T3")], title="science OI_T3 mean/sem over integrations")
show(MEANS[("cal_multi", FILT, "OI_T3")], title="calibrator OI_T3 mean/sem over integrations")


# %% [markdown]
# ## 9. Plots: per-integration observables (science vs calibrator), per filter

# %%
def wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


# (table, column, axis label, is_phase)
QUANT = [
    ("OI_VIS", "visamp", "Fringe amplitude |V|", False),
    ("OI_VIS2", "vis2", "Squared visibility |V|$^2$", False),
    ("OI_T3", "t3phi", "Closure phase (deg)", True),
    ("OI_T3", "t3amp", "Closure (triple-product) amplitude", False),
    ("OI_Q4", "q4amp", "Quad closure amplitude", False),
]


def matrix(df, col, is_phase):
    """integration x index matrix of a column."""
    a = df.pivot(index="integration", columns="index", values=col).to_numpy(dtype=float)
    return wrap(a) if is_phase else a


for filt in FILTERS:
    fig, axes = plt.subplots(len(QUANT), 2, figsize=(12, 3.0 * len(QUANT)))
    for row, (tab, col, label, is_phase) in zip(axes, QUANT):
        for ax, ds, title in zip(row, ["sci_multi", "cal_multi"], [LABELS["sci_multi"], LABELS["cal_multi"]]):
            a = matrix(FRAMES[(ds, filt, tab)], col, is_phase)
            ax.plot(a, lw=0.6, alpha=0.6)
            ax.plot(np.nanmean(a, axis=1), "k", lw=2, label="mean over baselines/triangles")
            ax.set(xlabel="integration", ylabel=label, title=f"{title} {filt}")
        row[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(DIRS["fig"] / f"{filt}_per_integration.png", dpi=110)
    plt.show()


# %% [markdown]
# ## 10. Calibrated vs uncalibrated, per filter

# %%
for filt in FILTERS:
    fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
    for ax, (tab, col, label, is_phase) in zip(axes, QUANT[:4]):
        raw = FRAMES[("sci_multi", filt, tab)].groupby("index")[col].mean()
        cal = FRAMES[("norm", filt, tab)].set_index("index")
        c, e = cal[col], cal[f"{col}_err"]
        if is_phase:
            raw, c = wrap(raw), wrap(c)
        ax.plot(raw.index, raw, "o", label="science uncalibrated (mean of ints)")
        ax.errorbar(c.index, c, yerr=e, fmt="s", ms=4, label="calibrated (aminorm-oi)")
        ax.set(xlabel="baseline" if "VIS" in tab else "triangle", ylabel=label, title=filt)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(DIRS["fig"] / f"{filt}_calibrated_vs_raw.png", dpi=110)
    plt.show()


# %% [markdown]
# ## 11. Cross-filter summary (calibrated)

# %%
def summarize():
    rows = []
    for filt in FILTERS:
        for tab, col, label, is_phase in QUANT:
            for ds in ("sci_multi", "cal_multi", "norm"):
                v = FRAMES[(ds, filt, tab)][col].to_numpy(dtype=float)
                v = wrap(v) if is_phase else v
                rows.append(dict(filter=filt, dataset=LABELS[ds], quantity=col,
                                 mean=np.nanmean(v), std=np.nanstd(v), n=int(np.isfinite(v).sum())))
    return pd.DataFrame(rows)


summary = summarize()
summary.to_csv(DIRS["tab"] / "summary_all_filters.csv", index=False)
display(summary.style.format({"mean": "{:.4f}", "std": "{:.4f}"}).hide(axis="index")) if display else print(
    summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for filt in FILTERS:
    w = FRAMES[("norm", filt, "OI_VIS2")]
    axes[0].errorbar(w["index"], w["vis2"], yerr=w["vis2_err"], fmt="o-", ms=3, lw=0.5, label=filt)
    t = FRAMES[("norm", filt, "OI_T3")]
    axes[1].errorbar(t["index"], wrap(t["t3phi"]), yerr=t["t3phi_err"], fmt="o-", ms=3, lw=0.5, label=filt)
axes[0].set(xlabel="baseline", ylabel="calibrated |V|$^2$", title=f"{LABELS['norm']}")
axes[1].set(xlabel="triangle", ylabel="calibrated closure phase (deg)")
for ax in axes:
    ax.legend()
fig.tight_layout()
fig.savefig(DIRS["fig"] / "calibrated_all_filters.png", dpi=110)
plt.show()
