# %% [markdown]
# # JWST GO 9652 NIRISS AMI: Obs 11 (science, NGC 2903) calibrated with Obs 39 (HD 83434)
#
# Reproduces every analysis done in this session:
# 1. Download `*_uncal.fits` for Obs 11 and 39 from MAST (exclusive-access data -> needs a token).
# 2. Detector1 -> Image2 (calints) -> AmiAnalyze on science and calibrator (pipeline defaults,
#    except the science peak pixel, which is fixed by hand).
# 3. Calibrate with AmiNormalize.
# 4. Convert amimulti-oi / aminorm-oi tables to .npy and plot the observables.
#
# Run as a script (`python go9652_ami_analysis.py`) or cell-by-cell as a notebook.
# Steps are skipped when their output already exists; delete the file to re-run a step.
# Set `MAST_API_TOKEN` in the environment for the download step (never hard-code a token).

# %%
import os
import time
from pathlib import Path

os.environ.setdefault("CRDS_PATH", str(Path.home() / "crds_cache"))
os.environ.setdefault("CRDS_SERVER_URL", "https://jwst-crds.stsci.edu")

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

ROOT = Path("/Users/anand/data/go9652")
PROPOSAL = "9652"
SCI_OBS, CAL_OBS = "011", "039"
SCI_BASE = "jw09652011001_03102_00001_nis"  # F480M science AMI exposure
CAL_BASE = "jw09652039001_03102_00001_nis"  # F480M PSF calibrator HD 83434

# Peak pixel for the science AMI fit, SAOimage/ds9 1-based (x, y) -> numpy [y-1, x-1].
SAO_X, SAO_Y = 46, 41
REFPIX_ROWS = 4  # AmiAnalyze trims 4 reference rows before locating the peak

DIRS = {
    "sci": ROOT / "output",
    "cal": ROOT / "output_cal",
    "norm": ROOT / "output_norm",
    "npy": ROOT / "npy",
    "fig": ROOT / "figures",
}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)


# %% [markdown]
# ## 1. Download uncal files from MAST
# Observation number is characters 7:10 of the obs_id (`jw09652`**`011`**`001_...`).

# %%
def download_uncal(token=None):
    from astroquery.mast import Observations

    if token:
        Observations.login(token=token)
    obs = Observations.query_criteria(obs_collection="JWST", proposal_id=PROPOSAL)
    for n in (SCI_OBS, CAL_OBS):
        out = ROOT / f"obs{n}"
        out.mkdir(parents=True, exist_ok=True)  # download_products needs the folder to exist
        sel = obs[np.array([o[7:10] == n for o in obs["obs_id"]])]
        prods = Observations.get_product_list(sel)
        unc = Observations.filter_products(prods, productSubGroupDescription="UNCAL")
        unc = unc[[str(f).endswith("_uncal.fits") for f in unc["productFilename"]]]
        print(f"obs {n}: {len(unc)} uncal files, {sum(unc['size']) / 1e6:.0f} MB")
        Observations.download_products(unc, download_dir=str(out), flat=True)


if not (ROOT / f"obs{SCI_OBS}" / f"{SCI_BASE}_uncal.fits").exists():
    download_uncal(os.environ.get("MAST_API_TOKEN"))


# %% [markdown]
# ## 2. Inspect headers (confirm AMI mode and matching filters)

# %%
for obs_n, base in ((SCI_OBS, SCI_BASE), (CAL_OBS, CAL_BASE)):
    h = fits.getheader(ROOT / f"obs{obs_n}" / f"{base}_uncal.fits")
    print(base, {k: h.get(k) for k in ("EXP_TYPE", "FILTER", "PUPIL", "SUBARRAY", "TARGPROP", "TARGNAME", "IS_PSF", "NINTS", "NGROUPS")})


# %% [markdown]
# ## 3. Detector1 -> Image2 (calints) -> AmiAnalyze

# %%
def run_detector1_image2(uncal, outdir):
    from jwst.pipeline import Detector1Pipeline, Image2Pipeline

    base = Path(uncal).name.replace("_uncal.fits", "")
    if not (outdir / f"{base}_calints.fits").exists():
        t = time.time()
        Detector1Pipeline.call(str(uncal), save_results=True, output_dir=str(outdir))
        print(f"Detector1 {time.time() - t:.0f} s")
        t = time.time()
        # AMI needs the per-integration products, so run Image2 on the rateints file.
        Image2Pipeline.call(str(outdir / f"{base}_rateints.fits"), save_results=True, output_dir=str(outdir))
        print(f"Image2 {time.time() - t:.0f} s")
    return outdir / f"{base}_calints.fits"


def fixed_peak_finder(sao_x, sao_y, refpix_rows=REFPIX_ROWS):
    """Replacement for jwst.ami.utils.min_distance_to_edge that returns a user-chosen peak."""
    px, py = sao_y - 1 - refpix_rows, sao_x - 1

    def finder(img):
        r = min(px, py, img.shape[0] - px - 1, img.shape[1] - py - 1)
        return px, py, r

    return finder


def run_ami_analyze(calints, outdir, peak_sao=None):
    from jwst.ami import utils
    from jwst.ami.ami_analyze_step import AmiAnalyzeStep

    oi = outdir / Path(calints).name.replace("_calints.fits", "_ami-oi.fits")
    if oi.exists():
        return oi
    original = utils.min_distance_to_edge
    if peak_sao:
        utils.min_distance_to_edge = fixed_peak_finder(*peak_sao)
    try:
        t = time.time()
        AmiAnalyzeStep.call(str(calints), save_results=True, output_dir=str(outdir))
        print(f"AmiAnalyze {time.time() - t:.0f} s")
    finally:
        utils.min_distance_to_edge = original
    return oi


sci_calints = run_detector1_image2(ROOT / f"obs{SCI_OBS}" / f"{SCI_BASE}_uncal.fits", DIRS["sci"])
cal_calints = run_detector1_image2(ROOT / f"obs{CAL_OBS}" / f"{CAL_BASE}_uncal.fits", DIRS["cal"])

# Without a manual peak, AmiAnalyze fails on the science data (LinAlgError: Singular matrix):
# its automatic peak lands on a NaN-affected pixel of this faint, extended target.
# The calibrator is bright, and its automatic peak is already at (40, 45) = ds9 (46, 41).
sci_oi = run_ami_analyze(sci_calints, DIRS["sci"], peak_sao=(SAO_X, SAO_Y))
cal_oi = run_ami_analyze(cal_calints, DIRS["cal"])


# %% [markdown]
# ## 4. Calibrate the science observables with the calibrator (AmiNormalize)

# %%
from jwst.ami.ami_normalize_step import AmiNormalizeStep

norm_oi = DIRS["norm"] / f"{SCI_BASE}_aminorm-oi.fits"
if not norm_oi.exists():
    AmiNormalizeStep.call(
        str(sci_oi), str(cal_oi), save_results=True, output_dir=str(DIRS["norm"]), suffix="aminorm-oi"
    )
print(norm_oi, norm_oi.exists())


# %% [markdown]
# ## 5. Convert OIFITS tables to .npy
# Per-integration (`amimulti-oi`) arrays have shape (n_baselines or n_triangles, n_integrations);
# the calibrated (`aminorm-oi`) arrays are 1-D.

# %%
FILES = {
    "sci_multi": DIRS["sci"] / f"{SCI_BASE}_amimulti-oi.fits",
    "cal_multi": DIRS["cal"] / f"{CAL_BASE}_amimulti-oi.fits",
    "sci_calibrated": norm_oi,
}
TABLES = {
    "OI_VIS": ["VISAMP", "VISAMPERR", "VISPHI", "VISPHIERR", "UCOORD", "VCOORD", "STA_INDEX"],
    "OI_VIS2": ["VIS2DATA", "VIS2ERR"],
    "OI_T3": ["T3AMP", "T3AMPERR", "T3PHI", "T3PHIERR", "STA_INDEX"],
    "OI_Q4": ["Q4AMP", "Q4AMPERR", "Q4PHI", "Q4PHIERR", "STA_INDEX"],
}
for tag, path in FILES.items():
    out = DIRS["npy"] / tag
    out.mkdir(parents=True, exist_ok=True)
    lines = [f"source: {path}", ""]
    with fits.open(path) as hdul:
        for tab, cols in TABLES.items():
            for col in cols:
                arr = np.asarray(hdul[tab].data[col])
                np.save(out / f"{tab}_{col}.npy", arr)
                lines.append(f"{tab}_{col}.npy  shape={arr.shape}")
        np.save(out / "OI_WAVELENGTH_EFF_WAVE.npy", np.asarray(hdul["OI_WAVELENGTH"].data["EFF_WAVE"]))
    (out / "README.txt").write_text("\n".join(lines) + "\n")


# %% [markdown]
# ## 6. Plot per-integration observables (science vs calibrator) and calibrated values
# Closure amplitude is shown as `T3AMP` (triple-product amplitude) and `Q4AMP` (quad closure amplitude).

# %%
def load(tag, name):
    return np.load(DIRS["npy"] / tag / f"{name}.npy")


def wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


QUANT = [
    ("OI_VIS_VISAMP", "Fringe amplitude |V|", False),
    ("OI_VIS2_VIS2DATA", "Squared visibility |V|$^2$", False),
    ("OI_T3_T3PHI", "Closure phase (deg)", True),
    ("OI_T3_T3AMP", "Closure (triple-product) amplitude", False),
    ("OI_Q4_Q4AMP", "Quad closure amplitude", False),
]

for name, label, is_phase in QUANT:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, tag, title in zip(axes, ["sci_multi", "cal_multi"], ["Science (Obs 11)", "Calibrator (Obs 39)"]):
        a = load(tag, name)
        a = wrap(a) if is_phase else a
        ax.plot(a.T, lw=0.6, alpha=0.6)
        ax.plot(np.nanmean(a, axis=0), "k", lw=2, label="mean over baselines")
        ax.set(xlabel="integration", ylabel=label, title=title)
        ax.legend()
    fig.tight_layout()
    fig.savefig(DIRS["fig"] / f"{name}_per_integration.png", dpi=120)
    plt.show()

fig, axes = plt.subplots(1, 4, figsize=(18, 4))
for ax, (name, label, is_phase) in zip(axes, QUANT[:4]):
    cal = load("sci_calibrated", name)
    raw = load("sci_multi", name)
    if is_phase:
        cal, raw = wrap(cal), wrap(raw)
    x = np.arange(len(cal))
    ax.plot(x, np.nanmean(raw, axis=1), "o", label="science, uncalibrated (mean of ints)")
    ax.plot(x, cal, "s", label="calibrated (aminorm-oi)")
    ax.set(xlabel="baseline" if "VIS" in name else "triangle", ylabel=label)
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(DIRS["fig"] / "calibrated_vs_raw.png", dpi=120)
plt.show()


# %% [markdown]
# ## 7. Numerical summary

# %%
print(f"{'quantity':20s} {'dataset':18s} {'mean':>10s} {'std':>10s}")
for name, label, is_phase in QUANT:
    for tag in ["sci_multi", "cal_multi", "sci_calibrated"]:
        a = load(tag, name)
        a = wrap(a) if is_phase else a
        print(f"{name:20s} {tag:18s} {np.nanmean(a):10.4f} {np.nanstd(a):10.4f}")
