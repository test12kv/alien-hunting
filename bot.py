import os
import time
import random
from datetime import datetime, timezone
import numpy as np
from scipy.stats import skew
import matplotlib
matplotlib.use("Agg")  # Headless mode for GitHub Actions servers
import matplotlib.pyplot as plt
import requests
import lightkurve as lk
import gspread
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.mast import Observations
from astroquery.simbad import Simbad
from astroquery.vizier import Vizier

SHEET_NAME = "Alien Hunter Mission Control"  # <-- Must match your Google Sheet title!
CREDS_FILE = "service_account.json"
PLOT_DIR = "anomaly_plots"
MAX_STARS_PER_CYCLE = 5
AUTO_REFILL_COUNT = 10

os.makedirs(PLOT_DIR, exist_ok=True)


def fetch_lightcurve(target_name):
    """Fetch up to 4 uniform segments from Kepler (for KIC stars) or TESS SPOC."""
    is_kic = target_name.upper().startswith("KIC")

    if is_kic:
        search = lk.search_lightcurve(target_name, mission="Kepler", author="Kepler", exptime=1800)
        if len(search) == 0:
            search = lk.search_lightcurve(target_name, mission="TESS", author="SPOC", exptime=120)
    else:
        search = lk.search_lightcurve(target_name, mission="TESS", author="SPOC", exptime=120)
        if len(search) == 0:
            search = lk.search_lightcurve(target_name, mission="TESS", author="SPOC")
        if len(search) == 0:
            search = lk.search_lightcurve(target_name, mission="Kepler", author="Kepler", exptime=1800)

    if len(search) == 0:
        return None, None, None, None, "No SPOC/Kepler Data"

    subset = search[-4:] if (is_kic and len(search) > 4) else search[:4]
    lc_coll = subset.download_all(quality_bitmask="hard")
    if lc_coll is None or len(lc_coll) == 0:
        return None, None, None, None, "Download Failed"

    first_lc = lc_coll[0]
    ra = first_lc.meta.get("RA_OBJ", getattr(first_lc, "ra", None))
    dec = first_lc.meta.get("DEC_OBJ", getattr(first_lc, "dec", None))

    lc = lc_coll.stitch().remove_nans()
    return lc, lc_coll, ra, dec, "OK"


def trim_gap_edges(lc, gap_threshold_days=0.2, trim_days=0.4, min_segment_days=2.0):
    """Drop short isolated glitch islands (<2d) and trim 0.4d glare zones off every edge."""
    order = np.argsort(lc.time.value)
    lc = lc[order]
    t = lc.time.value

    gap_indices = np.where(np.diff(t) > gap_threshold_days)[0]
    bounds = np.concatenate(([0], gap_indices + 1, [len(t)]))
    keep = np.zeros(len(t), dtype=bool)

    for start, end in zip(bounds[:-1], bounds[1:]):
        seg_t = t[start:end]
        if (seg_t[-1] - seg_t[0]) < min_segment_days:
            continue
        keep[start:end] = (seg_t >= seg_t[0] + trim_days) & (seg_t <= seg_t[-1] - trim_days)

    return lc[keep]


def check_sky_glare(lc_coll, lc_clean, t_dip):
    """Non-destructive check for sap_bkg spikes or gap-edge ramps around the deepest dip."""
    warnings = []

    # 1. Check proximity to any trimmed gap edge (catches long 1-3d recovery ramps)
    try:
        tc = lc_clean.time.value
        gaps = np.where(np.diff(tc) > 0.2)[0]
        edges = [tc[0], tc[-1]]
        for g in gaps:
            edges.extend([tc[g], tc[g + 1]])
        min_edge_dist = float(np.min(np.abs(np.array(edges) - t_dip)))
        if min_edge_dist < 0.5:
            warnings.append("WARN: Near Gap Edge")
    except Exception:
        pass

    # 2. Check TESS sap_bkg (Empty Sky Glare) right at the dip timestamp
    try:
        for seg in lc_coll:
            st = seg.time.value
            if len(st) == 0 or not (np.nanmin(st) - 0.2 <= t_dip <= np.nanmax(st) + 0.2):
                continue
            if "sap_bkg" not in seg.colnames:
                break

            bkg = seg["sap_bkg"].value
            flx = seg.flux.value
            good = np.isfinite(st) & np.isfinite(bkg) & np.isfinite(flx)
            st, bkg, flx = st[good], bkg[good], flx[good]

            dip_win = np.abs(st - t_dip) <= 0.15
            ref_win = (np.abs(st - t_dip) >= 0.4) & (np.abs(st - t_dip) <= 1.5)
            if dip_win.sum() >= 5 and ref_win.sum() >= 20:
                bkg_ref = float(np.median(bkg[ref_win]))
                bkg_mad = float(np.median(np.abs(bkg[ref_win] - bkg_ref))) + 1e-9
                bkg_peak = float(np.max(bkg[dip_win]))
                bkg_sigma = (bkg_peak - bkg_ref) / (1.4826 * bkg_mad)
                bkg_pct = ((bkg_peak - bkg_ref) / max(abs(bkg_ref), 1e-9)) * 100.0

                corr = 0.0
                corr_win = np.abs(st - t_dip) <= 0.3
                if corr_win.sum() >= 10 and np.std(flx[corr_win]) > 0 and np.std(bkg[corr_win]) > 0:
                    corr = float(np.corrcoef(flx[corr_win], bkg[corr_win])[0, 1])

                if bkg_sigma >= 8.0 and (bkg_pct >= 3.0 or corr <= -0.5):
                    warnings.append(f"WARN: Sky Glare +{bkg_pct:.0f}% ({bkg_sigma:.0f}σ)")
            break
    except Exception:
        pass

    return " | ".join(warnings) if warnings else "Clean Sky"


def _clean_str(val):
    if isinstance(val, bytes):
        val = val.decode("utf-8", errors="ignore")
    return str(val).strip()


def lookup_star_catalogs(target_name, ra=None, dec=None):
    """Query NASA TOI, TESS EB, ASAS-SN, Gaia DR3 Variables, VSX, and SIMBAD."""
    notes = []
    upper = target_name.upper().strip()
    tic_num = upper.replace("TIC", "").strip() if upper.startswith("TIC") else None

    coord = None
    if ra is not None and dec is not None:
        try:
            coord = SkyCoord(float(ra), float(dec), unit="deg")
        except Exception:
            coord = None

    # 1. NASA Exoplanet Archive (TOIs / Confirmed Planets by exact TIC ID)
    if tic_num and tic_num.isdigit():
        try:
            url = (
                "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
                f"?query=select+toi,tfopwg_disp,pl_orbper+from+toi+where+tid={tic_num}&format=json"
            )
            r = requests.get(url, timeout=10)
            if r.status_code == 200 and r.json():
                d = r.json()[0]
                disp = d.get("tfopwg_disp", "?")
                per = d.get("pl_orbper")
                per_str = f", P={float(per):.2f}d" if per else ""
                notes.append(f"TOI-{d.get('toi')} ({disp}{per_str})")
        except Exception as e:
            print(f"    [Lookup TOI err] {e}")

    # 2. TESS Eclipsing Binary Catalog (Prsa et al. 2022, VizieR J/ApJS/258/16)
    if coord is not None:
        try:
            v = Vizier(columns=["*"], row_limit=1)
            v.TIMEOUT = 10
            res = v.query_region(coord, radius=10 * u.arcsec, catalog="J/ApJS/258/16")
            if res and len(res) > 0 and len(res[0]) > 0:
                row = res[0][0]
                per_col = next((c for c in ("Per", "Period", "P0") if c in row.colnames), None)
                per_str = ""
                if per_col:
                    try:
                        p_num = float(row[per_col])
                        if np.isfinite(p_num):
                            per_str = f" (P={p_num:.2f}d)"
                    except Exception:
                        pass
                notes.append(f"TESS EB{per_str}")
        except Exception as e:
            print(f"    [Lookup TESS EB err] {e}")

    # 3. ASAS-SN Variable Stars Catalog (VizieR II/366/catalog)
    if coord is not None:
        try:
            v = Vizier(columns=["*"], row_limit=1)
            v.TIMEOUT = 10
            res = v.query_region(coord, radius=10 * u.arcsec, catalog="II/366/catalog")
            if res and len(res) > 0 and len(res[0]) > 0:
                row = res[0][0]
                id_col = next((c for c in ("ASASSN-V", "Name", "ID") if c in row.colnames), None)
                a_id = _clean_str(row[id_col]) if id_col else "ASAS-SN"
                a_type = _clean_str(row["Type"]) if "Type" in row.colnames else "?"
                per_str = ""
                if "Per" in row.colnames:
                    try:
                        p_num = float(row["Per"])
                        if np.isfinite(p_num):
                            per_str = f", P={p_num:.2f}d"
                    except Exception:
                        pass
                notes.append(f"ASAS-SN: {a_id} [{a_type}{per_str}]")
        except Exception as e:
            print(f"    [Lookup ASAS-SN err] {e}")

    # 4. Gaia DR3 Eclipsing Binaries / Variables (VizieR I/358/veb & I/358/vclassre)
    if coord is not None:
        try:
            v = Vizier(columns=["*"], row_limit=1)
            v.TIMEOUT = 10
            res = v.query_region(coord, radius=5 * u.arcsec, catalog="I/358/veb")
            if res and len(res) > 0 and len(res[0]) > 0:
                row = res[0][0]
                per_str = ""
                if "Freq" in row.colnames:
                    try:
                        f_num = float(row["Freq"])
                        if np.isfinite(f_num) and f_num > 0:
                            per_str = f" (P={1.0 / f_num:.2f}d)"
                    except Exception:
                        pass
                notes.append(f"Gaia DR3 EB{per_str}")
            else:
                res2 = v.query_region(coord, radius=5 * u.arcsec, catalog="I/358/vclassre")
                if res2 and len(res2) > 0 and len(res2[0]) > 0:
                    row2 = res2[0][0]
                    cls_col = next((c for c in ("Class", "BestClass") if c in row2.colnames), None)
                    bclass = _clean_str(row2[cls_col]) if cls_col else "Var"
                    notes.append(f"Gaia DR3 Var [{bclass}]")
        except Exception as e:
            print(f"    [Lookup Gaia err] {e}")

    # 5. AAVSO VSX (strict 10-arcsec coordinate match + prints exact distance)
    if coord is not None:
        try:
            v = Vizier(columns=["*"], row_limit=1)
            v.TIMEOUT = 10
            res = v.query_region(coord, radius=10 * u.arcsec, catalog="B/vsx/vsx")
            if res and len(res) > 0 and len(res[0]) > 0:
                row = res[0][0]
                v_name = _clean_str(row["Name"]) if "Name" in row.colnames else "VSX"
                v_type = _clean_str(row["Type"]) if "Type" in row.colnames else "?"
                sep_str = ""
                if "RAJ2000" in row.colnames and "DEJ2000" in row.colnames:
                    try:
                        match_coord = SkyCoord(float(row["RAJ2000"]), float(row["DEJ2000"]), unit="deg")
                        sep_str = f", {coord.separation(match_coord).arcsec:.1f}\""
                    except Exception:
                        pass
                per_str = ""
                if "Period" in row.colnames:
                    try:
                        p_val = float(row["Period"])
                        if np.isfinite(p_val):
                            per_str = f", P={p_val:.2f}d"
                    except Exception:
                        pass
                notes.append(f"VSX: {v_name} [{v_type}{per_str}{sep_str}]")
        except Exception as e:
            print(f"    [Lookup VSX err] {e}")

    # 6. SIMBAD (coordinate match so missing TIC aliases still resolve)
    try:
        simbad = Simbad()
        simbad.TIMEOUT = 10
        simbad.add_votable_fields("otype")
        res = simbad.query_region(coord, radius=10 * u.arcsec) if coord is not None else simbad.query_object(target_name)
        if res is not None and len(res) > 0:
            cols_lower = {c.lower(): c for c in res.colnames}
            otype_col = cols_lower.get("otype")
            id_col = cols_lower.get("main_id")
            otype_val = _clean_str(res[otype_col][0]) if otype_col else ""
            main_id = _clean_str(res[id_col][0]) if id_col else ""
            if otype_val and otype_val not in ("--", "nan", "*"):
                notes.append(f"SIMBAD: {main_id} [{otype_val}]")
    except Exception as e:
        print(f"    [Lookup SIMBAD err] {e}")

    return " | ".join(notes) if notes else "UNCATALOGED / UNKNOWN!"


def analyze_star(target_name):
    lc, lc_coll, ra, dec, status = fetch_lightcurve(target_name)
    if lc is None:
        return {"verdict": status, "is_anomaly": False}

    if len(lc) < 500:
        return {"verdict": "Too Short", "is_anomaly": False}

    if np.nanmedian(lc.flux.value) <= 0:
        return {"verdict": "Too Faint / Bad Flux", "is_anomaly": False}

    # Remove upward flares while keeping downward dimming dips intact
    lc_clean = lc.remove_outliers(sigma_upper=4, sigma_lower=np.inf)

    # Drop <2d isolated glitch islands and strip 0.4d glare edges
    lc_clean = trim_gap_edges(lc_clean, gap_threshold_days=0.2, trim_days=0.4, min_segment_days=2.0)
    if len(lc_clean) < 500:
        return {"verdict": "Too Short After Trim", "is_anomaly": False}

    # Auto-calculate a ~5-day smoothing window so multi-day dips survive
    t_vals = lc_clean.time.value
    dt_days = float(np.nanmedian(np.diff(t_vals)))
    target_win = int(5.0 / max(dt_days, 1e-4))
    max_win = len(lc_clean) - 1 if len(lc_clean) % 2 == 0 else len(lc_clean) - 2
    win = min(target_win, max_win, 5001)
    if win % 2 == 0:
        win -= 1
    win = max(win, 51)

    flat_lc = lc_clean.flatten(window_length=win)
    flux = flat_lc.flux.value

    median = np.median(flux)
    mad = np.median(np.abs(flux - median)) + 1e-9
    sigma_noise = float(1.4826 * mad)

    # Reject super-faint / noisy stars (>3% typical scatter per measurement)
    if sigma_noise > 0.03:
        return {
            "verdict": "Too Noisy / Faint",
            "is_anomaly": False,
            "min_sigma": 0.0,
            "skew": 0.0,
            "period": 0.0,
            "active_transits": 0,
            "rem_sigma": 0.0,
        }

    flux_skew = float(skew(flux))
    min_sigma = float((median - np.min(flux)) / sigma_noise)

    if min_sigma < 6.0 or flux_skew > -1.0:
        return {
            "verdict": "Normal",
            "is_anomaly": False,
            "min_sigma": round(min_sigma, 2),
            "skew": round(flux_skew, 2),
            "period": 0.0,
            "active_transits": 0,
            "rem_sigma": round(min_sigma, 2),
        }

    # Test whether the dips repeat on a regular orbital period (BLS)
    baseline = float(np.nanmax(flat_lc.time.value) - np.nanmin(flat_lc.time.value))
    max_p = min(25.0, max(1.5, baseline * 0.8))
    periods = np.linspace(0.6, max_p, 2500)
    bls = flat_lc.to_periodogram(method="bls", period=periods, duration=[0.05, 0.1, 0.2, 0.4])

    best_period = float(bls.period_at_max_power.value)
    best_dur = float(bls.duration_at_max_power.value)
    best_t0 = float(bls.transit_time_at_max_power.value)

    stats = bls.compute_stats(
        bls.period_at_max_power,
        bls.duration_at_max_power,
        bls.transit_time_at_max_power,
    )
    ll = np.nan_to_num(stats["per_transit_log_likelihood"])
    max_ll = np.max(ll) if len(ll) > 0 else 0.0
    active_transits = int(np.sum(ll > 0.25 * max_ll)) if max_ll > 0 else 0

    # Mask out the best repeating period and check what remains
    mask = flat_lc.create_transit_mask(
        period=best_period, transit_time=best_t0, duration=best_dur * 1.5
    )
    rem_flux = flux[~mask]
    if len(rem_flux) > 100:
        rem_med = np.median(rem_flux)
        rem_mad = np.median(np.abs(rem_flux - rem_med)) + 1e-9
        rem_sigma = float((rem_med - np.min(rem_flux)) / (1.4826 * rem_mad))
    else:
        rem_sigma = 0.0

    if active_transits >= 2 and rem_sigma < 5.0:
        verdict = "Periodic (Planet/Binary)"
        is_anomaly = False
    else:
        verdict = "APERIODIC ANOMALY"
        is_anomaly = True

    plot_path = ""
    catalog_info = ""
    if is_anomaly:
        t_dip = float(flat_lc.time.value[np.argmin(flux)])
        glare_note = check_sky_glare(lc_coll, lc_clean, t_dip)
        cat_note = lookup_star_catalogs(target_name, ra=ra, dec=dec)
        catalog_info = f"{cat_note} | [{glare_note}]"

        safe_name = target_name.replace(" ", "_")
        plot_path = os.path.join(PLOT_DIR, f"{safe_name}.png")
        ax = flat_lc.scatter(label="Flattened Flux", s=2, color="black")
        ax.set_title(
            f"{target_name} | {verdict}\n"
            f"Dip: {min_sigma:.1f}σ | Skew: {flux_skew:.2f} | Residual: {rem_sigma:.1f}σ"
        )
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()

    return {
        "verdict": verdict,
        "is_anomaly": is_anomaly,
        "min_sigma": round(min_sigma, 2),
        "skew": round(flux_skew, 2),
        "period": round(best_period, 3),
        "active_transits": active_transits,
        "rem_sigma": round(rem_sigma, 2),
        "plot_path": plot_path,
        "catalog_info": catalog_info,
    }


def auto_refill_queue(queue_ws, existing_targets, count=10):
    sector = random.randint(1, 70)
    print(f"Queue empty! Fetching fresh TESS stars from Sector {sector}...")
    obs = Observations.query_criteria(
        obs_collection="TESS",
        provenance_name="SPOC",
        sequence_number=sector,
        dataproduct_type="timeseries",
    )
    if obs is None or len(obs) == 0:
        print("  No observations returned for that sector.")
        return 0

    candidates = []
    for t in obs["target_name"]:
        t_str = str(t).strip()
        if t_str.isdigit():
            tic_name = f"TIC {t_str}"
            if tic_name not in existing_targets:
                candidates.append(tic_name)

    candidates = list(dict.fromkeys(candidates))
    if not candidates:
        print("  No new candidates found in that sector.")
        return 0

    chosen = random.sample(candidates, min(count, len(candidates)))
    queue_ws.append_rows(
        [[t, "Pending"] for t in chosen],
        value_input_option="USER_ENTERED",
    )
    print(f"  Added {len(chosen)} new stars to Queue.")
    return len(chosen)


def run_cycle():
    gc = gspread.service_account(filename=CREDS_FILE)
    sh = gc.open(SHEET_NAME)
    queue_ws = sh.worksheet("Queue")
    anom_ws = sh.worksheet("Anomalies")

    rows = queue_ws.get_all_values()
    existing_targets = {r[0].strip() for r in rows[1:] if len(r) > 0 and r[0].strip()}

    pending_rows = []
    for row_idx in range(2, len(rows) + 1):
        row = rows[row_idx - 1]
        target = row[0].strip() if len(row) > 0 else ""
        status = row[1].strip().lower() if len(row) > 1 else ""
        if target and status == "pending":
            pending_rows.append((row_idx, target))

    if not pending_rows:
        added = auto_refill_queue(queue_ws, existing_targets, count=AUTO_REFILL_COUNT)
        if added == 0:
            return
        rows = queue_ws.get_all_values()
        pending_rows = [
            (i, rows[i - 1][0].strip())
            for i in range(2, len(rows) + 1)
            if len(rows[i - 1]) > 1 and rows[i - 1][1].strip().lower() == "pending"
        ]

    batch = pending_rows[:MAX_STARS_PER_CYCLE]
    for row_idx, target in batch:
        print(f"Scanning {target}...")
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        try:
            res = analyze_star(target)
            queue_ws.update(
                range_name=f"B{row_idx}:I{row_idx}",
                values=[[
                    "Done",
                    res["verdict"],
                    res.get("min_sigma", ""),
                    res.get("skew", ""),
                    res.get("period", ""),
                    res.get("active_transits", ""),
                    res.get("rem_sigma", ""),
                    now_str,
                ]],
                value_input_option="USER_ENTERED",
            )

            if res["is_anomaly"]:
                print(f"  [!] APERIODIC ANOMALY FOUND: {target} ({res['catalog_info']})")
                anom_ws.append_row(
                    values=[
                        target,
                        now_str,
                        res["min_sigma"],
                        res["skew"],
                        res["period"],
                        res["active_transits"],
                        res["rem_sigma"],
                        res["plot_path"],
                        res["catalog_info"],
                    ],
                    value_input_option="USER_ENTERED",
                )
            else:
                print(f"  -> {res['verdict']}")

        except Exception as e:
            print(f"  [Error] {target}: {e}")
            queue_ws.update(
                range_name=f"B{row_idx}:C{row_idx}",
                values=[["Error", str(e)[:120]]],
                value_input_option="USER_ENTERED",
            )

        time.sleep(1.5)


if __name__ == "__main__":
    run_cycle()

if __name__ == "__main__":
    run_cycle()
