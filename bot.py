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

SHEET_NAME = "Alien Hunter Mission Control"  # <-- Must match your Google Sheet title!
CREDS_FILE = "service_account.json"
PLOT_DIR = "anomaly_plots"
MAX_STARS_PER_CYCLE = 10
AUTO_REFILL_COUNT = 10
MIN_TMAG = 6.5  # Skip super-bright stars (<6.5 mag) that saturate TESS pixels & cause bleed trails

VIZIER_MIRRORS = [
    "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync",
    "https://vizier.cfa.harvard.edu/viz-bin/tap/sync",
]
SIMBAD_MIRRORS = [
    "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
    "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync",
]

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

    # Block stars bright enough to saturate TESS's CCD sensor
    tmag = first_lc.meta.get("TESSMAG") or first_lc.meta.get("KEPMAG")
    try:
        if tmag is not None and float(tmag) < MIN_TMAG:
            return None, None, None, None, f"Too Bright / Saturated (mag {float(tmag):.2f})"
    except Exception:
        pass

    ra, dec = None, None
    try:
        ra = float(subset.table["s_ra"][0])
        dec = float(subset.table["s_dec"][0])
    except Exception:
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

    try:
        tc = lc_clean.time.value
        gaps = np.where(np.diff(tc) > 0.2)[0]
        edges = [tc[0], tc[-1]]
        for g in gaps:
            edges.extend([tc[g], tc[g + 1]])
        if float(np.min(np.abs(np.array(edges) - t_dip))) < 0.5:
            warnings.append("WARN: Near Gap Edge")
    except Exception:
        pass

    try:
        for seg in lc_coll:
            st = np.asarray(seg.time.value, dtype=float)
            if len(st) == 0 or not (np.nanmin(st) - 0.2 <= t_dip <= np.nanmax(st) + 0.2):
                continue
            if "sap_bkg" not in seg.colnames:
                break

            bkg = np.asarray(seg["sap_bkg"].value, dtype=float)
            flx = np.asarray(seg.flux.value, dtype=float)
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

                if (bkg_sigma >= 5.0 and bkg_pct >= 3.0) or (bkg_pct >= 15.0) or (corr <= -0.5 and bkg_sigma >= 4.0):
                    warnings.append(f"WARN: Sky Glare +{bkg_pct:.0f}% ({bkg_sigma:.0f}σ)")
            break
    except Exception as e:
        print(f"    [Glare chk err] {e}")

    return " | ".join(warnings) if warnings else "Clean Sky"


def _tap_query(endpoints, adql, timeout=20):
    last_err = None
    for endpoint in endpoints:
        try:
            r = requests.get(
                endpoint,
                params={"request": "doQuery", "lang": "adql", "format": "json", "query": adql},
                timeout=timeout,
            )
            r.raise_for_status()
            js = r.json()
            cols = [m["name"] for m in js.get("metadata", [])]
            return [dict(zip(cols, row)) for row in js.get("data", [])]
        except Exception as e:
            last_err = e
    raise last_err


def lookup_star_catalogs(target_name, ra=None, dec=None):
    """Query NASA TOI, LIVE VSX, TESS EBs, ASAS-SN, Gaia DR3, and SIMBAD with mirror failover."""
    notes = []
    errors = 0
    upper = target_name.upper().strip()
    tic_num = upper.replace("TIC", "").strip() if upper.startswith("TIC") else None

    coord = None
    if ra is not None and dec is not None:
        try:
            coord = SkyCoord(float(ra), float(dec), unit="deg")
            ra_deg, dec_deg = float(ra), float(dec)
        except Exception:
            coord = None

    print(f"    [Lookup] {target_name} @ ra={ra}, dec={dec}")

    # 1. NASA Exoplanet Archive (TOIs / Confirmed Planets)
    if tic_num and tic_num.isdigit():
        try:
            url = (
                "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
                f"?query=select+toi,tfopwg_disp,pl_orbper+from+toi+where+tid={tic_num}&format=json"
            )
            r = requests.get(url, timeout=15)
            if r.status_code == 200 and r.json():
                d = r.json()[0]
                disp = d.get("tfopwg_disp", "?")
                per = d.get("pl_orbper")
                per_str = f", P={float(per):.2f}d" if per else ""
                notes.append(f"TOI-{d.get('toi')} ({disp}{per_str})")
        except Exception as e:
            errors += 1
            print(f"    [Lookup TOI err] {e}")

    # 2. LIVE AAVSO VSX API (15 arcsec = 0.0042 deg)
    if coord is not None:
        try:
            r = requests.get(
                "https://www.aavso.org/vsx/index.php",
                params={
                    "view": "api.list",
                    "ra": f"{ra_deg:.6f}",
                    "dec": f"{dec_deg:.6f}",
                    "radius": "0.0042",
                    "format": "json",
                },
                timeout=15,
            )
            if r.status_code == 200:
                objs = r.json().get("VSXObjects", {}).get("VSXObject", [])
                if isinstance(objs, dict):
                    objs = [objs]
                if objs:
                    best = min(
                        objs,
                        key=lambda o: coord.separation(SkyCoord(float(o["RA2000"]), float(o["Declination2000"]), unit="deg")).arcsec,
                    )
                    sep = coord.separation(SkyCoord(float(best["RA2000"]), float(best["Declination2000"]), unit="deg")).arcsec
                    p_val = best.get("Period")
                    per_str = f", P={float(p_val):.2f}d" if p_val else ""
                    notes.append(f"VSX: {best.get('Name')} [{best.get('VariabilityType', '?')}{per_str}, {sep:.1f}\"]")
        except Exception as e:
            errors += 1
            print(f"    [Lookup VSX err] {e}")

    if coord is not None:
        # 3. TESS EB Catalog (Prsa+ 2022)
        try:
            rows = _tap_query(
                VIZIER_MIRRORS,
                f"SELECT TOP 1 * FROM \"J/ApJS/258/16/tess-ebs\" WHERE 1=CONTAINS(POINT('ICRS', RAJ2000, DEJ2000), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, 0.0028))",
            )
            if rows:
                row = rows[0]
                per_val = next((row.get(k) for k in ("Per", "Period", "P0") if row.get(k) is not None), None)
                per_str = f" (P={float(per_val):.2f}d)" if per_val is not None else ""
                notes.append(f"TESS EB{per_str}")
        except Exception as e:
            errors += 1
            print(f"    [Lookup TESS-EB err] {e}")

        # 4. TESS Ten Thousand EB Catalog (Kostov+ 2025)
        try:
            rows = _tap_query(
                VIZIER_MIRRORS,
                f"SELECT TOP 1 * FROM \"J/ApJS/279/50/table2\" WHERE 1=CONTAINS(POINT('ICRS', RAJ2000, DEJ2000), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, 0.0028))",
            )
            if rows:
                notes.append("TESS-10k EB")
        except Exception as e:
            errors += 1
            print(f"    [Lookup TESS-10k err] {e}")

        # 5. ASAS-SN Variable Stars (II/366/catalog)
        try:
            rows = _tap_query(
                VIZIER_MIRRORS,
                f"SELECT TOP 3 * FROM \"II/366/catalog\" WHERE 1=CONTAINS(POINT('ICRS', RAJ2000, DEJ2000), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, 0.0028))",
            )
            if rows:
                row = rows[0]
                a_id = row.get("ASASSN-V") or row.get("Name") or "ASAS-SN"
                a_type = row.get("Type") or "?"
                p_val = row.get("Per")
                per_str = f", P={float(p_val):.2f}d" if p_val is not None else ""
                notes.append(f"ASAS-SN: {a_id} [{a_type}{per_str}]")
        except Exception as e:
            errors += 1
            print(f"    [Lookup ASAS-SN err] {e}")

        # 6. Gaia DR3 Eclipsing Binaries (I/358/veb) & Variables (I/358/vclassre)
        try:
            rows = _tap_query(
                VIZIER_MIRRORS,
                f"SELECT TOP 1 * FROM \"I/358/veb\" WHERE 1=CONTAINS(POINT('ICRS', RA_ICRS, DE_ICRS), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, 0.0015))",
            )
            if rows:
                f_val = rows[0].get("Freq")
                per_str = f" (P={1.0 / float(f_val):.2f}d)" if f_val and float(f_val) > 0 else ""
                notes.append(f"Gaia DR3 EB{per_str}")
            else:
                rows2 = _tap_query(
                    VIZIER_MIRRORS,
                    f"SELECT TOP 1 * FROM \"I/358/vclassre\" WHERE 1=CONTAINS(POINT('ICRS', RA_ICRS, DE_ICRS), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, 0.0015))",
                )
                if rows2:
                    notes.append(f"Gaia DR3 Var [{rows2[0].get('Class', '?')}]")
        except Exception as e:
            errors += 1
            print(f"    [Lookup Gaia err] {e}")

        # 7. SIMBAD (mirror failover)
        try:
            rows = _tap_query(
                SIMBAD_MIRRORS,
                f"SELECT TOP 5 main_id, otype, ra, dec FROM basic WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, 0.0028))",
            )
            if rows:
                best = min(
                    rows,
                    key=lambda rw: coord.separation(SkyCoord(float(rw["ra"]), float(rw["dec"]), unit="deg")).arcsec,
                )
                otype = str(best.get("otype") or "").strip()
                if otype and otype not in ("--", "nan", "*"):
                    notes.append(f"SIMBAD: {best.get('main_id')} [{otype}]")
        except Exception as e:
            errors += 1
            print(f"    [Lookup SIMBAD err] {e}")

    if notes:
        if errors >= 4:
            notes.append("(Some catalogs offline)")
        return " | ".join(notes)
    if errors >= 4:
        return "CATALOG API OFFLINE (Check Later)"
    return "UNCATALOGED / UNKNOWN!"


def analyze_star(target_name):
    lc, lc_coll, ra, dec, status = fetch_lightcurve(target_name)
    if lc is None:
        return {"verdict": status, "is_anomaly": False}

    if len(lc) < 500:
        return {"verdict": "Too Short", "is_anomaly": False}

    if np.nanmedian(lc.flux.value) <= 0:
        return {"verdict": "Too Faint / Bad Flux", "is_anomaly": False}

    lc_clean = lc.remove_outliers(sigma_upper=4, sigma_lower=np.inf)
    lc_clean = trim_gap_edges(lc_clean, gap_threshold_days=0.2, trim_days=0.4, min_segment_days=2.0)
    if len(lc_clean) < 500:
        return {"verdict": "Too Short After Trim", "is_anomaly": False}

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

    # --- Pass 1A: Search on a local ±45d window around deepest dip (immune to multi-year drift!) ---
    t_dip = float(flat_lc.time.value[np.argmin(flux)])
    local_mask = np.abs(flat_lc.time.value - t_dip) <= 45.0
    local_lc = flat_lc[local_mask] if np.sum(local_mask) >= 500 else flat_lc

    loc_base = float(np.nanmax(local_lc.time.value) - np.nanmin(local_lc.time.value))
    max_p = min(25.0, max(1.5, loc_base * 0.8))
    bls_loc = local_lc.to_periodogram(method="bls", period=np.linspace(0.6, max_p, 2500), duration=[0.05, 0.1, 0.2, 0.4])
    coarse_p = float(bls_loc.period_at_max_power.value)

    # --- Pass 1B: Fine-tune period across ALL years & check P/2, P/3 harmonics ---
    best_bls = None
    best_power = -1.0
    for cand in (coarse_p, coarse_p / 2.0, coarse_p / 3.0):
        if cand < 0.55:
            continue
        try:
            p_lo = max(0.5, cand * 0.96)
            p_hi = min(26.0, max(p_lo + 0.05, cand * 1.04))
            durs = [d for d in (0.05, 0.1, 0.2, 0.4) if d < p_lo * 0.8] or [p_lo * 0.3]
            bls_fine = flat_lc.to_periodogram(method="bls", period=np.linspace(p_lo, p_hi, 800), duration=durs)
            pwr = float(bls_fine.max_power.value)
            if pwr > best_power:
                best_power = pwr
                best_bls = bls_fine
        except Exception:
            pass

    if best_bls is None:
        best_bls = bls_loc

    best_period = float(best_bls.period_at_max_power.value)
    best_dur = float(best_bls.duration_at_max_power.value)
    best_t0 = float(best_bls.transit_time_at_max_power.value)

    stats = best_bls.compute_stats(
        best_bls.period_at_max_power,
        best_bls.duration_at_max_power,
        best_bls.transit_time_at_max_power,
    )
    ll = np.nan_to_num(stats["per_transit_log_likelihood"])
    max_ll = np.max(ll) if len(ll) > 0 else 0.0
    active_transits = int(np.sum(ll > 0.25 * max_ll)) if max_ll > 0 else 0

    mask = flat_lc.create_transit_mask(
        period=best_period, transit_time=best_t0, duration=best_dur * 1.8
    )
    rem_flux = flux[~mask]
    if len(rem_flux) > 100:
        rem_med = np.median(rem_flux)
        rem_mad = np.median(np.abs(rem_flux - rem_med)) + 1e-9
        rem_sigma = float((rem_med - np.min(rem_flux)) / (1.4826 * rem_mad))
    else:
        rem_sigma = 0.0

    if active_transits >= 2 and rem_sigma < 5.0:
        base_verdict = "Periodic (Planet/Binary)"
        is_anomaly = False
    elif active_transits >= 2 and len(rem_flux) > 200:
        # --- Pass 2: Fine search for secondary eclipses at the exact refined period ---
        is_secondary_eb = False
        try:
            rem_lc = flat_lc[~mask]
            p_lo = max(0.5, best_period * 0.985)
            p_hi = min(26.0, max(p_lo + 0.02, best_period * 1.015))
            durs2 = [d for d in (0.05, 0.1, 0.2, 0.4) if d < p_lo * 0.8] or [p_lo * 0.3]
            bls2 = rem_lc.to_periodogram(method="bls", period=np.linspace(p_lo, p_hi, 500), duration=durs2)

            sec_p = float(bls2.period_at_max_power.value)
            sec_dur = float(bls2.duration_at_max_power.value)
            sec_t0 = float(bls2.transit_time_at_max_power.value)
            stats2 = bls2.compute_stats(
                bls2.period_at_max_power,
                bls2.duration_at_max_power,
                bls2.transit_time_at_max_power,
            )
            ll2 = np.nan_to_num(stats2["per_transit_log_likelihood"])
            max_ll2 = np.max(ll2) if len(ll2) > 0 else 0.0
            sec_transits = int(np.sum(ll2 > 0.25 * max_ll2)) if max_ll2 > 0 else 0

            mask2 = flat_lc.create_transit_mask(period=sec_p, transit_time=sec_t0, duration=sec_dur * 1.8)
            rem_flux2 = flux[~(mask | mask2)]
            if len(rem_flux2) > 100:
                r2_med = np.median(rem_flux2)
                r2_mad = np.median(np.abs(rem_flux2 - r2_med)) + 1e-9
                rem_sigma2 = float((r2_med - np.min(rem_flux2)) / (1.4826 * r2_mad))
                if sec_transits >= 2 and rem_sigma2 < 5.0:
                    is_secondary_eb = True
                    rem_sigma = rem_sigma2
        except Exception:
            pass

        if is_secondary_eb:
            base_verdict = "Periodic Binary (Primary+Secondary)"
            is_anomaly = False
        else:
            base_verdict = "APERIODIC ANOMALY"
            is_anomaly = True
    else:
        base_verdict = "APERIODIC ANOMALY"
        is_anomaly = True

    cat_note = lookup_star_catalogs(target_name, ra=ra, dec=dec)
    verdict = f"{base_verdict} | {cat_note}"

    plot_path = ""
    catalog_info = ""
    if is_anomaly:
        glare_note = check_sky_glare(lc_coll, lc_clean, t_dip)
        catalog_info = f"{cat_note} | [{glare_note}]"

        safe_name = target_name.replace(" ", "_")
        plot_path = os.path.join(PLOT_DIR, f"{safe_name}.png")
        ax = flat_lc.scatter(label="Flattened Flux", s=2, color="black")
        ax.set_title(
            f"{target_name} | {base_verdict}\n"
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
    sector = random.randint(1, 90)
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
