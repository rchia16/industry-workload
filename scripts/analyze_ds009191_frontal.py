"""Describe frontal hemoglobin changes in one ds009191 N-back recording.

Requires h5py, NumPy, pandas, SciPy, Matplotlib, and NiBabel.
Use --help for the recording, template, and output arguments.
"""

import argparse
import html
import warnings
from pathlib import Path

import h5py
import matplotlib
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage, signal, stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

WAVES = (690, 905)
SPECIES = ("HbO", "HbR")
CONDITIONS = ("1-Back", "2-Back")
PHASES = {"Early": (5, 15), "Middle": (20, 30), "Late": (40, 50)}
COLORS = {"Rest": "#edf0f4", "Control": "#ddd9ed", "1-Back": "#d0eae4", "2-Back": "#f6dbbe"}
# Prahl OMLC extinction coefficients, in L/(mol cm), with 905 nm interpolated.
EXTINCTION = np.array([[276., 2051.96], [1207.6, 768.62]])


def spans(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2])


def read_recording(path):
    stem = path.name.removesuffix("_nirs.snirf")
    session = stem.rsplit("_task-", 1)[0]

    def tsv(name):
        return pd.read_csv(path.with_name(name + ".tsv"), sep="\t")

    events = tsv(stem + "_events").sort_values("onset").reset_index(drop=True)
    channels = tsv(stem + "_channels")
    optodes = tsv(session + "_optodes").set_index("name", verify_integrity=True)
    coords = pd.read_json(path.with_name(session + "_coordsystem.json"), typ="series")
    if (coords.NIRSCoordinateSystem, coords.NIRSCoordinateUnits) != ("MNI152NLin2009bSym", "mm"):
        raise ValueError("Expected MNI152NLin2009bSym coordinates in mm")
    sums = channels[channels.name.str.endswith("-sum") & channels.wavelength_nominal.isin(WAVES)]
    paired = sums.assign(column=sums.index).pivot(
        index=["source", "detector"], columns="wavelength_nominal", values="column"
    ).reindex(columns=WAVES).dropna()
    source, detector = [optodes.loc[paired.index.get_level_values(k), ["x", "y", "z"]].to_numpy(float)
                        for k in ("source", "detector")]
    if not np.isfinite([source, detector]).all():
        raise ValueError("Invalid optode coordinates")
    distance = np.linalg.norm(source - detector, axis=1)
    short = (distance > 0) & (distance <= 10)
    long = (source[:, 1] > 50) & (distance >= 15) & (distance <= 40)
    select = short | long
    pairs = paired.index.to_frame(index=False).loc[select].reset_index(drop=True)
    pairs[["x_mm", "y_mm", "z_mm"]] = ((source + detector) / 2)[select]
    pairs["separation_mm"] = distance[select]
    pairs["kind"] = np.where(short[select], "short", "frontal")
    indices, inverse = np.unique(paired.to_numpy(int)[select].ravel(), return_inverse=True)
    with h5py.File(path) as recording:
        data = recording["nirs/data1"]
        times = data["time"][:]
        raw = data["dataTimeSeries"]
        if raw.shape != (len(times), len(channels)):
            raise ValueError("SNIRF and channel sidecar disagree")
        intensity = raw[:, indices][:, inverse].reshape(len(times), len(pairs), 2)
        aux = next(group for name, group in recording["nirs"].items()
                   if name.startswith("aux") and group["name"].asstr()[()] == "nirs-physio_counts")
        pulse_time, pulse = aux["time"][:], aux["dataTimeSeries"][:].ravel()
    steps = np.diff(times)
    dt = np.median(steps)
    if not np.isfinite(times).all() or dt <= 0 or not np.allclose(steps, dt, rtol=.02):
        raise ValueError("Expected a regularly sampled N-back recording")
    start = events.onset.to_numpy()
    end = start + events.duration.to_numpy()
    if (not np.isfinite([start, end]).all() or np.any(end <= start)
            or np.any(start[1:] < end[:-1] - 1e-6) or start[0] < times[0]
            or end[-1] > times[-1] + dt or events.iloc[0].trial_type != "Rest"
            or not set(CONDITIONS) <= set(events.trial_type)):
        raise ValueError("Expected valid rest and workload annotations within the recording")
    return times, 1 / dt, intensity, pairs, events, pulse_time, pulse


def preprocess(intensity, fs):
    good = np.isfinite(intensity) & (intensity > 0)
    od = -np.log(intensity, where=good, out=np.full(intensity.shape, np.nan))
    sos = signal.butter(4, .2, fs=fs, output="sos")
    halo = np.ones(2 * round(fs) + 1, dtype=bool)
    filtered = np.full_like(od, np.nan)
    clean_raw = np.full_like(od, np.nan)
    audit, exclusions = [], []
    for pair, values in enumerate(od.transpose(1, 0, 2)):
        valid = good[:, pair].all(axis=1)
        row = dict(invalid_samples=int((~valid).sum()), motion_samples=0, reason="")
        audit.append(row)
        if valid.mean() < .95:
            row["reason"] = "invalid intensity above 5%"
            continue
        if np.any(np.ptp(values[valid], axis=0) <= 1e-8):
            row["reason"] = "flat wavelength"
            continue
        values = values - np.median(values[valid], axis=0)
        diff = np.diff(values, axis=0)
        center = np.nanmedian(diff, axis=0)
        scale = 1.4826 * np.nanmedian(np.abs(diff - center), axis=0)
        spikes = np.r_[False, (np.abs(diff - center) > 8 * np.maximum(scale, 1e-7)).any(axis=1)]
        motion = ndimage.binary_dilation(spikes, structure=halo)
        row["motion_samples"] = int(motion.sum())
        use = valid & ~motion
        for start, stop in spans(use):
            if stop - start < np.ceil(20 * fs):
                continue
            segment = values[start:stop]
            filtered[start:stop, pair] = signal.sosfiltfilt(sos, segment, axis=0)
            clean_raw[start:stop, pair] = segment
        masks = {"invalid intensity": ~valid, "motion": motion,
                 "clean span shorter than 20 s": use & ~np.isfinite(filtered[:, pair, 0])}
        for reason, mask in masks.items():
            exclusions.extend((pair, start, stop, reason) for start, stop in spans(mask))
        if not np.isfinite(filtered[:, pair]).any():
            row["reason"] = "no clean span of 20 s"
    return clean_raw, filtered, audit, exclusions


def task_design(times, fs, events):
    elapsed = times - times[0]
    hrf_time = np.arange(0, 32, 1 / fs)
    hrf = stats.gamma.pdf(hrf_time, 6) - stats.gamma.pdf(hrf_time, 16) / 6
    hrf /= hrf.sum()
    task = []
    for condition in (*CONDITIONS, "Control"):
        block = np.zeros(len(times))
        for event in events[events.trial_type == condition].itertuples():
            block[(times >= event.onset) & (times < event.onset + event.duration)] = 1
        if block.any():
            response = signal.fftconvolve(block, hrf)[:len(times)]
            task.extend((response, np.gradient(response)))
    duration = elapsed[-1] + 1 / fs
    drift = [np.ones(len(times))]
    drift.extend(np.cos(np.pi * k * elapsed / duration)
                 for k in range(1, int(2 * duration / 100) + 1))
    return np.column_stack(task), np.column_stack(drift)


def regress_scalp(long, short, task, drift):
    common = np.isfinite(long).all(axis=1) & np.isfinite(short).all(axis=1)
    if common.mean() < .5:
        return None
    short = short - short[common].mean(axis=0)
    no_scalp = np.column_stack((task, drift))
    with_scalp = np.column_stack((no_scalp, short))
    outputs = []
    for design in (no_scalp, with_scalp):
        beta, _, rank, _ = np.linalg.lstsq(design[common], long[common], rcond=None)
        if rank != design.shape[1]:
            return None
        out = np.full_like(long, np.nan)
        out[common] = long[common] - design[common, task.shape[1]:] @ beta[task.shape[1]:]
        outputs.append(out)
    return outputs


def to_hemoglobin(od, distance_mm):
    # OMLC values use base-10 absorbance and cm. OD above uses natural logs.
    matrix = np.log(10) * EXTINCTION * (distance_mm / 10) * 6
    return (od @ np.linalg.inv(matrix).T) * 1e6


def correct(times, fs, values, pairs, events, audit):
    task, drift = task_design(times, fs, events)
    before, after = [np.full_like(values, np.nan) for _ in range(2)]
    initial_rest = events.iloc[0]
    rest = (times >= initial_rest.onset + 3) & (times < initial_rest.onset + 8)
    xyz = pairs[["x_mm", "y_mm", "z_mm"]].to_numpy()
    short_ids = np.flatnonzero(pairs.kind.eq("short") & ~pd.DataFrame(audit).reason.astype(bool))
    frontal_ids = np.flatnonzero(pairs.kind.eq("frontal"))
    for idx in frontal_ids:
        if audit[idx]["reason"]:
            continue
        distances = np.linalg.norm(xyz[short_ids] - xyz[idx], axis=1)
        nearby = np.flatnonzero(distances <= 15)
        for pos in nearby[np.argsort(distances[nearby], kind="stable")]:
            short_idx = short_ids[pos]
            fitted = regress_scalp(values[:, idx], values[:, short_idx], task, drift)
            if fitted is None or np.isfinite(fitted[0][rest]).all(axis=1).mean() < .8:
                continue
            for target, result in zip((before, after), fitted):
                result -= np.nanmedian(result[rest], axis=0)
                target[:, idx] = to_hemoglobin(result, pairs.separation_mm.iat[idx])
            audit[idx].update(short_pair=int(short_idx), short_midpoint_distance_mm=distances[pos],
                              usable_samples=int(np.isfinite(after[:, idx, 0]).sum()))
            break
        else:
            audit[idx]["reason"] = "no usable local scalp pair or common baseline"
    return before, after


def median(values, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(values, axis=axis)


def summarize(times, after, pairs, events):
    blocks = list(events[events.trial_type.isin(CONDITIONS)].itertuples())
    regions = {"All frontal": np.ones(len(pairs), bool), "Left": pairs.x_mm < -5,
               "Right": pairs.x_mm > 5}
    valid = np.isfinite(after).all(axis=2)
    rows, phase_values = [], {}
    for block in blocks:
        for phase, (begin, end) in {**PHASES, "Whole block": (0, block.duration)}.items():
            keep = (times >= block.onset + begin) & (times < block.onset + end)
            eligible = valid[keep].mean(axis=0) >= .8
            data = after[keep][:, eligible]
            channel_means = np.full((len(pairs), 2), np.nan)
            channel_means[eligible] = np.nanmean(data, axis=0)
            phase_values[block.Index, phase] = channel_means
            for region, region_mask in regions.items():
                select = np.asarray(region_mask)[eligible]
                trace = median(data[:, select], axis=1)
                for k, species in enumerate(SPECIES):
                    y = trace[:, k]
                    good = np.isfinite(y)
                    row = dict(block=block.Index, onset_s=block.onset, condition=block.trial_type,
                               phase=phase, region=region, species=species, pairs=int(select.sum()),
                               valid_samples=int(good.sum()))
                    if good.mean() >= .8:
                        secs = times[keep][good] - block.onset
                        y = y[good]
                        row.update(mean_uM=y.mean(), sd_uM=y.std(), peak_uM=y.max(),
                                   peak_s=secs[y.argmax()], trough_uM=y.min(), trough_s=secs[y.argmin()])
                    rows.append(row)
    maps = []
    for phase in PHASES:
        all_blocks = np.stack([phase_values[block.Index, phase] for block in blocks])
        common = np.isfinite(all_blocks).all(axis=(0, 2))
        for idx in np.flatnonzero(common):
            for k, species in enumerate(SPECIES):
                low, high = [all_blocks[[b.trial_type == c for b in blocks], idx, k].mean()
                             for c in CONDITIONS]
                maps.append(dict(pair=idx, phase=phase, species=species,
                                 low_uM=low, high_uM=high, high_minus_low_uM=high-low))
    maps = pd.DataFrame(maps, columns=["pair", "phase", "species", "low_uM", "high_uM", "high_minus_low_uM"])
    stats_table = pd.DataFrame(rows)
    return stats_table, maps, blocks


def save(fig, out, name):
    for suffix in ("png", "svg"):
        fig.savefig(out / f"{name}.{suffix}", dpi=155, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def session_plot(times, before, after, filtered, pairs, events, out):
    fig, axes = plt.subplots(2, 2, figsize=(13, 6), sharex=True, sharey="row", layout="constrained")
    for species, axs in enumerate(axes):
        for mask, side, ax in zip((pairs.x_mm < -5, pairs.x_mm > 5), ("Left", "Right"), axs):
            for event in events.itertuples():
                ax.axvspan(event.onset, event.onset + event.duration, color=COLORS.get(event.trial_type, "#eeeeee"))
                if species == 0:
                    ax.text(event.onset + event.duration / 2, .98, event.trial_type, ha="center",
                            va="top", fontsize=7, transform=ax.get_xaxis_transform())
            ax.plot(times, median(before[:, mask, species], 1), color="#747884", lw=1, label="Before scalp adjustment")
            ax.plot(times, median(after[:, mask, species], 1), color="#174c79", lw=1.4, label="Scalp-adjusted")
            ax.set(ylabel=f"{SPECIES[species]} change (µM)", title=f"{side} frontal")
    axes[0, 1].legend(loc="lower right", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Recording time (s)")
    fig.suptitle("Full-session frontal hemoglobin")
    save(fig, out, "session")

    fig, axes = plt.subplots(2, 1, figsize=(12, 4.5), sharex=True, layout="constrained")
    for k, ax in enumerate(axes):
        for mask, side, color in [(pairs.x_mm < -5, "Left", "#174c79"), (pairs.x_mm > 5, "Right", "#9b482b")]:
            short = pairs.kind.eq("short") & (pairs.y_mm > 50) & mask
            trace = median(filtered[:, short, k], 1)
            rest = events.iloc[0].onset
            trace -= median(trace[(times >= rest + 3) & (times < rest + 8)], 0)
            ax.plot(times, trace, label=side, color=color, lw=1)
        for event in events.itertuples():
            ax.axvspan(event.onset, event.onset + event.duration, color=COLORS.get(event.trial_type, "#eee"))
        ax.set_ylabel(f"{WAVES[k]} nm OD")
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("Recording time (s)")
    fig.suptitle("Short-separation frontal scalp signals")
    save(fig, out, "scalp")


def block_plot(times, fs, after, blocks, events, out):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharex=True, sharey="row", layout="constrained")
    grid = np.arange(-10, max(b.duration for b in blocks) + 10, 1 / fs)
    for k, axs in enumerate(axes):
        whole = median(after[:, :, k], 1)
        for condition, ax in zip(CONDITIONS, axs):
            aligned = []
            descriptions = []
            for idx, b in enumerate(b for b in blocks if b.trial_type == condition):
                pos = np.clip(np.searchsorted(times, b.onset + grid), 1, len(times) - 1)
                left = pos - 1
                pos = np.where(abs(times[left] - b.onset - grid) < abs(times[pos] - b.onset - grid), left, pos)
                trace = whole[pos].copy()
                trace[(b.onset + grid < times[0]) | (grid >= b.duration + 10)
                      | (b.onset + grid > times[-1])] = np.nan
                aligned.append(trace)
                prev, nxt = events.trial_type.iloc[b.Index-1], events.trial_type.iloc[b.Index+1]
                descriptions.append(f"{idx+1}: {prev} → {nxt}")
                ax.plot(grid, trace, lw=1, alpha=.7, label=descriptions[-1])
                ax.axvline(b.duration, color=".6", lw=.7)
            eligible = np.isfinite(aligned).all(axis=0)
            mean = np.full(len(grid), np.nan)
            mean[eligible] = np.mean(np.asarray(aligned)[:, eligible], axis=0)
            ax.plot(grid, mean, color="#1e2633", lw=2, label="Block mean")
            for start, end in PHASES.values():
                ax.axvspan(start, end, color=COLORS[condition], alpha=.65, zorder=0)
            ax.axvline(0, color=".4", lw=.8)
            ax.axhline(0, color=".7", lw=.65)
            ax.set(title=condition, ylabel=f"{SPECIES[k]} change (µM)")
            if k == 0:
                ax.legend(fontsize=7, loc="best")
    for ax in axes[-1]:
        ax.set_xlabel("Seconds from block onset")
    fig.suptitle("Scalp-adjusted responses by block")
    save(fig, out, "blocks")


def head_projection(path):
    if path is None:
        return None
    image = nib.as_closest_canonical(nib.load(path))
    data = image.get_fdata(dtype=np.float32)
    x0, y0, z0 = image.affine[:3, 3]
    dx, dy, dz = np.diag(image.affine[:3, :3])
    y = y0 + np.arange(data.shape[1]) * dy
    projection = data[:, y > 35, :].max(axis=1)
    extent = (x0-dx/2, x0+dx*(data.shape[0]-.5), z0-dz/2, z0+dz*(data.shape[2]-.5))
    return projection.T, extent


def map_plots(maps, pairs, template, out):
    frontal = pairs[pairs.kind.eq("frontal")]
    background = head_projection(template)
    for species in SPECIES:
        table = maps[maps.species.eq(species)]
        columns = ("low_uM", "high_uM", "high_minus_low_uM")
        limit = max(.01, np.quantile(np.abs(table[list(columns)].to_numpy()), .98)) if len(table) else 1
        fig, axes = plt.subplots(3, 3, figsize=(11, 9), sharex=True, sharey=True, layout="constrained")
        for i, (phase, window) in enumerate(PHASES.items()):
            subset = table[table.phase.eq(phase)].set_index("pair")
            for j, (column, name) in enumerate(zip(columns, (*CONDITIONS, "2-Back − 1-Back"))):
                ax = axes[i, j]
                if background is not None:
                    pixels, extent = background
                    ax.imshow(np.ma.masked_less_equal(pixels, 0), origin="lower", extent=extent,
                              cmap="gray_r", alpha=.24,
                              vmin=0, vmax=np.percentile(pixels[pixels > 0], 99))
                missing = frontal.index.difference(subset.index)
                ax.scatter(frontal.loc[missing, "x_mm"], frontal.loc[missing, "z_mm"], s=8, color="#959aa2")
                points = frontal.loc[subset.index]
                scatter = ax.scatter(points.x_mm, points.z_mm, c=subset[column], cmap="RdBu_r",
                                     vmin=-limit, vmax=limit, s=19, edgecolors="#555", linewidths=.18)
                ax.set(xlim=(-90, 90), ylim=(-8, 95), aspect="equal")
                if i == 0:
                    ax.set_title(name)
                if j == 0:
                    ax.set_ylabel(f"{phase} {window[0]}–{window[1]} s · {len(points)} pairs\nMNI z (mm)")
                if i == 2:
                    ax.set_xlabel("Left ← MNI x (mm) → Right")
        fig.colorbar(scatter, ax=axes, label=f"{species} change (µM)", shrink=.8, extend="both")
        note = "MNI head template" if background is not None else "MNI channel positions"
        fig.suptitle(f"Scalp-adjusted frontal {species} · {note}\nGray dots mark excluded channels")
        save(fig, out, f"map-{species.lower()}")


def pulse_check(pulse_time, pulse, fs, raw_od, filtered, pairs, out):
    pulse_fs = 1 / np.median(np.diff(pulse_time))
    pf, power = signal.welch(pulse, fs=pulse_fs, nperseg=min(512, len(pulse)))
    band = (pf >= .6) & (pf <= 2)
    peak = pf[band][np.argmax(power[band])]
    before, after = [], []
    frontal = np.flatnonzero(pairs.kind.eq("frontal"))
    nperseg = round(16 * fs)
    for idx in frontal:
        for start, stop in spans(np.isfinite(filtered[:, idx]).all(axis=1)):
            freqs, p = signal.welch(raw_od[start:stop, idx], fs=fs, nperseg=nperseg, axis=0)
            _, q = signal.welch(filtered[start:stop, idx], fs=fs, nperseg=nperseg, axis=0)
            before.extend(p.T)
            after.extend(q.T)
    if not before:
        raise ValueError("No clean frontal spans for cardiac attenuation check")
    p, q = np.median(before, axis=0), np.median(after, axis=0)
    around = abs(freqs - peak) <= .15
    attenuation = 10 * np.log10(p[around].sum() / max(q[around].sum(), np.finfo(float).tiny))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), layout="constrained")
    axes[0].semilogy(pf, power)
    axes[0].set(title="Auxiliary pulse", xlabel="Frequency (Hz)", ylabel="Counts²/Hz", xlim=(.3, 2.3))
    axes[1].semilogy(freqs, p, label="Before low-pass")
    axes[1].semilogy(freqs, q, label="After low-pass")
    axes[1].legend()
    axes[1].set(title="Median frontal optical-density spectrum", xlabel="Frequency (Hz)",
                ylabel="OD²/Hz", xlim=(0, fs / 2))
    for ax in axes:
        ax.axvline(peak, ls="--", color="#a84d2b", lw=1)
    fig.suptitle(f"Pulse peak {peak:.2f} Hz · frontal attenuation {attenuation:.1f} dB near pulse")
    save(fig, out, "pulse")
    return peak, attenuation


def write_report(out, recording, pairs, audit, stats_table, maps, contrasts, pulse, template):
    import base64

    plot_names = ["session", "blocks", "map-hbo", "map-hbr", "scalp", "pulse"]
    figures = []
    for name in plot_names:
        encoded = base64.b64encode((out / f"{name}.png").read_bytes()).decode()
        figures.append(f'<figure><img alt="{name}" src="data:image/png;base64,{encoded}"></figure>')
    frontal = pairs.kind.eq("frontal")
    selected = audit.reason.eq("") & frontal
    counts = maps.groupby("phase", sort=False).pair.nunique().reindex(PHASES, fill_value=0)
    summary = stats_table.loc[stats_table.phase.eq("Whole block") & stats_table.region.eq("All frontal"),
                             ["condition", "onset_s", "species", "mean_uM", "sd_uM", "peak_uM",
                              "peak_s", "trough_uM", "trough_s", "pairs", "valid_samples"]]
    frontal_contrasts = contrasts[contrasts.region.eq("All frontal")].drop(columns="region")
    map_notes = ("Channel midpoints are overlaid on the matching MNI152NLin2009bSym head template."
                 if template else "The map shows nominal MNI channel locations without an anatomical backdrop.")
    stem = html.escape(recording.name)
    sources = ('<a href="https://omlc.org/spectra/hemoglobin/summary.html">OMLC extinction spectra</a> · '
               '<a href="https://www.templateflow.org/templates/MNI152NLin2009bSym/">Fonov et al. / TemplateFlow MNI template</a> · '
               '<a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC3254723/">Short-separation regression</a>')
    report = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Frontal HbO and HbR during N-back</title>
<style>body{{font:16px system-ui;color:#202936;margin:3rem auto;padding:0 1rem;max-width:1150px}} img{{width:100%}}
figure{{margin:1.25rem 0}} table{{border-collapse:collapse;font-size:.85rem}} th,td{{padding:.35rem .45rem;text-align:right;border-bottom:1px solid #ddd}}
p{{max-width:85ch;line-height:1.55}} h1,h2{{color:#173653}}</style>
<body><h1>Frontal HbO and HbR during N-back</h1><p>{stem}</p>
<p>Scalp adjustment retained {selected.sum()} of {frontal.sum()} frontal pairs. The map contrasts use identical channels across both conditions and both repetitions.
Common coverage is {", ".join(f"{phase.lower()} {count}" for phase, count in counts.items())} pairs.
The auxiliary pulse peak was {pulse[0]:.2f} Hz. Median frontal optical-density power dropped by {pulse[1]:.1f} dB near that frequency after low-pass filtering.</p>
<h2>Whole-block descriptive statistics</h2>
{summary.to_html(index=False, float_format=lambda v: f"{v:.3f}", na_rep="—")}
<p>HbO and HbR are relative to the same initial-rest interval, 3–8 s after its onset. Peak and trough times are seconds from block onset.
The tables describe one participant. Block averages can contain carryover from the preceding condition. Inspect the individual repeats and neighboring blocks in the event-aligned plot.</p>
<h2>Frontal high-minus-low contrasts</h2>
{frontal_contrasts.to_html(index=False, float_format=lambda v: f"{v:.3f}", na_rep="—")}
<p>The contrast is the median of paired channel differences. The early, middle and late windows can retain different channels, so changes in apparent spatial coverage across maps can reflect signal quality. Each species uses a common color scale capped at the 98th percentile of absolute map values. The CSV contains the full values.</p>
{"".join(figures)}
<h2>Methods and interpretation</h2>
<p>Frontal source y &gt;50 mm and source–detector separation of 15–40 mm. Short pairs are at most 10 mm apart and selected within 15 mm of each long-pair midpoint. After logging intensity as optical density, derivative outliers and gaps are masked. Clean spans of at least 20 s are low-pass filtered at 0.2 Hz. Task, slow drift and local scalp signals are modeled together. HbO and HbR use a pathlength factor of 6. The nominal channel locations and residual scalp contribution limit anatomical interpretation. {map_notes}</p>
<p>{sources}</p>
<p><a href="block_statistics.csv">Block statistics</a> · <a href="condition_contrasts.csv">Regional contrasts</a> · <a href="channel_quality.csv">Channel coverage and rejection</a> · <a href="excluded_spans.csv">Excluded spans</a> · <a href="map_values.csv">Map values</a> · <a href="regional_time_series.csv">Regional traces</a></p>
</body></html>"""
    (out / "report.html").write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, required=True, help="One local task-nback SNIRF")
    parser.add_argument("--template", type=Path, help="MNI152NLin2009bSym T1w NIfTI backdrop")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.template is not None and not args.template.is_file():
        parser.error("--template must point to a local MNI152NLin2009bSym NIfTI")
    times, fs, intensity, pairs, events, pulse_time, pulse = read_recording(args.recording)
    raw_od, filtered, audit, exclusions = preprocess(intensity, fs)
    before, after = correct(times, fs, filtered, pairs, events, audit)
    stats_table, maps, blocks = summarize(times, after, pairs, events)
    audit = pd.DataFrame(audit)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    pairs.join(audit).to_csv(out / "channel_quality.csv", index_label="pair")
    stats_table.to_csv(out / "block_statistics.csv", index=False)
    mapped = maps.join(pairs, on="pair")
    mapped.to_csv(out / "map_values.csv", index=False)
    pd.DataFrame(
        [(pair, times[start], times[0] + stop / fs, reason)
         for pair, start, stop, reason in exclusions],
        columns=["pair", "start_s", "end_exclusive_s", "reason"],
    ).to_csv(out / "excluded_spans.csv", index=False)
    contrasts = []
    for region, mask in (("All frontal", mapped.x_mm.notna()), ("Left", mapped.x_mm < -5),
                         ("Right", mapped.x_mm > 5)):
        grouped = mapped.loc[mask].groupby(["phase", "species"], sort=False)
        medians = grouped[["low_uM", "high_uM", "high_minus_low_uM"]].median()
        contrasts.append(medians.assign(region=region, pairs=grouped.size()).reset_index())
    contrasts = pd.concat(contrasts, ignore_index=True)
    contrasts.to_csv(out / "condition_contrasts.csv", index=False)
    traces = {"time_s": times}
    for region, use in (("left", pairs.x_mm < -5), ("right", pairs.x_mm > 5)):
        for label, values in (("before_scalp", before), ("scalp_adjusted", after)):
            for k, species in enumerate(SPECIES):
                traces[f"{region}_{species}_{label}_uM"] = median(values[:, use, k], 1)
                if label == "scalp_adjusted":
                    traces[f"{region}_{species}_pair_count"] = np.isfinite(values[:, use, k]).sum(axis=1)
    pd.DataFrame(traces).to_csv(out / "regional_time_series.csv", index=False)
    pulse_result = pulse_check(pulse_time, pulse, fs, raw_od, filtered, pairs, out)
    session_plot(times, before, after, filtered, pairs, events, out)
    block_plot(times, fs, after, blocks, events, out)
    map_plots(maps, pairs, args.template, out)
    write_report(out, args.recording, pairs, audit, stats_table, maps, contrasts, pulse_result, args.template)
    print(f"{out / 'report.html'} · pulse {pulse_result[0]:.2f} Hz · attenuation {pulse_result[1]:.1f} dB")


if __name__ == "__main__":
    main()
