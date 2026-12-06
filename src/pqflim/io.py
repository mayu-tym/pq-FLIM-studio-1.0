"""Readers for PicoQuant / SymPhoTime files (built on ptufile).

Supported
---------
* ``.ptu``   TTTR T3 images (per-pixel TCSPC histograms) and T3 point measurements
* ``.pqres`` SymPhoTime 64 result files (pixel maps, decay/IRF curves, ROIs, fit results)
* ``.pck``   SymPhoTime checkpoint files (overall TCSPC histogram)
* ``.dat``   SymPhoTime tab-separated text exports (histograms / curves)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import ptufile

NS = 1e9


# --------------------------------------------------------------------------- PTU
@dataclass
class PtuData:
    """Per-pixel TCSPC histograms of one laser period, summed over frames."""

    hist: np.ndarray  # (Y, X, H) uint32
    frame_decays: np.ndarray  # (F, H) photons per frame and bin
    frame_photons: np.ndarray  # (F,)
    dt_ns: float  # TCSPC bin width
    period_ns: float  # laser period (may be a non-integer number of bins)
    meta: dict = field(default_factory=dict)

    @property
    def nbins(self) -> int:
        return self.hist.shape[-1]

    @property
    def intensity(self) -> np.ndarray:
        return self.hist.sum(-1)

    @property
    def decay(self) -> np.ndarray:
        return self.hist.sum((0, 1)).astype(float)

    @property
    def t_ns(self) -> np.ndarray:
        """Bin centres in ns."""
        return (np.arange(self.nbins) + 0.5) * self.dt_ns


def ptu_metadata(ptu: ptufile.PtuFile) -> dict:
    tags = ptu.tags
    meta = dict(
        file=Path(ptu.filename).name,
        guid=str(ptu.guid),
        created=str(ptu.datetime),
        hardware=tags.get('HW_Type'),
        software=f"{tags.get('CreatorSW_Name', '')} {tags.get('CreatorSW_Version', '')}".strip(),
        record_type=str(ptu.record_type),
        measurement=str(ptu.measurement_submode),
        is_image=bool(ptu.is_image),
        sizes={k: int(v) for k, v in ptu.sizes.items()},
        sync_rate_MHz=float(ptu.frequency) / 1e6,
        tcspc_resolution_ps=float(ptu.tcspc_resolution) * 1e12,
        bins_in_period=int(ptu.number_bins_in_period),
        photons=int(ptu.number_photons),
        acquisition_time_s=float(ptu.acquisition_time),
        input_rate_cps=tags.get('TTResult_InputRate'),
        active_channels=list(ptu.active_channels),
    )
    if ptu.is_image:
        meta.update(pixel_size_um=tags.get('ImgHdr_PixResol'), pixel_time_us=float(ptu.pixel_time) * 1e6,
                    frames=int(ptu.number_images), frame_time_s=float(ptu.frame_time))
    return meta


def load_ptu(path: str | Path, channel: int = 0, max_frames: int | None = None) -> PtuData:
    """Decode a PTU file into one-period per-pixel histograms.

    Frames are decoded one by one (memory ~ one frame) so that photobleaching can be
    checked from ``frame_decays``. Point measurements become a 1x1 "image".
    """
    with ptufile.PtuFile(path) as ptu:
        if not ptu.is_t3:
            raise ValueError('Only T3 (TCSPC) PTU files are supported, got ' + str(ptu.measurement_mode))
        meta = ptu_metadata(ptu)
        dt = float(ptu.tcspc_resolution) * NS
        period = NS / float(ptu.frequency)
        nb = int(ptu.number_bins_in_period)
        if ptu.is_image:
            nfr = int(ptu.number_images) if max_frames is None else min(int(ptu.number_images), max_frames)
            channels = list(ptu.active_channels)
            ch = channels.index(channel) if channel in channels else 0
            hist = None
            fdec = np.zeros((nfr, nb))
            for i in range(nfr):
                h = ptu.decode_image(frame=i, channel=ch, dtime=0, keepdims=False)
                fdec[i] = h.sum((0, 1))
                hist = h.astype(np.uint32) if hist is None else hist + h
        else:
            h = ptu.decode_histogram(dtime=0)  # (C, H)
            ch = min(channel, h.shape[0] - 1)
            hist = h[ch][None, None, :nb].astype(np.uint32)
            fdec = hist[0, 0][None, :].astype(float)
        meta['channel'] = channel
    return PtuData(hist=hist, frame_decays=fdec, frame_photons=fdec.sum(1), dt_ns=dt, period_ns=period, meta=meta)


# ------------------------------------------------------------------------- PQRES
def decode_pixel_map(tags: dict, prefix: str) -> np.ndarray:
    """Decode a SymPhoTime 'PixelatedValue' block (e.g. ``AnaFLT``) to a (Y, X) image.

    ``Var{prefix}GrpIdx`` (int32): ``[npix, 1, 0, 1, (value_index, count) * npix]``;
    count == 0 marks pixels without a value (NaN).
    """
    nx, ny = int(tags[f'Var{prefix}PixX']), int(tags[f'Var{prefix}PixY'])
    data = np.asarray(tags[f'Var{prefix}Data'], dtype=float)
    g = np.frombuffer(tags[f'Var{prefix}GrpIdx'], dtype='<i4')
    npix = int(g[0])
    pairs = g[4 : 4 + 2 * npix].reshape(npix, 2)
    img = np.full(npix, np.nan)
    ok = (pairs[:, 1] > 0) & (pairs[:, 0] >= 0) & (pairs[:, 0] < data.size)
    img[ok] = data[pairs[ok, 0]]
    if npix != nx * ny:
        raise ValueError(f'{prefix}: {npix} pixels in index table, expected {nx}x{ny}')
    return img.reshape(ny, nx)


def decode_roi_masks(tags: dict) -> list[np.ndarray]:
    """Decode ``VarImageROIGrpIdx``: ``[nroi, ?, ?, count0, idx0..., count1, idx1...]``."""
    if 'VarImageROIGrpIdx' not in tags:
        return []
    nx, ny = int(tags['VarImageROIPixX']), int(tags['VarImageROIPixY'])
    a = np.frombuffer(tags['VarImageROIGrpIdx'], dtype='<i4')
    nroi = int(a[0])
    pos, masks = 3, []
    for _ in range(nroi):
        if pos >= a.size:
            break
        cnt = int(a[pos])
        idx = a[pos + 1 : pos + 1 + cnt]
        m = np.zeros(nx * ny, bool)
        m[idx[(idx >= 0) & (idx < nx * ny)]] = True
        masks.append(m.reshape(ny, nx))
        pos += 1 + cnt
    return masks


def _fit_blocks(tags: dict) -> list[dict]:
    """Collect SymPhoTime fit result blocks (``Var<Block>_N<i>`` / ``_V<i>``) that are valid."""
    blocks = {}
    pat = re.compile(r'^(Var[A-Za-z]+(?:_\d+)?)_N(\d+)$')
    for k, v in tags.items():
        m = pat.match(k)
        if m:
            blocks.setdefault(m.group(1), {})[int(m.group(2))] = v
    out = []
    for prefix, names in blocks.items():
        vals = {}
        for i, n in names.items():
            v = tags.get(f'{prefix}_V{i}')
            if isinstance(v, (int, float, bool, tuple, str)) and not (isinstance(v, str) and v == 'Curve'):
                vals[n] = v
        if vals.get('FitIsValid'):
            res = dict(block=prefix.replace('Var', ''), model=vals.get('TypeIdent'), n=vals.get('n'))
            for key in ('tau', 'A', 'A_rel', 'I'):
                if key in vals:
                    res[key] = list(vals[key]) if isinstance(vals[key], tuple) else vals[key]
            if 'tau' in res:
                res['tau_ns'] = [x * NS for x in res.pop('tau')]
            for key in ('tau_Av_Int', 'tau_Av_Amp'):
                if key in vals:
                    res[key + '_ns'] = vals[key] * NS
            for key in ('Bkgr_Dec', 'X2', 'NumFittedPoints'):
                if key in vals:
                    res[key] = vals[key]
            if 'Shift_IRF' in vals:
                res['Shift_IRF_ns'] = vals['Shift_IRF'] * NS
            if 'RangeLower' in vals:
                res['range_ns'] = [vals['RangeLower'] * NS, vals.get('RangeUpper', 0) * NS]
            out.append(res)
    return out


def load_pqres(path: str | Path) -> dict[str, Any]:
    """Read a SymPhoTime .pqres result file.

    Returns dict with ``meta``, ``maps`` {name: (Y,X) array in display units},
    ``curves`` {name: (x_ns, y)}, ``irfs``, ``rois`` [masks], ``fits`` [valid fit blocks].
    """
    with ptufile.PqFile(path) as f:
        tags = dict(f.tags)
        meta = dict(file=Path(path).name, type=str(f.type), created=str(f.datetime), guid=str(f.guid),
                    raw_data_guid=tags.get('File_RawData_GUID'), script=tags.get('VarScriptIdent'),
                    comment=tags.get('File_Comment'),
                    software=f"{tags.get('CreatorSW_Name', '')} {tags.get('CreatorSW_Version', '')}".strip())
    for k in ('VarMeasDesc_Resolution', 'VarPeriod', 'VarTimeZero'):
        if k in tags:
            meta[k.replace('Var', '') + '_ns'] = float(tags[k]) * NS

    maps = {}
    for k in tags:
        m = re.match(r'^Var(\w+?)GrpIdx$', k)
        if m and f'Var{m.group(1)}Data' in tags and f'Var{m.group(1)}PixX' in tags:
            pre = m.group(1)
            try:
                img = decode_pixel_map(tags, pre)
            except Exception:  # noqa: BLE001
                continue
            name = tags.get(f'Var{pre}Name', pre)
            unit = tags.get(f'Var{pre}Unit', '')
            oom = tags.get(f'Var{pre}Oom', 1.0) or 1.0
            if unit == 's':  # lifetimes -> ns
                img, unit = img * NS, 'ns'
            elif oom not in (0, 1):
                img = img / oom
            maps[f'{name} [{unit}]' if unit else name] = img
            meta.setdefault('pixel_size_um', tags.get(f'Var{pre}PRes'))

    curves, irfs = {}, {}
    for k in tags:
        if k.endswith('X') and isinstance(tags[k], tuple) and k[:-1] + 'Y' in tags:
            base = k[:-1]
            x = np.asarray(tags[k], float) * NS
            y = np.asarray(tags[base + 'Y'], float)
            if x.size < 3:
                continue
            # human-readable names for decays/IRFs
            m = re.match(r'^Var(Decay|IRF)_(\d+)$', base)
            if m:
                label = tags.get(f'Var{m.group(1)}Names_{m.group(2)}', base)
                (irfs if m.group(1) == 'IRF' else curves)[str(label)] = (x, y)
            elif base in ('VarTCSPC', 'VarOverallDecay') or base.startswith('VarChannel'):
                curves[base.replace('Var', '')] = (x, y)
            elif base == 'VarIRF':
                irfs.setdefault('IRF', (x, y))
    return dict(meta=meta, maps=maps, curves=curves, irfs=irfs, rois=decode_roi_masks(tags),
                fits=_fit_blocks(tags))


# --------------------------------------------------------------------------- PCK
def load_pck(path: str | Path) -> dict[str, Any]:
    """SymPhoTime checkpoint file: overall TCSPC histogram of the referenced .ptu."""
    with ptufile.PqFile(path) as f:
        tags = dict(f.tags)
        meta = dict(file=Path(path).name, type=str(f.type), guid=str(f.guid),
                    raw_data_guid=tags.get('File_RawData_GUID'), comment=tags.get('File_Comment'),
                    frames=tags.get('ChkFrameMarkers'))
    h = np.asarray(tags.get('ChkHistogram', []), float)
    return dict(meta=meta, histogram=h)


# --------------------------------------------------------------------------- DAT
def load_dat(path: str | Path) -> dict[str, Any]:
    """SymPhoTime tab-separated export: line 1 = series names, line 2 = axis titles,
    then x/y column pairs. Returns {series: (x, y)} plus raw header."""
    text = Path(path).read_text(encoding='latin-1').splitlines()
    names = [n.strip() for n in text[0].split('\t')]
    axes = [n.strip() for n in text[1].split('\t')]
    data = np.genfromtxt(path, skip_header=2, delimiter='\t', encoding='latin-1')
    if data.ndim == 1:
        data = data[None, :]
    series = {}
    ncol = data.shape[1]
    labels = [n for n in names if n] or [f'series{i}' for i in range(ncol // 2)]
    for i in range(ncol // 2):
        label = labels[i] if i < len(labels) else f'series{i}'
        series[label] = (data[:, 2 * i], data[:, 2 * i + 1])
    return dict(meta=dict(file=Path(path).name, axes=axes[: ncol]), series=series)


def detect_kind(path: str | Path) -> str:
    """Return 'ptu', 'pqres', 'pck', 'dat' or 'unknown' from magic bytes / extension."""
    p = Path(path)
    with open(p, 'rb') as fh:
        magic = fh.read(8)
    if magic.startswith(b'PQTTTR'):
        return 'ptu'
    if magic.startswith(b'PQRESLT'):
        return 'pqres'
    if magic.startswith(b'PQCHECK'):
        return 'pck'
    if p.suffix.lower() in ('.dat', '.txt', '.csv'):
        return 'dat'
    return 'unknown'
