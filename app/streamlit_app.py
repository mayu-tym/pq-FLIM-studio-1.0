"""PQ FLIM Studio — Streamlit app for PicoQuant / SymPhoTime FLIM data.

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import figures as F  # noqa: E402
import i18n  # noqa: E402
from i18n import _  # noqa: E402
import pqflim as pq  # noqa: E402

st.set_page_config(page_title='PQ FLIM Studio', page_icon='🔬', layout='wide')
UPLOAD_DIR = Path(tempfile.gettempdir()) / 'pqflim_uploads'


# ============================================================== cached compute
@st.cache_resource(show_spinner='Decoding PTU… / PTU をデコード中…')
def cached_ptu(path: str, channel: int, max_frames: int | None, mtime: float) -> pq.PtuData:
    if path == '__demo__':
        return pq.synthetic_ptu(ny=160, nx=160, frames=5, photons_per_px=180, seed=7)
    return pq.load_ptu(path, channel=channel, max_frames=max_frames)


@st.cache_resource(show_spinner='Reading SymPhoTime file… / SymPhoTime ファイルを読み込み中…')
def cached_side(path: str, kind: str, mtime: float):
    return {'pqres': pq.load_pqres, 'pck': pq.load_pck, 'dat': pq.load_dat}[kind](path)


@st.cache_resource(show_spinner='Fitting IRF and global decay… / IRF と全体減衰をフィット中…')
def cached_global(key, irf_mode: str, irf_curve, irf_ncomp: int):
    d = cached_ptu(*key)
    t, y = d.t_ns, d.decay
    if irf_mode == 'fit' or irf_curve is None:
        irf, _ = pq.fit_exgauss_irf(t, y, d.period_ns, d.dt_ns, ncomp=irf_ncomp)
    else:
        irf = pq.irf_from_curve(np.asarray(irf_curve[0]), np.asarray(irf_curve[1]), d.dt_ns)
        irf.source = 'SymPhoTime curve'
    fits = {n: pq.reconv_fit(t, y, irf.t_ns, irf.weights, d.period_ns, n) for n in (1, 2, 3)}
    return irf, fits


@st.cache_resource(show_spinner='Computing phasors… / 位相子を計算中…')
def cached_phasor(key, irf_key, b: int, best_n: int, min_ph: float, fsize: int, frep: int):
    d = cached_ptu(*key)
    irf, fits = cached_global(key, *irf_key)
    best = fits[best_n]
    hb = pq.bin_image(d.hist, b).astype(np.float32)
    bg_px = best.bg / d.hist.shape[0] / d.hist.shape[1] * b * b
    calc = pq.PhasorCalculator(d.t_ns, d.period_ns, irf, best.shift_ns, harmonics=(1, 2))
    raw = calc.compute(hb, bg_per_bin=bg_px)
    filt = pq.filter_and_threshold(raw, min_photons=min_ph, size=fsize, repeat=frep)
    glob = calc.compute(d.decay, bg_per_bin=best.bg)
    return dict(hb=hb, calc=calc, raw=raw, filt=filt, glob=glob, bg_px=bg_px)


# ================================================================== helpers
def save_upload(f) -> Path:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    data = f.getbuffer()
    h = hashlib.sha1(data[: 1 << 20]).hexdigest()[:10] + f'_{len(data)}'
    p = UPLOAD_DIR / f'{h}_{Path(f.name).name}'
    if not p.exists():
        p.write_bytes(data)
    return p


def fmt(v, n=3):
    return '—' if v is None or (isinstance(v, float) and not np.isfinite(v)) else f'{v:.{n}f}'


def fit_table(fits: dict) -> pd.DataFrame:
    rows = []
    for n, f in fits.items():
        rows.append({'model': f'{n}-exp', 'χ²r': round(f.chi2r, 3),
                     'τ (ns)': ' / '.join(f'{x:.3f}' for x in f.taus),
                     'A_rel': ' / '.join(f'{x:.3f}' for x in f.A_rel),
                     'I_rel': ' / '.join(f'{x:.3f}' for x in f.I_rel),
                     'τav,int (ns)': round(f.tau_av_int, 3), 'τav,amp (ns)': round(f.tau_av_amp, 3),
                     'bg / bin': round(f.bg, 2), 'IRF shift (ps)': round(f.shift_ns * 1e3, 1)})
    return pd.DataFrame(rows)


def weighted_res(y, m):
    return (y - m) / np.sqrt(np.maximum(y, 1))


# ================================================================== sidebar
st.sidebar.title('🔬 PQ FLIM Studio')
lang = st.sidebar.radio('Language / 言語', ['日本語', 'English'], horizontal=True, key='lang')
i18n.LANG = 'en' if lang == 'English' else 'ja'
st.sidebar.caption(_('PicoQuant PTU / SymPhoTime 解析 — ptufile + phasorpy'))
source = st.sidebar.radio(_('データ'), ['アップロード', 'ローカルパス', 'デモ（合成データ）'], format_func=_, key='src')

files: list[tuple[str, Path]] = []
if source == 'アップロード':
    ups = st.sidebar.file_uploader('PTU / PQRES / PCK / DAT', key='upl', accept_multiple_files=True,
                                   type=['ptu', 'pqres', 'pck', 'dat', 'txt'])
    for u in ups or []:
        p = save_upload(u)
        files.append((u.name, p))
elif source == 'ローカルパス':
    txt = st.sidebar.text_area(_('ファイルパス（1行に1つ、フォルダ可）'), key='paths', height=90)
    for line in txt.splitlines():
        p = Path(line.strip().strip('"'))
        if p.is_dir():
            files += [(q.name, q) for q in sorted(p.iterdir()) if q.suffix.lower() in ('.ptu', '.pqres', '.pck', '.dat')]
        elif p.is_file():
            files.append((p.name, p))

kinds = {}
for name, p in files:
    try:
        kinds[name] = (pq.detect_kind(p), p)
    except OSError as e:
        st.sidebar.error(f'{name}: {e}')
ptu_names = [n for n, (k, _) in kinds.items() if k == 'ptu']
side_names = [n for n, (k, _) in kinds.items() if k in ('pqres', 'pck', 'dat')]

if source == 'デモ（合成データ）':
    ptu_key = ('__demo__', 0, None, 0.0)
    ptu_label = 'synthetic demo'
elif ptu_names:
    ptu_label = st.sidebar.selectbox(_('解析する PTU'), ptu_names, key='ptu_sel')
    pth = kinds[ptu_label][1]
    with st.sidebar.expander(_('読み込み設定')):
        channel = st.number_input(_('検出チャネル (0 始まり)'), 0, 63, 0, key='chan')
        lim = st.number_input(_('最大フレーム数 (0 = 全部)'), 0, 10000, 0, key='maxfr')
    ptu_key = (str(pth), int(channel), int(lim) or None, os.path.getmtime(pth))
else:
    ptu_key = None
    ptu_label = None

# side files
side = {}
for n in side_names:
    k, p = kinds[n]
    try:
        side[n] = (k, cached_side(str(p), k, os.path.getmtime(p)))
    except Exception as e:  # noqa: BLE001
        st.sidebar.warning(f"{n}: {_('読み込めません')} ({e})")

st.sidebar.markdown('---')
st.sidebar.subheader(_('解析設定'))
irf_choices = {'フィット（ex-Gaussian, 推奨）': None}
for n, (k, obj) in side.items():
    if k == 'pqres':
        for iname, curve in obj['irfs'].items():
            irf_choices[f'{n}: {iname}'] = curve
irf_label = st.sidebar.selectbox('IRF', list(irf_choices), format_func=_,
                                 help=_('SymPhoTime の Calculated IRF は形が合わないことがあるため、'
                                        'データから ex-Gaussian IRF をフィットするのが既定です。'), key='irf_sel')
irf_curve = irf_choices[irf_label]
irf_ncomp = st.sidebar.select_slider(_('IRF フィット時の指数成分数'), [1, 2, 3], value=3, key='irf_nc')
best_n = st.sidebar.select_slider(_('位相子較正・背景に使うモデル'), [1, 2, 3], value=3,
                                  help=_('IRF シフトと背景をこのモデルのフィット値から取ります'), key='best_n')
b = st.sidebar.select_slider(_('空間ビニング'), [1, 2, 3, 4, 6, 8], value=2, key='binning')
min_ph = st.sidebar.number_input(_('最小光子数（ビン後の画素）'), 1, 100000, 60, key='min_ph')
fsize = st.sidebar.select_slider(_('メディアンフィルタ サイズ'), [1, 3, 5, 7], value=3, key='fsize')
frep = st.sidebar.number_input(_('メディアンフィルタ 回数 (0 = なし)'), 0, 10, 1, key='frep')

# ================================================================== main
st.title('PQ FLIM Studio')
if ptu_key is None:
    st.info(_('左のサイドバーから PTU ファイル（必要なら SymPhoTime の .pqres / .pck / .dat も）を指定するか、'
              '「デモ（合成データ）」を選んでください。'))
    if side:
        st.subheader(_('SymPhoTime ファイルのみ'))
    else:
        st.stop()

tabs = st.tabs([_('📄 概要'), _('📉 減衰・IRF'), _('🔵 位相子・領域'), '🗂 SymPhoTime', _('💾 エクスポート')])
summary: dict = {}

if ptu_key is not None:
    d = cached_ptu(*ptu_key)
    irf_key = ('fit' if irf_curve is None else 'curve', irf_curve, irf_ncomp)
    irf, fits = cached_global(ptu_key, *irf_key)
    ph = cached_phasor(ptu_key, irf_key, b, best_n, float(min_ph), fsize, int(frep))
    pix = d.meta.get('pixel_size_um')
    pix_b = pix * b if pix else None
    summary.update(file=d.meta, irf=dict(source=irf.source, fwhm_ps=irf.fwhm_ps, peak_ns=irf.peak_ns, **irf.params),
                   fits={f'{n}exp': f.as_dict() for n, f in fits.items()},
                   settings=dict(binning=b, min_photons=min_ph, median_size=fsize, median_repeat=frep,
                                 calibration_model=f'{best_n}-exp'))

    # ------------------------------------------------------------ overview
    with tabs[0]:
        c1, c2 = st.columns([1, 1])
        with c1:
            st.plotly_chart(F.image(d.intensity, f"{_('強度 (photons/pixel)')} — {ptu_label}", pixel_um=pix,
                                    zmax=float(np.percentile(d.intensity, 99.7))), key='int')
        with c2:
            m = d.meta
            info = {
                _('装置'): m.get('hardware'), _('ソフト'): m.get('software'), _('レコード'): m.get('record_type'),
                _('サイズ'): m.get('sizes'), _('繰り返し (MHz)'): round(m.get('sync_rate_MHz', 0), 4),
                _('TCSPC 分解能 (ps)'): round(m.get('tcspc_resolution_ps', 0), 2),
                _('1周期のビン数'): f"{d.period_ns / d.dt_ns:.2f} ({_('使用')} {d.nbins})",
                _('光子数'): f"{m.get('photons', int(d.hist.sum())):,}",
                _('平均光子/画素'): round(float(d.intensity.mean()), 1),
                _('画素サイズ (µm)'): m.get('pixel_size_um'), _('フレーム'): m.get('frames'),
                'GUID': m.get('guid'),
            }
            st.dataframe(pd.DataFrame({_('項目'): list(info), _('値'): [str(v) for v in info.values()]}), hide_index=True)
            if d.frame_decays.shape[0] > 1:
                fd = d.frame_decays
                rel = d.frame_photons / d.frame_photons[0]
                sig = np.clip(fd - fits[best_n].bg / fd.shape[0], 0, None)
                mat = (sig @ d.t_ns) / sig.sum(1)
                import plotly.graph_objects as go
                fig = go.Figure()
                fig.add_trace(go.Scatter(y=rel, mode='lines+markers', name=_('光子数 (相対)')))
                fig.add_trace(go.Scatter(y=mat - mat[0], mode='lines+markers', name=_('平均到達時間の変化 (ns)'), yaxis='y2'))
                fig.update_layout(title=_('フレームごとの退色・寿命ドリフト'), height=300, xaxis_title='frame',
                                  yaxis=dict(title='relative photons'),
                                  yaxis2=dict(title='Δ mean arrival (ns)', overlaying='y', side='right'),
                                  margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation='h', y=-0.3))
                st.plotly_chart(fig, key='frames')
                summary['frames'] = dict(relative_photons=rel.tolist(), delta_mean_arrival_ns=(mat - mat[0]).tolist())

    # ------------------------------------------------------------ decays
    with tabs[1]:
        t, y = d.t_ns, d.decay
        curves = [dict(y=y, name=_('データ（全画素）'), color='black')]
        cols = {1: '#1f77b4', 2: '#2ca02c', 3: '#d62728'}
        for n, f in fits.items():
            mdl = pq.reconv_model(f.params, t, irf.t_ns, irf.weights, d.period_ns, n)
            curves.append(dict(y=mdl, name=f'{n}-exp (χ²r={f.chi2r:.2f})', mode='lines', color=cols[n]))
        st.plotly_chart(F.decays(t, curves, irf=(irf.t_ns, irf.weights * y.max() / irf.weights.max()),
                                 title=f"{_('全体減衰と再畳み込みフィット')}" f' — IRF: {irf.source}, FWHM≈{irf.fwhm_ps:.0f} ps'), key='dec')
        st.plotly_chart(F.residuals(t[1:], [dict(y=weighted_res(y, pq.reconv_model(f.params, t, irf.t_ns, irf.weights,
                                                                                  d.period_ns, n))[1:],
                                                 name=f'{n}-exp', color=cols[n]) for n, f in fits.items() if n > 1]),
                        key='res')
        st.dataframe(fit_table(fits), hide_index=True)
        if irf.params:
            st.caption(_('IRF パラメータ: ') + ', '.join(f'{k}={v:.3f}' for k, v in irf.params.items() if isinstance(v, float)))
        st.caption(_('χ²r が 1 に近いほど良い。立ち上がり付近に系統的な残差がある場合は IRF の形が合っていません。'))

        # reference decays from side files (pck / pqres curves)
        refs = {}
        for n, (k, obj) in side.items():
            if k == 'pck' and obj['histogram'].size:
                refs[f'{n} (checkpoint)'] = obj['histogram'][: d.nbins]
            if k == 'pqres':
                for cname, (x, yy) in obj['curves'].items():
                    if yy.size >= d.nbins:
                        refs[f'{n}: {cname}'] = yy[: d.nbins]
        if refs:
            st.subheader(_('参照減衰（SymPhoTime ファイル）を同じ IRF でフィット'))
            sel_refs = st.multiselect(_('参照'), list(refs), default=list(refs)[:1], key='refs_sel')
            nref = st.select_slider(_('参照のフィット成分数'), [1, 2, 3], value=best_n, key='nref')
            rows, cv = [], [dict(y=y / y.max(), name=ptu_label, color='black')]
            for r in sel_refs:
                yy = np.asarray(refs[r], float)
                fr = pq.reconv_fit(t, yy, irf.t_ns, irf.weights, d.period_ns, nref)
                rows.append({_('参照'): r, 'χ²r': round(fr.chi2r, 3), 'τ (ns)': ' / '.join(f'{x:.3f}' for x in fr.taus),
                             'I_rel': ' / '.join(f'{x:.3f}' for x in fr.I_rel), 'τav,int (ns)': round(fr.tau_av_int, 3)})
                cv.append(dict(y=yy / yy.max(), name=r))
                summary.setdefault('reference_fits', {})[r] = fr.as_dict()
            st.plotly_chart(F.decays(t, cv, title=_('正規化減衰の比較')), key='refs')
            st.dataframe(pd.DataFrame(rows), hide_index=True)

    # ------------------------------------------------------------ phasor & regions
    with tabs[2]:
        filt, calc = ph['filt'], ph['calc']
        hsel = st.radio(_('高調波'), ['1 (基本)', '2'], horizontal=True, format_func=_, key='harm')
        hi = 0 if hsel.startswith('1') else 1
        g, s = filt.real[hi], filt.imag[hi]
        g1, s1 = filt.real[0], filt.imag[0]
        tphi, tmod = filt.apparent_lifetimes(0)
        tnorm = filt.normal_lifetime(0)
        inten_b = ph['hb'].sum(-1)
        best = fits[best_n]
        gg, ss = calc.model_phasor(best.taus, best.amps)
        f2 = fits[2]

        st.markdown(_('**領域の決め方**'))
        method = st.radio(_('方法'), ['なし', '2成分ライン分割', 'k-means クラスタ', '円カーソル', '投げ縄・矩形（位相子上で描く）'],
                          format_func=_, horizontal=True, label_visibility='collapsed', key='method')
        labels = -np.ones(g1.shape, int)
        names: list[str] = []
        circles, lines = [], []
        if method == '2成分ライン分割':
            c1, c2, c3 = st.columns(3)
            ta = c1.number_input(_('長い成分 τ (ns)'), 0.01, 50.0, float(round(f2.taus[0], 3)), key='tau_long')
            tb = c2.number_input(_('短い成分 τ (ns)'), 0.01, 50.0, float(round(f2.taus[1], 3)), key='tau_short')
            thr = c3.slider(_('長い成分の割合のしきい値'), 0.0, 1.0, 0.5, 0.05, key='thr')
            lg0, ls0 = pq.phasor.phasor_from_lifetime(calc.frequency * calc.harmonics[hi], [ta, tb])
            frac = pq.fraction_on_line(g1, s1, *pq.phasor.phasor_from_lifetime(calc.frequency, [ta, tb]))
            labels[np.isfinite(frac) & (frac > thr)] = 1
            labels[np.isfinite(frac) & (frac <= thr)] = 0
            names = [f'short (f_long ≤ {thr:.2f})', f'long (f_long > {thr:.2f})']
            lines = [dict(g=np.ravel(lg0), s=np.ravel(ls0), name=f'{ta:.2f} – {tb:.2f} ns')]
            summary['segmentation'] = dict(method='two-component line', taus=[ta, tb], threshold=thr)
        elif method == 'k-means クラスタ':
            k = st.slider(_('クラスタ数'), 2, 6, 2, key='k')
            labels, centers = pq.kmeans_phasor(g1, s1, k=k)
            names = [f'cluster {i + 1}' for i in range(k)]
            summary['segmentation'] = dict(method='k-means', k=k, centers=centers.tolist())
        elif method == '円カーソル':
            n_c = st.number_input(_('カーソル数'), 1, 6, 2, key='ncur')
            cols_ = st.columns(int(n_c))
            for i in range(int(n_c)):
                with cols_[i]:
                    cg_ = st.number_input(f'#{i + 1} G', -0.1, 1.1, [0.53, 0.78, 0.65, 0.4, 0.9, 0.3][i], 0.01, key=f'cg{i}')
                    cs_ = st.number_input(f'#{i + 1} S', -0.1, 0.7, [0.43, 0.31, 0.38, 0.45, 0.2, 0.4][i], 0.01, key=f'cs{i}')
                    cr_ = st.number_input(f"#{i + 1} {_('半径')}", 0.005, 0.5, 0.06, 0.005, key=f'cr{i}')
                circles.append(dict(g=cg_, s=cs_, r=cr_, name=f'cursor {i + 1}'))
                m = pq.mask_circle(g1, s1, (cg_, cs_), cr_) & (labels < 0)
                labels[m] = i
            names = [c['name'] for c in circles]
            summary['segmentation'] = dict(method='circle cursors (harmonic 1)', cursors=circles)
        elif method.startswith('投げ縄'):
            st.caption(_('位相子プロット上で投げ縄または矩形で囲み、「選択を領域に追加」を押します（調和 1 の座標で判定）。'))
            polys = st.session_state.setdefault('polys', [])
            for i, pg in enumerate(polys):
                m = (pq.mask_polygon(g1, s1, pg['x'], pg['y']) if pg['type'] == 'lasso'
                     else pq.mask_box(g1, s1, pg['x'], pg['y'])) & (labels < 0)
                labels[m] = i
            names = [f'selection {i + 1}' for i in range(len(polys))]
            summary['segmentation'] = dict(method='manual lasso/box (harmonic 1)', shapes=polys)

        cpl, cimg = st.columns([1, 1])
        with cpl:
            pts = [dict(g=float(ph['glob'].real[hi]), s=float(ph['glob'].imag[hi]), name=_('全光子'), symbol='circle', color='black'),
                   dict(g=float(gg[hi]), s=float(ss[hi]), name=f"{best_n}-exp {_('フィット')}", symbol='cross', color='red')]
            fig = F.phasor(g, s, calc.frequency, harmonic=calc.harmonics[hi], extra_points=pts,
                           lines=lines if hi == 0 else [], circles=circles if hi == 0 else [],
                           labels=labels if names else None, label_names=names)
            ev = st.plotly_chart(fig, key='phasor', on_select='rerun', selection_mode=('lasso', 'box'))
            if method.startswith('投げ縄'):
                sel = getattr(ev, 'selection', None) or (ev.get('selection') if isinstance(ev, dict) else None)
                shape = None
                if sel:
                    if sel.get('lasso'):
                        lz = sel['lasso'][-1]
                        shape = dict(type='lasso', x=list(lz['x']), y=list(lz['y']))
                    elif sel.get('box'):
                        bx = sel['box'][-1]
                        shape = dict(type='box', x=list(bx['x']), y=list(bx['y']))
                cA, cB = st.columns(2)
                if cA.button(_('選択を領域に追加'), disabled=shape is None or hi != 0):
                    st.session_state['polys'].append(shape)
                    st.rerun()
                if cB.button(_('領域をすべてクリア')):
                    st.session_state['polys'] = []
                    st.rerun()
        with cimg:
            choice = st.selectbox(_('マップ'), ['τφ 位相寿命', 'τm 変調寿命', 'τ normal', '領域', 'G', 'S', '強度（ビン後）'], format_func=_, key='map_sel')
            lo_, hi_ = np.nanpercentile(tphi, 1) if np.isfinite(tphi).any() else 0, \
                np.nanpercentile(tmod, 99) if np.isfinite(tmod).any() else 5
            if choice.startswith('τφ'):
                fig = F.image(tphi, 'τφ (ns)', 'Turbo', lo_, hi_, pix_b, 'ns')
            elif choice.startswith('τm'):
                fig = F.image(tmod, 'τm (ns)', 'Turbo', lo_, hi_, pix_b, 'ns')
            elif choice.startswith('τ normal'):
                fig = F.image(tnorm, 'normal lifetime (ns)', 'Turbo', lo_, hi_, pix_b, 'ns')
            elif choice == '領域':
                fig = F.label_overlay(inten_b, labels, names, _('領域（強度に重ね描き）'), pix_b)
            elif choice == 'G':
                fig = F.image(g, f'G (harmonic {calc.harmonics[hi]})', 'Viridis', pixel_um=pix_b)
            elif choice == 'S':
                fig = F.image(s, f'S (harmonic {calc.harmonics[hi]})', 'Viridis', pixel_um=pix_b)
            else:
                fig = F.image(inten_b, 'photons per binned pixel', 'Gray', pixel_um=pix_b)
            st.plotly_chart(fig, key='map')

        summary['phasor'] = dict(frequency_MHz=calc.frequency, pixels=int(np.isfinite(g1).sum()),
                                 global_H1=[float(ph['glob'].real[0]), float(ph['glob'].imag[0])],
                                 global_H2=[float(ph['glob'].real[1]), float(ph['glob'].imag[1])],
                                 model_H1=[float(gg[0]), float(ss[0])],
                                 tau_phase_median=float(np.nanmedian(tphi)) if np.isfinite(tphi).any() else None,
                                 tau_mod_median=float(np.nanmedian(tmod)) if np.isfinite(tmod).any() else None)
        st.plotly_chart(F.histogram([dict(values=tphi, name='τφ'), dict(values=tmod, name='τm'),
                                     dict(values=tnorm, name='τ normal')], title=_('画素ごとの見かけの寿命')), key='hist')

        # ---------------- region analysis
        if names and (labels >= 0).any():
            st.subheader(_('領域ごとの解析'))
            nreg = st.select_slider(_('領域減衰のフィット成分数'), [1, 2, 3], value=min(best_n, 3), key='nreg')
            rows, cv = [], []
            region_out = {}
            for k_, name in enumerate(names):
                m = labels == k_
                if not m.any():
                    continue
                yreg = ph['hb'][m].sum(0).astype(float)
                rres = calc.compute(yreg, bg_per_bin=ph['bg_px'] * m.sum())
                tp_, tm_ = rres.apparent_lifetimes(0)
                fr = pq.reconv_fit(d.t_ns, yreg, irf.t_ns, irf.weights, d.period_ns, nreg)
                row = {_('領域'): name, _('画素'): int(m.sum()), _('光子'): int(yreg.sum()),
                       'G,S (H1)': f'{float(rres.real[0]):.4f}, {float(rres.imag[0]):.4f}',
                       'τφ (ns)': round(float(tp_), 3), 'τm (ns)': round(float(tm_), 3),
                       'fit τ (ns)': ' / '.join(f'{x:.3f}' for x in fr.taus),
                       'I_rel': ' / '.join(f'{x:.3f}' for x in fr.I_rel),
                       'τav,int (ns)': round(fr.tau_av_int, 3), 'χ²r': round(fr.chi2r, 2)}
                rows.append(row)
                cv.append(dict(y=yreg / yreg.max(), name=name, color=F.REGION_COLORS[k_ % len(F.REGION_COLORS)]))
                region_out[name] = dict(pixels=int(m.sum()), photons=int(yreg.sum()),
                                        phasor_H1=[float(rres.real[0]), float(rres.imag[0])],
                                        phasor_H2=[float(rres.real[1]), float(rres.imag[1])],
                                        tau_phase=float(tp_), tau_mod=float(tm_), fit=fr.as_dict())
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            st.plotly_chart(F.decays(d.t_ns, cv, title=_('領域ごとの減衰（正規化）')), key='regdec')
            summary['regions'] = region_out
            st.session_state['region_table'] = pd.DataFrame(rows)
        st.session_state['maps'] = dict(intensity=d.intensity, photons_binned=inten_b, G_H1=g1, S_H1=s1,
                                        G_H2=filt.real[1], S_H2=filt.imag[1], tau_phase=tphi, tau_mod=tmod,
                                        tau_normal=tnorm, region_labels=labels, decay=d.decay, t_ns=d.t_ns,
                                        irf_t=irf.t_ns, irf=irf.weights)

# ------------------------------------------------------------ SymPhoTime
with tabs[3]:
    if not side:
        st.info(_('SymPhoTime の .pqres / .pck / .dat を読み込むと、ここに表示されます。'))
    for n, (k, obj) in side.items():
        with st.expander(f'{n}  ({k})', expanded=True):
            meta = obj['meta']
            st.json({kk: vv for kk, vv in meta.items() if vv not in (None, '', [])}, expanded=False)
            if ptu_key is not None and k in ('pqres', 'pck'):
                rg = meta.get('raw_data_guid') or []
                ok_ = any(str(x).strip('{}').lower() == str(d.meta.get('guid', '')).lower() for x in rg)
                (st.success if ok_ else st.warning)(
                    _('解析中の PTU と同じ測定です（GUID 一致）') if ok_ else _('解析中の PTU とは別の測定です（GUID 不一致）'))
            if k == 'pqres':
                if obj['maps']:
                    mname = st.selectbox(_('マップ'), list(obj['maps']), key=f'm_{n}')
                    img = obj['maps'][mname]
                    lim = (np.nanpercentile(img, 1), np.nanpercentile(img, 99)) if np.isfinite(img).any() else (None, None)
                    st.plotly_chart(F.image(img, mname, 'Turbo' if 'ns' in mname else 'Gray', *lim,
                                            meta.get('pixel_size_um')), key=f'mi_{n}')
                    if ptu_key is not None and 'Fast Lifetime [ns]' in obj['maps'] and b >= 1:
                        # compare SymPhoTime Fast Lifetime with our maps (binned, intensity weighted)
                        flt = obj['maps']['Fast Lifetime [ns]']
                        ev_ = obj['maps'].get('Events [Cnts]')
                        if ev_ is not None and flt.shape == d.intensity.shape:
                            I0 = np.nan_to_num(ev_)
                            fb = pq.bin_image(np.nan_to_num(flt * I0)[..., None], b)[..., 0]
                            ib = pq.bin_image(I0[..., None], b)[..., 0]
                            with np.errstate(invalid='ignore', divide='ignore'):
                                flt_b = fb / ib
                            tp = st.session_state.get('maps', {}).get('tau_phase')
                            if tp is not None and tp.shape == flt_b.shape:
                                flt_b[~np.isfinite(tp)] = np.nan
                                st.plotly_chart(F.histogram([dict(values=flt_b, name='SymPhoTime Fast Lifetime'),
                                                             dict(values=tp, name='τφ (this app)'),
                                                             dict(values=st.session_state['maps']['tau_mod'], name='τm (this app)')],
                                                            title=_('SymPhoTime Fast Lifetime と位相子寿命の比較（同じ画素）')),
                                                key=f'cmp_{n}')
                if obj['rois']:
                    st.caption(f"ROI: {', '.join(f'ROI {i}: {int(m.sum())} px' for i, m in enumerate(obj['rois']))}")
                if obj['curves'] or obj['irfs']:
                    cv = [dict(t=x, y=yy, name=cn, mode='lines') for cn, (x, yy) in {**obj['curves'], **obj['irfs']}.items()]
                    st.plotly_chart(F.decays(None, cv, title=_('保存されている曲線')), key=f'c_{n}')
                if obj['fits']:
                    st.markdown(_('**SymPhoTime のフィット結果**'))
                    st.dataframe(pd.DataFrame(obj['fits']), hide_index=True)
            elif k == 'pck':
                h = obj['histogram']
                st.plotly_chart(F.decays(np.arange(h.size), [dict(y=h, name='checkpoint histogram', mode='lines')],
                                         title=_('チェックポイントのヒストグラム（横軸 = ビン）')), key=f'p_{n}')
            elif k == 'dat':
                import plotly.graph_objects as go
                fig = go.Figure()
                for sn, (x, yy) in obj['series'].items():
                    fig.add_trace(go.Scatter(x=x, y=yy, mode='lines', name=sn))
                ax_ = obj['meta'].get('axes', [])
                fig.update_layout(title=_('SymPhoTime エクスポート'), height=350, xaxis_title=ax_[0] if ax_ else '',
                                  yaxis_title=ax_[1] if len(ax_) > 1 else '')
                st.plotly_chart(fig, key=f'd_{n}')
                rows = []
                for sn, (x, yy) in obj['series'].items():
                    w = np.clip(np.nan_to_num(yy), 0, None).copy()
                    if w.size and x[0] == 0:
                        w[0] = 0  # bin 0 often holds failed fits
                    if w.sum() > 0:
                        cs_ = np.cumsum(w) / w.sum()
                        rows.append({'series': sn, 'mode': round(float(x[np.argmax(w)]), 3),
                                     'mean': round(float(np.sum(x * w) / w.sum()), 3),
                                     'median': round(float(x[np.searchsorted(cs_, 0.5)]), 3)})
                if rows:
                    st.dataframe(pd.DataFrame(rows), hide_index=True)

# ------------------------------------------------------------ export
with tabs[4]:
    if ptu_key is None:
        st.info(_('PTU を解析するとエクスポートできます。'))
    else:
        stem = Path(ptu_label).stem if ptu_label else 'pqflim'
        js = json.dumps(summary, indent=2, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
        st.download_button(_('📋 サマリー (JSON)'), js, f'{stem}_summary.json', 'application/json')
        if st.session_state.get('maps'):
            buf = io.BytesIO()
            np.savez_compressed(buf, **{k: np.asarray(v) for k, v in st.session_state['maps'].items()})
            st.download_button(_('🗺 マップ一式 (NPZ)'), buf.getvalue(), f'{stem}_maps.npz', 'application/octet-stream')
            try:
                import tifffile

                tb = io.BytesIO()
                mp = st.session_state['maps']
                stack = np.stack([mp['tau_phase'], mp['tau_mod'], mp['G_H1'], mp['S_H1'], mp['photons_binned']]).astype(np.float32)
                tifffile.imwrite(tb, stack, metadata={'axes': 'CYX', 'Labels': ['tau_phase', 'tau_mod', 'G', 'S', 'photons']},
                                 imagej=True)
                st.download_button(_('🖼 寿命マップ (ImageJ TIFF)'), tb.getvalue(), f'{stem}_maps.tif', 'image/tiff')
            except ImportError:
                st.caption(_('tifffile をインストールすると TIFF でも保存できます。'))
        if isinstance(st.session_state.get('region_table'), pd.DataFrame):
            st.download_button(_('📊 領域テーブル (CSV)'), st.session_state['region_table'].to_csv(index=False).encode('utf-8-sig'),
                               f'{stem}_regions.csv', 'text/csv')
        st.json(summary, expanded=False)
