"""Plotly figure builders for the Streamlit app."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

REGION_COLORS = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#ff7f0e', '#17becf', '#8c564b', '#e377c2']


def image(img, title='', colorscale='Gray', zmin=None, zmax=None, pixel_um=None, colorbar_title=''):
    ny, nx = img.shape
    kw = {}
    if pixel_um:
        kw = dict(x=np.arange(nx) * pixel_um, y=np.arange(ny) * pixel_um)
    fig = go.Figure(go.Heatmap(z=img, colorscale=colorscale, zmin=zmin, zmax=zmax,
                               colorbar=dict(title=colorbar_title, thickness=12), hoverongaps=False, **kw))
    fig.update_yaxes(autorange='reversed', scaleanchor='x', constrain='domain',
                     title='µm' if pixel_um else 'pixel')
    fig.update_xaxes(constrain='domain', title='µm' if pixel_um else 'pixel')
    fig.update_layout(title=title, margin=dict(l=10, r=10, t=40, b=10), height=450)
    return fig


def label_overlay(intensity, labels, names, title='Regions', pixel_um=None):
    """Grayscale intensity with coloured region labels (labels: -1 = none)."""
    fig = image(intensity, title=title, colorscale='Gray', pixel_um=pixel_um,
                zmax=float(np.nanpercentile(intensity, 99.5)) if np.isfinite(intensity).any() else None)
    fig.data[0].showscale = False
    ny, nx = labels.shape
    kw = dict(x=np.arange(nx) * pixel_um, y=np.arange(ny) * pixel_um) if pixel_um else {}
    for k, name in enumerate(names):
        z = np.where(labels == k, 1.0, np.nan)
        c = REGION_COLORS[k % len(REGION_COLORS)]
        fig.add_trace(go.Heatmap(z=z, colorscale=[[0, c], [1, c]], showscale=False, opacity=0.55,
                                 name=name, hoverinfo='skip', **kw))
    return fig


def universal_circle(fig, frequency_MHz, harmonic=1, ticks=(0.25, 0.5, 1, 2, 4, 8, 16)):
    th = np.linspace(0, np.pi, 300)
    fig.add_trace(go.Scatter(x=0.5 + 0.5 * np.cos(th), y=0.5 * np.sin(th), mode='lines',
                             line=dict(color='gray', width=1), hoverinfo='skip', showlegend=False))
    w = 2 * np.pi * frequency_MHz * harmonic * 1e-3
    tg = [1 / (1 + (w * t) ** 2) for t in ticks]
    ts = [w * t / (1 + (w * t) ** 2) for t in ticks]
    fig.add_trace(go.Scatter(x=tg, y=ts, mode='markers+text', text=[f'{t:g} ns' for t in ticks],
                             textposition='top right', marker=dict(color='gray', size=5),
                             textfont=dict(size=10, color='gray'), hoverinfo='skip', showlegend=False))


def phasor(g, s, frequency_MHz, harmonic=1, weights=None, max_points=40000, bins=250,
           extra_points=None, lines=None, circles=None, labels=None, label_names=None, seed=0):
    """2D histogram of valid pixels + a (sub-sampled) selectable scatter layer.

    The scatter layer is what Streamlit's lasso/box selection operates on; returned
    polygons are applied to *all* pixels in the app.
    """
    ok = np.isfinite(g) & np.isfinite(s)
    gv, sv = g[ok], s[ok]
    fig = go.Figure()
    if gv.size:
        fig.add_trace(go.Histogram2d(x=gv, y=sv, nbinsx=bins, nbinsy=bins, colorscale='Blues',
                                     z=None if weights is None else None, showscale=False,
                                     xbins=dict(start=-0.05, end=1.05), ybins=dict(start=-0.05, end=0.7),
                                     hoverinfo='skip', zmin=0))
        idx = np.arange(gv.size)
        if gv.size > max_points:
            idx = np.random.default_rng(seed).choice(gv.size, max_points, replace=False)
        if labels is not None:
            lv = labels[ok][idx]
            for k, name in enumerate(label_names or []):
                m = lv == k
                fig.add_trace(go.Scattergl(x=gv[idx][m], y=sv[idx][m], mode='markers', name=name,
                                           marker=dict(size=2, color=REGION_COLORS[k % len(REGION_COLORS)], opacity=0.35)))
            m = lv < 0
            fig.add_trace(go.Scattergl(x=gv[idx][m], y=sv[idx][m], mode='markers', name='unassigned',
                                       marker=dict(size=2, color='rgba(0,0,0,0.12)')))
        else:
            fig.add_trace(go.Scattergl(x=gv[idx], y=sv[idx], mode='markers', name='pixels',
                                       marker=dict(size=2, color='rgba(30,60,120,0.12)'), showlegend=False))
    universal_circle(fig, frequency_MHz, harmonic)
    for ln in lines or []:
        fig.add_trace(go.Scatter(x=ln['g'], y=ln['s'], mode='lines+markers', name=ln.get('name', ''),
                                 line=dict(color=ln.get('color', 'red'), width=1, dash='dot'),
                                 marker=dict(size=7), hoverinfo='skip'))
    for k, c in enumerate(circles or []):
        th = np.linspace(0, 2 * np.pi, 100)
        col = REGION_COLORS[k % len(REGION_COLORS)]
        fig.add_trace(go.Scatter(x=c['g'] + c['r'] * np.cos(th), y=c['s'] + c['r'] * np.sin(th), mode='lines',
                                 line=dict(color=col, width=2), name=c.get('name', f'cursor {k + 1}'), hoverinfo='skip'))
    for p in extra_points or []:
        fig.add_trace(go.Scatter(x=[p['g']], y=[p['s']], mode='markers', name=p['name'],
                                 marker=dict(symbol=p.get('symbol', 'x'), size=p.get('size', 11),
                                             color=p.get('color', 'black'), line=dict(width=1, color='white'))))
    fig.update_xaxes(range=[-0.02, 1.02], title='G', constrain='domain')
    fig.update_yaxes(range=[-0.02, 0.62], title='S', scaleanchor='x', constrain='domain')
    fig.update_layout(height=470, margin=dict(l=10, r=10, t=30, b=10), dragmode='lasso',
                      legend=dict(orientation='h', y=-0.15, font=dict(size=10)),
                      title=f'Phasor (harmonic {harmonic}, {frequency_MHz * harmonic:.2f} MHz)')
    return fig


def decays(t, curves, log=True, title='', irf=None, height=430):
    """curves: list of dict(y, name, mode='markers'|'lines', color, dash)."""
    fig = go.Figure()
    for c in curves:
        mode = c.get('mode', 'markers')
        fig.add_trace(go.Scatter(x=c.get('t', t), y=c['y'], mode=mode, name=c['name'],
                                 marker=dict(size=3, color=c.get('color')),
                                 line=dict(width=1.3, color=c.get('color'), dash=c.get('dash'))))
    if irf is not None:
        iy = np.asarray(irf[1], float)
        keep = iy > iy.max() * 1e-3  # hide the far tail so it does not stretch the log axis
        fig.add_trace(go.Scatter(x=np.asarray(irf[0])[keep], y=iy[keep], mode='lines', name='IRF',
                                 line=dict(color='gray', dash='dot')))
    fig.update_yaxes(type='log' if log else 'linear', title='counts')
    fig.update_xaxes(title='time (ns)')
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(font=dict(size=10)))
    return fig


def residuals(t, series, height=220):
    fig = go.Figure()
    for r in series:
        fig.add_trace(go.Scatter(x=t, y=r['y'], mode='lines', name=r['name'], line=dict(width=1, color=r.get('color'))))
    fig.add_hline(y=0, line=dict(color='black', width=0.5))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), yaxis_title='weighted residual',
                      xaxis_title='time (ns)', legend=dict(font=dict(size=10)))
    return fig


def histogram(series, bins=150, xrange=(0, 8), title='', xtitle='lifetime (ns)'):
    fig = go.Figure()
    for s in series:
        v = np.asarray(s['values'])
        v = v[np.isfinite(v)]
        fig.add_trace(go.Histogram(x=v, nbinsx=bins, name=s['name'], histnorm='probability density',
                                   opacity=0.55, xbins=dict(start=xrange[0], end=xrange[1],
                                                            size=(xrange[1] - xrange[0]) / bins)))
    fig.update_layout(barmode='overlay', title=title, height=330, margin=dict(l=10, r=10, t=40, b=10),
                      xaxis_title=xtitle)
    return fig
