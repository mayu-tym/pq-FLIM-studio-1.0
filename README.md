# PQ FLIM Studio

PicoQuant の FLIM データ（PTU / SymPhoTime の `.pqres` `.pck` `.dat`）をブラウザで解析する Streamlit アプリです。
ファイルの読み込みには [ptufile](https://github.com/cgohlke/ptufile)、位相子（phasor）計算には [phasorpy](https://github.com/phasorpy/phasorpy) を使っています。

A Streamlit web app for PicoQuant FLIM data (PTU images and SymPhoTime result files), built on ptufile and phasorpy.

![位相子と領域分割](docs/phasor.png)

## できること

| タブ | 内容 |
|---|---|
| 📄 概要 | 強度画像、メタデータ、フレームごとの光子数（退色の確認） |
| 📉 減衰・IRF | 全画素の減衰曲線を 1〜3 指数で再畳み込みフィット。IRF は ex-Gaussian をデータから推定（推奨）するか、`.pqres` の IRF を使う。残差・τav(強度/振幅平均)・背景を表示 |
| 🔵 位相子・領域 | 画素ごとの位相子（第 1・第 2 高調波）。τφ / τm / 正規寿命マップ。領域分割: 2 成分ライン分割、k-means、円カーソル、位相子上の投げ縄・矩形選択。領域ごとの減衰フィット |
| 🗂 SymPhoTime | `.pqres`（OFLIM/OTCSPC）のマップ・曲線・保存済みフィット、`.pck` の減衰、`.dat` の系列。PTU と同じ測定か（GUID）を自動確認し、Fast Lifetime と位相子寿命を同じ画素で比較 |
| 💾 エクスポート | JSON サマリ、NPZ マップ、ImageJ TIFF、領域 CSV |

![減衰フィット](docs/decay.png)

画像はどちらもアプリ内蔵の合成データ（デモ）です。

### 解析の要点

- **周期が TCSPC ビンの整数倍でなくても正確**: 40 MHz / 80 ps では 1 周期 312.5 ビンです。位相子は実際の時刻から位相を作って計算します（`sample_phase`）。
- **較正**: 既知寿命の単一指数を、推定した IRF と同じビン積分モデルで畳み込んだ合成参照で較正します。理論値との差は G/S で 2×10⁻⁴ 未満です（`tests/test_core.py`）。
- **背景**: 一様な背景（counts/bin）は位相子から厳密に除去します。
- **フィット**: Poisson 重み付き最小二乗、周期的な再畳み込み、局所解を避けるため複数の初期値から開始します。

## インストールと起動

Python 3.10 以上が必要です。

```bash
git clone https://github.com/mayu-tym/pq-FLIM-studio-1.0
cd pq-FLIM-studio-1.0
pip install -e .[app]
streamlit run app/streamlit_app.py
```

ブラウザで http://localhost:8501 を開きます。サイドバー上部の「Language / 言語」で日本語と英語を切り替えられます（The UI is available in Japanese and English）。

データはサイドバーで次のどれかを選びます。

- **アップロード**: PTU と、同じ測定の `.pqres` / `.pck` / `.dat` をまとめてドロップ（上限 4 GB、`.streamlit/config.toml` で変更可）
- **ローカルパス**: ファイルまたはフォルダのパス（大きな PTU はこちらが速い）
- **デモ**: 合成データ

## ライブラリとして使う

```python
import pqflim as pq

d = pq.load_ptu('sample.ptu', channel=0)            # (Y, X, H) ヒストグラム
irf, fit = pq.fit_exgauss_irf(d.t_ns, d.decay, d.period_ns, d.dt_ns, ncomp=3)
print(fit.taus, fit.chi2r)

calc = pq.PhasorCalculator(d.t_ns, d.period_ns, irf, irf_shift_ns=fit.shift_ns)
ph = pq.filter_and_threshold(calc.compute(pq.bin_image(d.hist, 2)), min_photons=60)
tau_phi = ph.apparent_lifetimes()[0]
labels, centers = pq.kmeans_phasor(ph.real[0], ph.imag[0], k=2)
```

## テスト

```bash
pip install -e .[app,test]
pytest -q
```

## ライセンス

MIT
