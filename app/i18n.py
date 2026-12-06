"""UI translations. Japanese text is the key; English is looked up when LANG == 'en'."""

from __future__ import annotations

LANG = 'ja'

EN = {
    # sidebar
    'PicoQuant PTU / SymPhoTime 解析 — ptufile + phasorpy': 'PicoQuant PTU / SymPhoTime analysis — ptufile + phasorpy',
    'データ': 'Data',
    'アップロード': 'Upload',
    'ローカルパス': 'Local path',
    'デモ（合成データ）': 'Demo (synthetic data)',
    'ファイルパス（1行に1つ、フォルダ可）': 'File paths (one per line, folders allowed)',
    '解析する PTU': 'PTU to analyse',
    '読み込み設定': 'Loading options',
    '検出チャネル (0 始まり)': 'Detector channel (0-based)',
    '最大フレーム数 (0 = 全部)': 'Max frames (0 = all)',
    '読み込めません': 'cannot be read',
    '解析設定': 'Analysis settings',
    'フィット（ex-Gaussian, 推奨）': 'Fit (ex-Gaussian, recommended)',
    'SymPhoTime の Calculated IRF は形が合わないことがあるため、データから ex-Gaussian IRF をフィットするのが既定です。':
        "SymPhoTime's calculated IRF often has the wrong shape, so by default an ex-Gaussian IRF is fitted to the data.",
    'IRF フィット時の指数成分数': 'Exponential components for the IRF fit',
    '位相子較正・背景に使うモデル': 'Model used for phasor calibration / background',
    'IRF シフトと背景をこのモデルのフィット値から取ります': 'IRF shift and background are taken from this model fit',
    '空間ビニング': 'Spatial binning',
    '最小光子数（ビン後の画素）': 'Min photons (per binned pixel)',
    'メディアンフィルタ サイズ': 'Median filter size',
    'メディアンフィルタ 回数 (0 = なし)': 'Median filter repeats (0 = none)',
    # main
    '左のサイドバーから PTU ファイル（必要なら SymPhoTime の .pqres / .pck / .dat も）を指定するか、「デモ（合成データ）」を選んでください。':
        'Choose a PTU file in the sidebar (optionally with SymPhoTime .pqres / .pck / .dat files), '
        'or select "Demo (synthetic data)".',
    'SymPhoTime ファイルのみ': 'SymPhoTime files only',
    '📄 概要': '📄 Overview',
    '📉 減衰・IRF': '📉 Decay & IRF',
    '🔵 位相子・領域': '🔵 Phasor & regions',
    '💾 エクスポート': '💾 Export',
    # overview
    '強度 (photons/pixel)': 'Intensity (photons/pixel)',
    '装置': 'Hardware', 'ソフト': 'Software', 'レコード': 'Record type', 'サイズ': 'Size',
    '繰り返し (MHz)': 'Repetition rate (MHz)', 'TCSPC 分解能 (ps)': 'TCSPC resolution (ps)',
    '1周期のビン数': 'Bins per period', '使用': 'used', '光子数': 'Photons',
    '平均光子/画素': 'Mean photons/pixel', '画素サイズ (µm)': 'Pixel size (µm)', 'フレーム': 'Frames',
    '項目': 'Item', '値': 'Value',
    '光子数 (相対)': 'Photons (relative)', '平均到達時間の変化 (ns)': 'Change of mean arrival time (ns)',
    'フレームごとの退色・寿命ドリフト': 'Bleaching / lifetime drift per frame',
    # decay
    'データ（全画素）': 'Data (all pixels)',
    '全体減衰と再畳み込みフィット': 'Global decay and reconvolution fits',
    'IRF パラメータ: ': 'IRF parameters: ',
    'χ²r が 1 に近いほど良い。立ち上がり付近に系統的な残差がある場合は IRF の形が合っていません。':
        'χ²r close to 1 is best. Systematic residuals around the rising edge mean the IRF shape does not match.',
    '参照減衰（SymPhoTime ファイル）を同じ IRF でフィット': 'Reference decays (SymPhoTime files) fitted with the same IRF',
    '参照': 'Reference', '参照のフィット成分数': 'Components for reference fits',
    '正規化減衰の比較': 'Normalised decays',
    # phasor
    '高調波': 'Harmonic', '1 (基本)': '1 (fundamental)',
    '**領域の決め方**': '**Region definition**', '方法': 'Method',
    'なし': 'None', '2成分ライン分割': 'Two-component line', 'k-means クラスタ': 'k-means clusters',
    '円カーソル': 'Circle cursors', '投げ縄・矩形（位相子上で描く）': 'Lasso / box (draw on phasor)',
    '長い成分 τ (ns)': 'Long component τ (ns)', '短い成分 τ (ns)': 'Short component τ (ns)',
    '長い成分の割合のしきい値': 'Threshold on long-component fraction',
    'クラスタ数': 'Number of clusters', 'カーソル数': 'Number of cursors', '半径': 'radius',
    '位相子プロット上で投げ縄または矩形で囲み、「選択を領域に追加」を押します（調和 1 の座標で判定）。':
        'Draw a lasso or box on the phasor plot, then press "Add selection as region" (evaluated on harmonic 1).',
    '全光子': 'All photons', 'フィット': 'fit',
    '選択を領域に追加': 'Add selection as region', '領域をすべてクリア': 'Clear all regions',
    'マップ': 'Map', 'τφ 位相寿命': 'τφ phase lifetime', 'τm 変調寿命': 'τm modulation lifetime',
    'τ normal': 'τ normal', '領域': 'Regions', 'G': 'G', 'S': 'S', '強度（ビン後）': 'Intensity (binned)',
    '領域（強度に重ね描き）': 'Regions (over intensity)',
    '画素ごとの見かけの寿命': 'Apparent lifetimes per pixel',
    '領域ごとの解析': 'Per-region analysis', '領域減衰のフィット成分数': 'Components for region fits',
    '画素': 'Pixels', '光子': 'Photons', '領域ごとの減衰（正規化）': 'Region decays (normalised)',
    # SymPhoTime
    'SymPhoTime の .pqres / .pck / .dat を読み込むと、ここに表示されます。':
        'Load SymPhoTime .pqres / .pck / .dat files to show them here.',
    '解析中の PTU と同じ測定です（GUID 一致）': 'Same measurement as the analysed PTU (GUID match)',
    '解析中の PTU とは別の測定です（GUID 不一致）': 'Different measurement from the analysed PTU (GUID mismatch)',
    'SymPhoTime Fast Lifetime と位相子寿命の比較（同じ画素）':
        'SymPhoTime Fast Lifetime vs phasor lifetimes (same pixels)',
    '保存されている曲線': 'Stored curves', '**SymPhoTime のフィット結果**': '**SymPhoTime fit results**',
    'チェックポイントのヒストグラム（横軸 = ビン）': 'Checkpoint histogram (x = bin)',
    'SymPhoTime エクスポート': 'SymPhoTime export',
    # export
    'PTU を解析するとエクスポートできます。': 'Analyse a PTU file to enable export.',
    '📋 サマリー (JSON)': '📋 Summary (JSON)', '🗺 マップ一式 (NPZ)': '🗺 All maps (NPZ)',
    '🖼 寿命マップ (ImageJ TIFF)': '🖼 Lifetime maps (ImageJ TIFF)',
    'tifffile をインストールすると TIFF でも保存できます。': 'Install tifffile to also save TIFF.',
    '📊 領域テーブル (CSV)': '📊 Region table (CSV)',
}


def _(s: str) -> str:
    """Translate a Japanese UI string to the current language."""
    if LANG == 'en':
        return EN.get(s, s)
    return s
