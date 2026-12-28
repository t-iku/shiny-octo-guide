# 高精度 Audio-to-MIDI 変換アプリケーション 仕様書

- **文書バージョン**: 1.1.0
- **対象リポジトリ**: `t-iku/shiny-octo-guide`
- **対象言語 / ランタイム**: Python 3.11 / 3.12
- **関連文書**: [要件定義書](./requirements.md) / [Phase 1 実装計画書](./implementation_plan.md)

---

## 1. プロジェクト概要・目的

### 1.1 背景と課題
音楽ファイル（WAV / MP3 / FLAC 等）から自動的に MIDI ファイルを生成する技術（Automatic Music Transcription: AMT）は大きく進歩しているが、**単一の汎用モデルにフルミックス音源をそのまま入力する従来手法**には、実用上の精度限界が存在する。

| 主な精度低下要因 | 発生する現象 |
| :--- | :--- |
| **楽器間のマスキング・倍音干渉** | 複数楽器の倍音が重なり、ゴーストノート・オクターブ誤認識・楽器誤分類が多発する |
| **楽器特性のミスマッチ** | ピアノ（高密度和音・ペダル）、ボーカル（ビブラート・しゃくり）、ドラム（非音高打楽器）を単一モデルで最適に処理できない |
| **チューニングずれ (A4 ≠ 440Hz)** | 基準ピッチが 442Hz や半音単位からずれた音源で、ノート境界や半音判定が不安定になる |
| **残響（リバーブ）の影響** | 残響尾が音符の持続と誤認され、オフセット（音終わり）が過剰に伸びる・次の和音と濁る |
| **リズム構造の欠落** | 絶対秒ベースの固定 BPM（例: 120 BPM）出力となり、DAW 上で小節線・拍子グリッドに一致しない |
| **ベロシティの平坦化** | 汎用モデルでは強弱推定が粗く、機械的な出力になりやすい |

### 1.2 目的と設計思想
本アプリケーション（パッケージ名: `music2midi`）は、Python を用いて **「音源分離 × 楽器特化型 AI/DSP 採譜 × 高精度ビート解析 × 音楽理論的後処理」** を統合した **6ステージ・ハイブリッドパイプライン** を構築し、DAW（Ableton Live, Logic Pro, Cubase 等）でのアレンジ・耳コピ・リミックスにそのまま活用できる実用レベルの高精度マルチトラック MIDI を生成することを目的とする。

#### コア設計原則
1. **Divide & Conquer（分割統治）**: SOTA 音源分離モデルで楽器パートを分離し、各楽器に最適な専用採譜エンジンを割り当てる。
2. **中間表現（IR）キャッシュによる高速イテレーション**: 重い深層学習推論の結果（分離ステム、構造解析結果、生ノート・コントロールイベント）を中間表現として保存し、クオンタイズ強度・感度・フィルタ調整時は **再推論なし（1秒未満）** で MIDI を再生成できる構造にする。
3. **プラガブル＆ライセンスセーフ・アーキテクチャ**: 音源分離・ビート解析・各楽器採譜を共通インターフェースとモデルレジストリで抽象化し、`license_policy="commercial_safe"`（デフォルト）では MIT / Apache-2.0 / BSD / ISC 系の商用利用可能構成のみで完結させる。
4. **ハードウェア適応性とメモリ安全性**: Google Colab (NVIDIA T4 16GB / L4 / A100)、ローカル CUDA GPU、Apple Silicon (MPS)、CPU 環境に対応し、ステージ完了ごとに VRAM を明示的に解放する逐次モデルロード戦略を採用する。

---

## 2. 高精度化のための技術戦略とアーキテクチャ

### 2.1 全体処理パイプライン

```mermaid
flowchart TD
    Input["入力音源 (WAV / FLAC / MP3 / M4A / OGG / AAC)"] --> S1["Stage 1: 前処理・時間長不変チューニング補正"]
    S1 --> S2["Stage 2: グローバル音楽構造解析\n(Beat This! / 可変テンポマップ / 拍子・キー推定)"]
    S1 --> Branch{"プリセット判定"}

    Branch -- "フルミックス (balanced / ultra / fast)" --> S3["Stage 3: 階層型音源分離 & アクティブステム判定\n(HTDemucs [商用安全] / RoFormer + De-Reverb [all])"]
    Branch -- "ソロ音源 (solo-*)" --> S4_Solo["Stage 4: 指定楽器専用エンジンへ直結"]

    S3 --> Vocals["Vocals ステム"]
    S3 --> Piano["Piano ステム"]
    S3 --> Drums["Drums ステム"]
    S3 --> Bass["Bass ステム"]
    S3 --> Guitar["Guitar / Other ステム"]

    Vocals --> M_V["Phase 1/商用安全: Basic Pitch + pyin F0\nPhase 2 (all): ROSVOT / SOME + RMVPE"]
    Piano --> M_P["Transkun v2\n(和音 + ペダルCC64 + ベロシティ)"]
    Drums --> M_D["Phase 1/商用安全: SpectralDrumTranscriber\nPhase 2 (all): LarsNet 5-Stem + オンセット"]
    Bass --> M_B["低域バンドパス + Basic Pitch\n+ CQTオクターブ補正 + モノフォニック化"]
    Guitar --> M_G["Basic Pitch (ONNX)\n(ポリフォニック + ピッチベンド)"]

    M_V --> IR["中間表現キャッシュ (IR Store)\nTrackIR / BeatGrid / FLAC Stems"]
    M_P --> IR
    M_D --> IR
    M_B --> IR
    M_G --> IR
    S4_Solo --> IR
    S2 --> IR

    IR --> S5["Stage 5: 音楽的・信号処理的後処理\n倍音抑制 / フィルタ / ベロシティ再補正 / 適応クオンタイズ"]
    S5 --> S6["Stage 6: MIDI構築 & 品質検証\nSMF Format 1 + PianoRoll JSON + FluidSynth試聴WAV + レポート"]
```

### 2.2 モデル選定・ライセンス対応マトリクス

各タスクにおいて、**商用安全標準構成（Phase 1 標準 / `license_policy="commercial_safe"`）** と **研究・最高精度構成（`license_policy="all"`、一部 Phase 2 プラグイン）** を明確に分離して定義する。

| 担当領域 | 商用安全標準 (`commercial_safe`, Phase 1 実装) | 高精度・研究モード (`all`) | 軽量 / 異常時フォールバック | 選定理由とライセンス区分 |
| :--- | :--- | :--- | :--- | :--- |
| **音源分離 (6ステム / カスケード)** | **HTDemucs (`htdemucs_6s` / `htdemucs_ft`)** [MIT] | **Mel-Band RoFormer** + **BS-RoFormer-SW** (`audio-separator`) [重み未明記] | **HTDemucs (`htdemucs` 4s)** [MIT] | `commercial_safe` は Meta 公式 MIT 重みに統一。`all` では最高 SDR の RoFormer 系を解禁 |
| **残響除去 (任意)** | 無効（バイパス） | **UVR De-Reverb** (`audio-separator`) [重み未明記] | 無効（バイパス） | 重みライセンス未明記のため `commercial_safe` では安全側で無効化 |
| **ビート・拍子解析** | **Beat This!** (`beat_this`) [MIT] | **Beat This!** [MIT] | `librosa.beat` [ISC] | 可変テンポ・変拍子に強い SOTA。学習データ注記を回避したい超保守運用向けに `librosa` 切替も提供 |
| **ピアノ採譜** | **Transkun v2** [MIT] | **Transkun v2** [MIT] | **Basic Pitch (ONNX)** [Apache-2.0] | コード・重みとも MIT でオンセット・オフセット・ベロシティ・CC64 ペダルを高精度推定 |
| **ボーカル採譜** | **Basic Pitch (ONNX, ボーカル特化)** + **`librosa.pyin`** [Apache-2.0 / ISC] | *(Phase 2)* **ROSVOT / SOME** + **RMVPE / FCPE** [CC BY-NC 系] | **Basic Pitch (ONNX)** [Apache-2.0] | Phase 1 は商用安全な単音最適化＋連続 F0 ベンド補完を標準装備し、Phase 2 で歌唱特化 AST を追加 |
| **ドラム採譜** | **`SpectralDrumTranscriber`**（内製マルチバンド DSP 分類） [MIT] | *(Phase 2)* **LarsNet (5-stem)** + オンセット解析 [CC BY-NC 4.0] | 簡易3帯域オンセット (Kick/Snare/HH) [MIT] | 分離済みドラムステムに対し帯域独立オンセット検出を行うことで商用安全かつ同時打点を高精度検出 |
| **ベース採譜** | **低域特化 Basic Pitch (ONNX)** + **CQT オクターブ補正** [Apache-2.0] | 同左（Phase 2 で FCPE 照合選択可） | **Basic Pitch** (モノフォニック強制) | 低域の第2倍音による1オクターブ上誤検出を CQT エネルギー比較で補正 |
| **ギター / その他** | **Basic Pitch (ONNX)** [Apache-2.0] | **Basic Pitch (ONNX)** / *(Phase 2)* **YourMT3+** [GPL-3.0] | **Basic Pitch (ONNX)** | TensorFlow 非依存の ONNX Runtime で高速・省メモリにポリフォニック採譜 |

> [!NOTE]
> **ライセンスポリシー制御 (`license_policy`)**
> 設定キー `license_policy` は `"commercial_safe"`（デフォルト）、`"strict_commercial"`（非商用モデル明示指定時に例外停止）、`"all"`（研究・個人利用向け全モデル解禁）の3値を取る。詳細は [要件定義書 セクション3](./requirements.md) を参照。

---

## 3. 処理パイプライン詳細仕様

### Stage 1: 入力・前処理 (Ingest & Preprocessing)

1. **デコード・チャンネル正規化・リサンプリング**
   - 対応入力形式: `.wav`, `.flac`, `.mp3`, `.m4a`, `.ogg`, `.aac`（`soundfile` 優先、非対応圧縮形式は `ffmpeg` サブプロセス経由で PCM デコード）。破損ファイル・非音声・長さ `0` 秒の入力は `AudioInputError` を送出する。
   - **チャンネル正規化**:
     - `1ch (Mono)`: 構造解析用 Mono としてそのまま使用し、ステレオ入力必須の分離モデルには Dual-Mono（左右同一複製）で供給する。
     - `2ch (Stereo)`: 標準ステレオとして保持し、構造解析用 Mono は $(L + R) / 2$ で生成する。
     - `3ch 以上 (5.1ch 等)`: `ffmpeg -ac 2`（ITU-R BS.775 係数）によりステレオへ自動ダウンミックスする。
   - **内部標準フォーマット**: **44.1 kHz / 32-bit float / Stereo & Mono**。各モデル固有の要求サンプリングレート（16 kHz / 22.05 kHz / 44.1 kHz）への変換は `soxr` (`VHQ`) で実行する。元音源のサンプルレートが `< 16 kHz` の場合は高域ドラム特徴量欠損に関する警告を `report.json` に記録する。
2. **信号正規化・極短/無音ガード・タイムライン保全**
   - DC オフセット除去（高域通過フィルタ 20 Hz, 2次ゼロ位相 Butterworth `sosfiltfilt`）。
   - **極短・無音ガード付きラウドネス正規化**:
     - ピークレベルが `< -80.0 dBFS` の実質完全無音ファイルはゲイン増幅を行わず（`-inf` LUFS による `NaN`/`Inf` 爆発防止）、後続の分離・採譜をスキップして空の有効 SMF と警告レポートを出力する。
     - 音声長が `0.4 秒` 以上の場合: `pyloudnorm` により目標 `-14.0 LUFS` へ正規化し、トゥルーピークが `-1.0 dBFS` を超える場合はリミッティング（ゲイン抑制）を適用する。
     - 音声長が `0.4 秒` 未満の場合: ITU-R BS.1770 ゲーティングブロック長未満のため、ピーク正規化（`-1.0 dBFS`）へ自動フォールバックする。
   - **タイムライン厳密保全**: 先頭・末尾の無音区間境界 `[active_start_sec, active_end_sec]` を検出してメタデータに記録するが、**音声波形自体は物理トリムしない**。これにより全ステージ・分離ステム・MIDI・A/B 比較 WAV・Web UI プレイヤーの時刻原点を元音源の `t = 0.0 秒` に完全一致させる。
3. **基準ピッチ（チューニング）推定と時間長不変補正**
   - HPSS 調性成分の CQT スペクトログラムから基準ピッチ A4 = 440 Hz の偏差 $\Delta c \in [-50, +50]$ セントを推定（`librosa.estimate_tuning` ベース）。
   - $|\Delta c| > 15$ セントの場合、設定に応じて以下を適用する：
     - `auto_shift`（デフォルト推奨）: **採譜エンジンへ渡す音声テンソルのみ**に対し、**再生時間（サンプル数 $N$）を一切変えないピッチシフト**（フェーズボコーダ / `librosa.effects.pitch_shift` 後に厳密サンプル長 $N$ へクロップ/パディング）で $-\Delta c$ セント補正して 440 Hz 基準で推論する。※ リサンプリングによる再生速度変更はタイムラインずれ（3分曲で数秒のドリフト）を引き起こすため禁止する。また、キャッシュ保存する分離ステム音声は元音源と同じピッチを維持する。
     - `passthrough`: 補正せずそのまま推論し、`report.json` に推定偏差のみ記録する。

---

### Stage 2: グローバル音楽構造解析 (Global Musical Analysis)

1. **ビート・ダウンビート追跡とビートレス音源フォールバック**
   - **Beat This!**（または `--beat-model librosa`）を用いて全拍時刻 $B = \{b_1, b_2, \dots, b_N\}$ とダウンビート（小節頭）時刻 $D \subset B$ を検出する。
   - **フォールバック規約**: 短尺音源・アンビエント・アカペラ自由リズム等で検出拍数が $N < 4$ の場合、または隣接拍間隔が異常値（BPM 換算で `< 30` または `> 300` のみ）の場合は、固定テンポ `120.0 BPM`・拍子 `4/4` にフォールバックし、Stage 5 の適応クオンタイズを自動無効化（実効 `quantize_strength = 0.0`）した上で `report.json` に警告を記録する。
2. **拍子推定と可変テンポマップ生成**
   - **拍子推定**:
     - 連続するダウンビート間の拍数分布から小節あたり拍数（$2, 3, 4, 5, \dots$）の最頻値およびセクション変化点を算出する（ダウンビート数が 3 未満の場合は `4/4` 既定）。
     - 単純拍子と複合拍子の識別（例: 2拍系 `2/4` vs `6/8`、3拍系 `3/4` vs `9/8`）は、拍内のオンセット強度包絡における **2分割（8分音符）対 3分割（3連系）エネルギー比** を比較して判定する。
   - **可変テンポマップ生成**:
     - 局所テンポ $\text{BPM}_i = \frac{60}{b_{i+1} - b_i}$ を算出し、異常外れ値を除去した上でモード別に平滑化する：
       - `constant`: 曲全体の代表 BPM（中央値）を単一テンポとして設定（打ち込み・EDM 向け）。
       - `piecewise`（デフォルト）: 小節単位の中央値平滑化＋変化点検出（隣接区間差が閾値 $\pm 1.5$ BPM 以上の箇所にのみ `set_tempo` を挿入）。
       - `expressive`: 拍単位のテンポ変化を保持（クラシック・ルバート生演奏向け、極端なグリッチ防止のため $[30, 300]$ BPM にクランプ）。
3. **秒 ↔ MIDI Tick 変換とアウフタクト（弱起）整合仕様**
   - 元音源の先頭 `t = 0.0 秒` を常に **`0 Tick`** とし、**負の Tick や負のデルタタイムを絶対に発生させない**単調増加の区分線形写像 $\text{tick}(t)$ を定義する：
     - **先頭リードイン / アウフタクト区間 ($0 \le t < d_1$)**: 最初のダウンビート $d_1 > 0$ の前に拍（弱起）または無音リードインが存在する場合、$[0, d_1)$ をピックアップ小節（または初期テンポ $\text{BPM}_{\text{lead}}$ によるリードイン拍）として割り当て、$t = 0.0\text{s} \mapsto 0\text{ Tick}$ を保ちながら $d_1$ が DAW 上の正確な小節線（Bar 2 Beat 1 等）に一致するように構成する。
     - **ビート区間 ($b_i \le t < b_{i+1}$)**: 各テンポ区間の `set_tempo` に厳密に対応する線形補間で Tick へ変換する。
     - **末尾余韻区間 ($t \ge b_N$)**: 最終テンポ $\text{BPM}_{\text{last}}$ を用いて線形外挿する。
4. **キー（調）およびコード進行概略推定**
   - HPSS 調性成分の CQT クロマグラムから Krumhansl-Schmuckler 法によりグローバルキー（長調/短調 24 キー）および小節単位のトライアド/セブンスコード概略を推定し、MIDI `key_signature` メタイベントと Stage 5 スケール診断へ提供する。

---

### Stage 3: 階層型音源分離 & 残響除去 (Hierarchical Stem Separation)

実行プリセットおよび `license_policy` に応じて分離パイプラインを切り替える。

| プリセット | `commercial_safe`（デフォルト）分離構成 | `all`（高精度・研究）分離構成 | Stage 4 へのステムルーティング |
| :--- | :--- | :--- | :--- |
| **`ultra`** | 1. **`htdemucs_ft`** で `Vocals` / `Inst` 分離<br>2. `Inst` を **`htdemucs_6s`** で6ステム分離（2段目の残差 `vocals` は破棄） | 1. **Mel-Band RoFormer** で `Vocals` / `Inst` 分離<br>2. `Inst` を **BS-RoFormer-SW (6s)** で分離（残差 `vocals` 破棄）<br>3. `Vocals` / `Piano` へ **UVR De-Reverb** 適用 | `vocals`, `piano`, `drums`, `bass`, `guitar`, `other` の全6トラック |
| **`balanced`** | **`htdemucs_6s`** で一括 6 ステム分離 | **BS-RoFormer-SW (6s)** で一括 6 ステム分離 | 全6トラック |
| **`fast`** | **`htdemucs` (4-stem)** で高速 4 ステム分離 | **`htdemucs` (4-stem)**（Phase 2 で YourMT3+ 直結選択可） | `vocals`, `drums`, `bass`, `other` の4トラック（`piano`/`guitar` は分離せず `other` で一括ポリフォニック採譜） |
| **`solo-*`** | **音源分離をスキップ** | **音源分離をスキップ**（任意で De-Reverb のみ可） | 指定された単一楽器トラック（`piano`/`vocals`/`guitar`/`bass`/`drums`/`other`）のみへ直結 |

#### アクティブステム自動判定（空トラック除外）
分離後の各ステムに対し、全体 RMS レベルおよびフレーム単位（窓長 50 ms）の有音区間比率（`frame_rms > -50 dBFS`）を計測する。全体 RMS が閾値（デフォルト `-45.0 dBFS`）未満、かつ有音区間比率が `1.0%` 未満のステムは `active = False` と判定して Stage 4 の採譜をスキップする。全ステムが `active = False` となった場合もエラー終了せず、Track 0 のみを持つ有効な空 MIDI を出力して警告を記録する。

---

### Stage 4: パート別特化型トランスクリプション (Instrument-Specialized Transcription)

すべての採譜アダプタは `BaseTranscriber` を継承し、`TrackIR`（生 `NoteEvent` 配列＋`ControlEvent` 配列）を返す。

#### 共通仕様: 長尺音源のスライディングウィンドウ推論と境界結合
長尺音源による VRAM OOM を防ぐため、窓長 $W$（例: 20〜30 秒）・オーバーラップ $O$（例: 4 秒）でチャンク推論する場合、隣接チャンク $k$ と $k+1$ の重複区間 $[t_a, t_b]$ の中央時刻 $t_{\text{mid}} = (t_a + t_b) / 2$ を境界線とする：
1. チャンク $k$ からは `onset_sec < t_mid` のノートを採用し、チャンク $k+1$ からは `onset_sec >= t_mid` のノートを採用する（重複区間の二重出力防止）。
2. チャンク $k$ のノートが $t_{\text{mid}}$ 付近まで持続し（`offset_sec >= t_mid - 0.05`）、かつチャンク $k+1$ に同一ピッチで $|t_{\text{onset}} - t_{\text{mid}}| \le 0.08\text{s}$ のノートが存在する場合、単一の持続ノートへ結合する。
3. サステインペダル（`CC64`）等のコントロールイベントも $t_{\text{mid}}$ で切り替えるとともに、境界時点の ON/OFF 状態不整合があれば補正イベントを補間する。

#### 4.1 Piano（ピアノ）
- **モデル**: **Transkun v2** [MIT]（異常時フォールバック: Basic Pitch ONNX）
- **抽出対象**: ノートイベント（Pitch: A0[21]〜C8[108], Onset, Offset, Velocity）およびサステインペダル（`CC64`: 0〜127）。

#### 4.2 Vocals（ボーカル）
- **Phase 1 標準 / `commercial_safe` 構成**:
  1. **Basic Pitch (ONNX)** をボーカル音域 `C2[36]〜C6[84]`・高感度オンセット設定で実行し、同時発音候補から最大信頼度系列を選ぶモノフォニック化（レガート連結最適化）で音符境界（Pitch, Onset, Offset）を決定する。
  2. **`librosa.pyin`**（10 ms ホップ）で連続基本周波数 $F_0(t)$ と有声確率を抽出し、`vocal_pitch_bend: true` の場合は各ノート区間内の基準ピッチからの偏差（セント）を `PitchBendPoint(rel_time_sec, cents)` として記録する。
- **Phase 2 拡張 / `all` 構成**: **ROSVOT** または **SOME** によりビブラートを吸収した音符境界を推定し、**RMVPE / FCPE** の高分解能 $F_0(t)$ でピッチベンドおよび任意で `CC11`（Expression）を付与する。

#### 4.3 Drums（ドラム）
- **Phase 1 標準 / `commercial_safe` 構成 (`SpectralDrumTranscriber` [MIT])**:
  単一ラベル分類器では「Kick と Hi-Hat の同時打点」等を取りこぼすため、分離済み `drums` ステムに対して**3系統の周波数帯域別・独立オンセット検出器**を並列実行するマルチホット検出アーキテクチャを採用する：
  1. **Low Band (30–160 Hz, Kick 検出)**: サブベース帯域エネルギー包絡の適応ピーク検出により **Acoustic Bass Drum (GM 36)** を検出（最小再発火間隔 `45 ms`）。
  2. **Body & Mid-Snap Band (160–3500 Hz, Snare / Toms 検出・分類)**: 中域オンセット打点直後 `30 ms` 窓の**スペクトル平坦度（Spectral Flatness）**・ゼロ交差率・自己相関基本周波数ピークを計測：
     - 広帯域ノイズ成分が支配的（高平坦度）→ **Acoustic Snare (GM 38)**
     - 明確なピッチ減衰を持つ有音打撃（低平坦度）→ ピーク周波数帯域に応じ **Low Tom (GM 41: <110 Hz) / Mid Tom (GM 45: 110–175 Hz) / High Tom (GM 48: >175 Hz)** へ分類。
  3. **High / Air Band (5000–16000 Hz, Hi-Hat / Cymbals 検出・分類)**: 高域オンセット打点後の包絡減衰時間（`-15 dB` 減衰到達時間 $\tau$）、アタック波高率（Crest Factor）、中域（2–5 kHz）エネルギー広がり比から分類：
     - 短減衰（$\tau < 120\text{ ms}$）かつ狭高域集中 → **Closed Hi-Hat (GM 42)**
     - 中〜長減衰（$\tau \ge 120\text{ ms}$）かつ高域集中 → **Open Hi-Hat (GM 46)**
     - 強トランジェント＋広帯域拡散（2–16 kHz）＋長減衰（$\tau > 350\text{ ms}$）→ **Crash Cymbal 1 (GM 49)**
     - 金属的ピング音（高波高率＋持続減衰）→ **Ride Cymbal 1 (GM 51)**
     - **Hi-Hat Choke 規約**: Open Hi-Hat (46) の減衰窓内で Closed Hi-Hat (42) が発火した場合、Open Hi-Hat のノートオフセットを当該 Closed Hi-Hat オンセット時刻で即座にチョーク（トリム）する。
  4. **ベロシティ推定**: 各打点の該当帯域における $[t_{\text{onset}} - 5\text{ms}, t_{\text{onset}} + 30\text{ms}]$ ピーク RMS（dB）を曲内パーセンタイル基準で `[30, 127]` にマッピングする。
- **Phase 2 拡張 / `all` 構成**: **LarsNet** により `Kick / Snare / Toms / Hi-Hat / Cymbals` の 5 ステムへ物理分離した後に各ステムで上記オンセット・サブクラス分類を実行する。

#### 4.4 Bass（ベース）
- **前処理**: 30 Hz〜600 Hz のバンドパスフィルタで高域ブリード（ギターやスネアの分離漏れ）を遮断。
- **採譜 & オクターブ誤認識補正**: **Basic Pitch (ONNX)**（音域制限: E1[28]〜G4[67]）で候補ノートを抽出した後、各候補の基本周波数 $f_0$ と 1 オクターブ下 $f_0 / 2$（$f_0 / 2 \ge 41.2\text{ Hz}$ の範囲）の CQT エネルギー比 $E(f_0/2) / E(f_0)$ を検査し、閾値（デフォルト `0.35`）以上の基本音エネルギーが存在する場合は 1 オクターブ下（`-12` 半音）へ補正する。
- **モノフォニック化**: 同一トラック内の時間重複を解消し、後発ノートのオンセットで先行ノートを自動トリムする。

#### 4.5 Guitar / Other（ギター・シンセ・ストリングス等）
- **モデル**: **Basic Pitch (ONNX)**（ポリフォニック＋ピッチベンド抽出対応。Phase 2 `all` では `Other` に対して `YourMT3+` も選択可）。
- **ギター特化設定**: 音域制限 `E2[40]〜E6[88]`。歪みギターの高次倍音ノイズを抑えるため、オンセット閾値をやや高め（デフォルト `0.55`）とし、Stage 5 の倍音抑制フィルタを有効化する。

---

### Stage 5: 音楽的・信号処理的後処理 (Musical Post-Processing)

本ステージは **中間表現（IR）** を入力として純粋に CPU 上で高速（`< 0.5 秒`）に動作する。

1. **物理音域クランプ & 最小長フィルタ**
   - 楽器別妥当音域外のノートを除去し、最小持続時間未満のスパイクノイズを除去する（デフォルト: Piano `35ms`, Vocals `60ms`, Bass `50ms`, Guitar `40ms`, Other `40ms`、Drums は一律 `50ms` 固定長へ正規化）。
2. **倍音ゴーストノート抑制 (Harmonic Ghost Suppression)**
   - 同一トラック内でオンセット時刻差 $|\Delta t_{\text{onset}}| \le 30\text{ms}$ 以内のノートペア $(n_{\text{low}}, n_{\text{high}})$ について、ピッチ差が `+12`（オクターブ）、`+19`（12度）、`+24`（2オクターブ）のいずれかであり、かつ `conf_high < 0.65` かつ `vel_high / vel_low < 0.45` の場合、倍音由来の偽陽性として削除する（Piano トラックは意図的なオクターブ奏法保護のためデフォルト無効）。
3. **同音フラグメント結合 & 重複解消**
   - 同一ピッチでギャップ `< 25ms` かつ後続オンセット確信度が低い（`< 0.6`）断片を1つの持続音へ結合し、その後に残る同一ピッチの時間重複は先行ノートの `offset_sec` を後発 `onset_sec` 直前へトリムする。
4. **アタック RMS ベース・ベロシティ再キャリブレーション（オプション）**
   - 分離済みステムの該当ピッチ帯域（基本音＋第2〜3倍音の狭帯域フィルタ）におけるアタック窓 $[t_{\text{onset}}, t_{\text{onset}} + 40\text{ms}]$ RMS を計測し、トラック内のダイナミクス分布を `[20, 120]` に再マッピングする（`Transkun v2` のように高精度ベロシティを直接出力するモデルはデフォルトで元ベロシティを優先保持）。
5. **ビート同期＆適応的クオンタイズ (Adaptive Quantization)**
   - Stage 2 のビートグリッドが有効（フォールバックでない）かつ $\alpha = \text{quantize\_strength} > 0.0$ の場合に適用する：
     - **局所グリッド自動選択 (`quantize_grid="auto"`)**: 1拍または1小節単位で 16 分音符グリッド（4分割/拍）と 3 連符グリッド（3または6分割/拍）に対するオンセット二乗誤差を比較し、スイング/シャッフル区間を壊さないグリッドを自動選択する。
     - **連続クオンタイズ補間**:
       $$t_{\text{quant}} = (1 - \alpha) \cdot t_{\text{raw}} + \alpha \cdot t_{\text{grid}}$$
       最大引き寄せ距離（デフォルト: グリッド間隔の `40%`）を超える装飾音・前打音は過剰吸着を防ぐため保護する。
     - **ピッチベンド・コントロールイベントの同期変換**:
       - ノート内の各 `PitchBendPoint.rel_time_sec` は、クオンタイズ前後のノート持続時間比 $\frac{d_{\text{quant}}}{d_{\text{raw}}}$ で線形スケーリングし、ノート区間外へのはみ出しを防ぐ。
       - `CC64` 等の `ControlEvent` も同一の秒→Tick 写像で Tick 空間へ変換する。
     - **クオンタイズ後の破綻防止ガード（必須）**:
       - オンセットとオフセットが同一グリッド点に吸着してゼロ長・逆転ノートになるのを防ぐため、`offset_tick = max(offset_tick, onset_tick + min_duration_ticks)`（最低 `1/32` 音符相当または `20 Tick`）を強制する。
       - クオンタイズによって再び発生し得る同一ピッチ重複を、Tick 空間で最終トリム（`prev.offset_tick = min(prev.offset_tick, next.onset_tick)`）する。
6. **スケール外ノート診断 / 任意補正**
   - デフォルト `scale_snap: "none"` は非破壊（`report.json` にスケール外ノート比率を記録するのみ）。`"soft"` 指定時のみ、低確信度（`< 0.45`）かつ短時間（`< 80ms`）のスケール外孤立ノートを近接スケール音へ補正または除去する。

---

### Stage 6: MIDI 生成・品質検証・エクスポート (MIDI Assembly & QA)

1. **MIDI ファイル仕様 (Standard MIDI File Format 1)**
   - **解像度 (PPQ)**: `480` ticks/quarter note（設定で `960` 選択可）。
   - **Track 0 (Conductor / Meta Track)**: Track Name、ツールメタタグ、`set_tempo`（可変または固定テンポ列）、`time_signature`、`key_signature`。
   - **既定トラック・GM1 Program・チャンネル割当表**（`config.yaml` で変更可能）:

     | トラック識別子 | 既定 MIDI Ch (1-indexed / 0-indexed) | 既定 GM1 Program (0-indexed) | 音色名 | Pitch Bend 既定動作 |
     | :--- | :--- | :--- | :--- | :--- |
     | `piano` | Ch.1 (`0`) | `0` | Acoustic Grand Piano | 無効（`CC64` ペダル有効） |
     | `bass` | Ch.2 (`1`) | `33` | Electric Bass (finger) | 単音ベンド有効可 |
     | `guitar` | Ch.3 (`2`) | `25`（歪み系設定時は `29`） | Acoustic Guitar (steel) | `monophonic_only` で有効 |
     | `vocals` | Ch.4 (`3`) | `52`（リード設定時は `85`） | Choir Aahs / Lead Voice | 単音ベンド有効 |
     | `other` | Ch.5 (`4`) | `48` | String Ensemble 1 | デフォルト無効（任意で `monophonic_only`） |
     | `drums` | **Ch.10 (`9`) 固定** | `0` (Standard Drum Kit) | Percussion | **常時無効** |

   - **Pitch Bend 競合回避とリセット規約（重要）**:
     - SMF 1.0 の Pitch Bend はチャンネル全体に作用するため、ポリフォニックトラック（`guitar`, `other`）では `poly_bend_policy`（`"monophonic_only"` [デフォルト] / `"dominant_note"` / `"off"`）に従い、デフォルトでは**当該チャンネルの発音中ノート数が `1` の区間のみ**ピッチベンドイベントを送出し、複数音が重なる和音区間ではベンド値を `0`（センター）に固定して和音全体のピッチ崩壊を防止する。
     - トラック先頭で RPN `0, 0`（Pitch Bend Sensitivity: デフォルト `±2` 半音＝`±200` セント、最大ベンド幅が `200` セントを超えるトラックは自動的に `±12` 半音へ拡張）を送出する。
     - ベンドを含むノートが終了する `note_off` Tick（または直後の次ノート `note_on` 直前）において、**必ず Pitch Bend Reset (`value = 0`) を送出**し、後続ノートへのピッチずれ残留を完全に防ぐ。
   - **同一 Tick 内のイベント整列規約（決定論的ソート）**:
     同一 Tick に複数イベントが存在する場合、同音連打の即消音やベンド誤適用を防ぐため、必ず以下の優先順位で出力する：
     `1. Meta Events (Tempo / TimeSig / KeySig)` → `2. Program Change` → `3. RPN / Control Change (CC64 等)` → `4. Note Off` → `5. Pitch Bend (Reset / 初期値)` → `6. Note On`。
   - **パート別分割出力 (`split_tracks: true`)**: 統合 `.mid` に加え、各アクティブトラックに Track 0（テンポ・拍子メタ）を同梱した個別 `.mid` を出力する。
2. **可聴品質確認（Audio Audit）と SoundFont 自動解決**
   - `FluidSynth` が導入されている環境で生成 MIDI を WAV レンダリングし、元音源との A/B 比較 WAV（`stereo_split`: L=元音源 / R=MIDI、または `mix_50_50`）を生成する。
   - **SoundFont (`.sf2`) 解決順序**: `config.output.soundfont_path` → 環境変数 `MUSIC2MIDI_SOUNDFONT` → システム標準パス（`/usr/share/sounds/sf2/FluidR3_GM.sf2` 等、MIT ライセンス）→ `MUSIC2MIDI_MODEL_DIR/soundfonts/` への MIT 互換 SoundFont 自動取得。未導入時はパイプラインを失敗させず警告スキップする。
3. **変換レポート & Web UI ピアノロール出力**
   - `report.json`（音楽構造メタ・トラック統計・処理時間・警告・全使用モデルのライセンス監査結果）、`pianoroll.json`（`PianoRollPayload`）、および任意のピアノロール PNG 画像を出力する。

---

## 4. データモデル・中間表現 (IR) & 出力スキーマ仕様

### 4.1 IR キャッシュキー設計とディレクトリ構造
同一音源に対して異なるプリセット（例: `fast` vs `ultra`）やライセンスポリシーを実行した際のキャッシュ衝突を防ぎつつ、後処理調整時はキャッシュを確実に再利用するため、以下のルールを採用する。

- **上流プランハッシュ (`upstream_hash`)**: Stage 1〜4 の設定値および `ModelRegistry` で解決された実使用モデル ID・バージョンの正規化 JSON から SHA-256 を算出する（**Stage 5 後処理設定・Stage 6 出力設定は含めない**）。
- **ジョブ ID (`job_id`)**: `<audio_sha256[:12]>_<upstream_hash[:12]>`。また `.cache/index.json` に `audio_sha256 -> 最新 job_id` の索引を保持し、`music2midi refine input.wav` のように音声パス指定でも最新キャッシュを即座に解決できるようにする。
- **省容量ステム保存**: Google Drive（無料枠 15 GB）等の容量枯渇を防ぐため、分離ステムはデフォルトで **16-bit 可逆圧縮 `FLAC`** で保存し（非圧縮 float32 WAV 比で約 75% 削減）、`preprocessed.wav` はデフォルトで一時利用後に破棄する。`max_cache_size_gb`（既定 `10.0 GB`）超過時は最終アクセス時刻に基づく LRU で古いジョブを自動整理する。

```text
${MUSIC2MIDI_CACHE_DIR:-~/.cache/music2midi}/jobs/
├── index.json                 # audio_sha256 -> job_id 履歴インデックス
└── <audio_sha256_12>_<upstream_hash_12>/
    ├── manifest.json          # 入力メタ、解決済みモデル一覧、ライセンス監査、上流ハッシュ
    ├── structure.json         # Stage 2 出力 (BeatGrid: beats, downbeats, tempo_map, time_signatures, key)
    ├── stems/                 # Stage 3 出力 (16-bit FLAC 既定、元ピッチ・元時間軸厳密一致)
    │   ├── vocals.flac
    │   ├── piano.flac
    │   ├── bass.flac
    │   ├── guitar.flac
    │   ├── other.flac
    │   └── drums.flac         # (Phase 2 LarsNet 有効時のみ drums/*.flac サブステム追加)
    └── raw_transcription/     # Stage 4 出力 (TrackIR JSON + 連続 F0 配列)
        ├── piano.json
        ├── vocals.json
        ├── vocals_f0.npz
        ├── drums.json
        ├── bass.json
        ├── guitar.json
        └── other.json
```

### 4.2 中間表現・ピアノロール・レポート Pydantic スキーマ

```python
from typing import Literal
from pydantic import BaseModel, Field, model_validator

TrackKind = Literal["piano", "vocals", "drums", "bass", "guitar", "other"]

class PitchBendPoint(BaseModel):
    rel_time_sec: float = Field(ge=0.0)  # ノート onset_sec からの相対秒 (0 <= rel_time_sec <= duration)
    cents: float = Field(ge=-2400.0, le=2400.0)  # ノート基準ピッチからの偏差（セント）

class NoteEvent(BaseModel):
    pitch: int = Field(ge=0, le=127)
    onset_sec: float = Field(ge=0.0)
    offset_sec: float = Field(gt=0.0)
    velocity: int = Field(ge=1, le=127)
    confidence: float = Field(ge=0.0, le=1.0)
    instrument: TrackKind
    gm_program: int = Field(ge=0, le=127)
    is_drum: bool = False
    pitch_bends: list[PitchBendPoint] = Field(default_factory=list)
    source_model: str

    @model_validator(mode="after")
    def _validate_duration(self) -> "NoteEvent":
        if self.offset_sec <= self.onset_sec:
            raise ValueError("offset_sec must be strictly greater than onset_sec")
        return self

class ControlEvent(BaseModel):
    time_sec: float = Field(ge=0.0)
    cc_number: int = Field(ge=0, le=127)  # 例: 64 (Sustain), 11 (Expression)
    value: int = Field(ge=0, le=127)

class TrackIR(BaseModel):
    track_name: TrackKind
    gm_program: int = Field(ge=0, le=127)
    midi_channel: int = Field(ge=0, le=15)
    is_drum: bool = False
    active: bool = True
    stem_rms_db: float
    voiced_ratio: float = Field(ge=0.0, le=1.0)
    source_model: str
    fallback_used: bool = False
    notes: list[NoteEvent] = Field(default_factory=list)
    controls: list[ControlEvent] = Field(default_factory=list)

class TempoSegment(BaseModel):
    time_sec: float = Field(ge=0.0)
    tick: int = Field(ge=0)
    bpm: float = Field(gt=0.0, le=400.0)

class TimeSignatureEvent(BaseModel):
    time_sec: float = Field(ge=0.0)
    tick: int = Field(ge=0)
    numerator: int = Field(ge=1, le=32)
    denominator: Literal[2, 4, 8, 16]

class BeatGrid(BaseModel):
    duration_sec: float = Field(gt=0.0)
    tuning_offset_cents: float
    tuning_shifted: bool
    beat_fallback_used: bool = False
    beats_sec: list[float] = Field(default_factory=list)
    downbeats_sec: list[float] = Field(default_factory=list)
    tempo_map: list[TempoSegment]
    time_signatures: list[TimeSignatureEvent]
    estimated_key: str  # 例: "C major", "A minor"

# --- Web UI 連携用ピアノロール JSON 契約 (PianoRollPayload) ---
class PianoRollNote(BaseModel):
    pitch: int = Field(ge=0, le=127)
    onset_sec: float = Field(ge=0.0)
    offset_sec: float = Field(gt=0.0)
    onset_tick: int = Field(ge=0)
    offset_tick: int = Field(gt=0)
    velocity: int = Field(ge=1, le=127)
    confidence: float = Field(ge=0.0, le=1.0)

class PianoRollTrack(BaseModel):
    name: TrackKind
    midi_channel: int = Field(ge=0, le=15)
    gm_program: int = Field(ge=0, le=127)
    is_drum: bool
    stem_audio_path: str | None = None
    notes: list[PianoRollNote] = Field(default_factory=list)
    controls: list[ControlEvent] = Field(default_factory=list)

class PianoRollPayload(BaseModel):
    schema_version: str = "1.0"
    job_id: str
    ppq: int
    duration_sec: float
    tempo_map: list[TempoSegment]
    time_signatures: list[TimeSignatureEvent]
    bar_lines_sec: list[float]
    tracks: list[PianoRollTrack]

# --- 変換・ライセンス監査レポート契約 (report.json) ---
class ModelLicenseAudit(BaseModel):
    role: str
    requested_model_id: str
    resolved_model_id: str
    fallback_reason: str | None = None
    code_license: str
    weights_license: str
    commercial_safe: bool
    license_notes: str = ""

class TranscriptionReport(BaseModel):
    job_id: str
    preset: str
    license_policy: Literal["commercial_safe", "strict_commercial", "all"]
    duration_sec: float
    median_bpm: float
    estimated_key: str
    tuning_offset_cents: float
    stage_timings_sec: dict[str, float]
    track_note_counts: dict[str, int]
    models_audit: list[ModelLicenseAudit]
    warnings: list[str] = Field(default_factory=list)
```

---

## 5. インターフェース仕様

### 5.1 CLI 仕様 (`music2midi`)

`Typer` + `Rich` を用いたコマンド体系を提供する。コア層は `print()` を一切持たず、CLI 層が `ProgressEvent` を購読してプログレスバーを描画する。

```bash
# 1. 基本変換（デフォルト: preset=balanced, license_policy=commercial_safe）
music2midi transcribe input.wav -o output.mid

# 2. 研究/個人向け最高精度モード（RoFormer カスケード分離 + De-Reverb + 試聴WAV生成）
music2midi transcribe input.flac -o output.mid \
  --preset ultra \
  --license-policy all \
  --quantize 0.6 \
  --tempo-mode piecewise \
  --render-audit

# 3. ソロ楽器モード（分離スキップで高精度直結）
music2midi transcribe piano_solo.wav -o piano.mid --preset solo-piano

# 4. キャッシュを利用した高速再調整（Stage 5-6 のみ再実行・1秒未満）
music2midi refine input.wav -o output_tight.mid \
  --quantize 0.9 \
  --tracks piano,bass,drums

# 5. フォルダ一括バッチ処理（エラー時もスキップ継続可能）
music2midi batch ./audio_dir/ --out-dir ./midi_dir/ --preset balanced --continue-on-error

# 6. モデルライセンス一覧・事前ダウンロード・キャッシュ管理・環境診断
music2midi models list
music2midi models download --preset balanced --license-policy commercial_safe
music2midi cache list
music2midi cache clean --max-gb 5.0
music2midi doctor
```

### 5.2 設定ファイル仕様 (`config.yaml`)

すべてのパラメータは YAML 設定ファイルおよび CLI 引数でオーバーライド可能とする。デフォルト値は商用利用可能なモデルのみで構成される安全設計とする。

```yaml
preset: balanced                  # fast | balanced | ultra | solo-piano | solo-vocal | solo-guitar | solo-bass | solo-drums | solo-other
device: auto                      # auto | cuda | mps | cpu
license_policy: commercial_safe   # commercial_safe (既定) | strict_commercial | all

preprocessing:
  target_sr: 44100
  normalize_lufs: -14.0
  true_peak_limit_db: -1.0
  tuning_correction: auto_shift   # auto_shift (時間長不変シフト) | passthrough
  tuning_threshold_cents: 15.0

structure:
  beat_model: beat_this           # beat_this | librosa
  tempo_mode: piecewise           # constant | piecewise | expressive
  tempo_change_threshold_bpm: 1.5

separation:
  enabled: true
  cascade_vocal_first: false      # ultra プリセット時は true
  stem_model: htdemucs_6s         # htdemucs_6s | htdemucs_ft | htdemucs | bs_roformer_6s (all時)
  drum_sub_separation: false      # Phase 2 LarsNet 導入かつ license_policy=all 時のみ true 可
  de_reverb_stems: []             # ultra & license_policy=all 時は ["vocals", "piano"]
  min_stem_rms_db: -45.0
  min_voiced_ratio: 0.01

transcription:
  tracks: [vocals, piano, bass, drums, guitar, other]
  models:
    piano: transkun_v2
    vocals: basic_pitch_vocal     # Phase 2 all 時は rosvot / some 選択可
    drums: spectral_drum          # Phase 2 all 時は larsnet_onset 選択可
    bass: basic_pitch_bass
    guitar: basic_pitch
    other: basic_pitch
  vocal_pitch_bend: true
  guitar_pitch_bend: true

postprocessing:
  quantize_strength: 0.5          # 0.0 (ノン・クオンタイズ) 〜 1.0 (厳密スナップ)
  quantize_grid: auto             # auto | 16th | 32nd | triplet
  quantize_max_window_ratio: 0.40
  harmonic_suppression: true
  recalibrate_velocity_from_audio: true
  scale_snap: none                # none | soft
  poly_bend_policy: monophonic_only  # monophonic_only | dominant_note | off
  min_note_duration_ms:
    piano: 35
    vocals: 60
    bass: 50
    guitar: 40
    other: 40

output:
  ppq: 480                        # 480 | 960
  split_tracks: false             # true でパート別 MIDI も同時出力
  render_audit_wav: false         # FluidSynth による確認用音声出力
  audit_mix_mode: stereo_split    # stereo_split (L=原曲/R=MIDI) | mix_50_50
  soundfont_path: null            # null 時は自動探索
  export_pianoroll_json: true
  export_pianoroll_png: false

cache:
  enabled: true
  stem_cache_format: flac         # flac (省容量既定) | wav
  keep_preprocessed_wav: false
  max_cache_size_gb: 10.0
```

### 5.3 Python Service API（CLI / Colab / Web UI 共通エントリポイント）

```python
from pathlib import Path
from music2midi import PipelineConfig, PostProcessConfig, TranscriptionService

config = PipelineConfig.from_preset("balanced", license_policy="commercial_safe")
service = TranscriptionService()

result = service.transcribe(
    audio_path=Path("song.wav"),
    output_midi=Path("song.mid"),
    config=config,
    on_progress=lambda ev: print(f"[{ev.stage}] {ev.progress:.0%} {ev.message}"),
)

# IR キャッシュを使い、後処理パラメータのみ変えて 1 秒未満で MIDI 再出力
refined = service.refine(
    job_id_or_audio=result.job_id,
    output_midi=Path("song_tight.mid"),
    postprocess_config=PostProcessConfig(quantize_strength=0.85),
    enabled_tracks=["piano", "bass", "drums"],
)

# Web UI 用ピアノロール JSON ペイロード取得
pianoroll = service.get_pianoroll_payload(result.job_id)
```

### 5.4 ローカル / リモート Web UI（Phase 3 拡張仕様）

Phase 1 で整備した `TranscriptionService` および `PianoRollPayload` にそのまま接続する形で、**FastAPI + フロントエンド** または **Gradio** ベースのインタラクティブ UI を提供する。
- **ドラッグ＆ドロップ変換**、`ProgressEvent` ストリーミング表示、`CancellationToken` による中断ボタン
- **ピアノロール可視化**（トラック別色分け・ズーム・小節線表示）
- **同期オーディオプレイヤー**（元音源 / 分離 FLAC ステム / MIDI レンダリング音声のソロ・ミュート・A/B 切替）
- **リアルタイム後処理スライダー**（`service.refine()` により IR キャッシュから 1 秒未満で MIDI 再生成・ダウンロード）

---

## 6. 非機能要件・実行環境

### 6.1 推奨動作環境と処理時間目標

| 環境区分 | ハードウェア要件 | 対応プリセット | 処理時間目安（3分フルミックス曲） |
| :--- | :--- | :--- | :--- |
| **Google Colab GPU (標準ターゲット)** | **NVIDIA T4 (VRAM 16 GB)** / L4 (24 GB) / A100 (40 GB) | `ultra`, `balanced`, `fast`, `solo-*` | T4: `fast` ≤ 45秒 / `balanced` ≤ 90秒 / `ultra` ≤ 180秒 / `refine` **≤ 1.0秒** |
| **デスクトップ GPU** | NVIDIA RTX 3070 相当以上 (VRAM 8〜12 GB+, CUDA 12.x) | `ultra`, `balanced`, `fast`, `solo-*` | `balanced`: 30〜60秒 / `ultra`: 60〜120秒 |
| **Apple Silicon** | M1 / M2 / M3 / M4 (Unified Memory 16 GB 以上, MPS) | `balanced`, `fast`, `solo-*` (`ultra` 可) | `balanced`: 60〜120秒 |
| **最小 (CPU のみ)** | 4 Core 以上 CPU / RAM 16 GB | `fast`, `solo-*` | 3〜8分 |

### 6.2 VRAM 管理・メモリ最適化戦略
1. **逐次ロード＆明示的アンロード**: 各ステージ／各楽器モデルの推論終了ごとにモデル参照を解放し、`gc.collect()` および `torch.cuda.synchronize()` + `torch.cuda.empty_cache()`（MPS 時は `torch.mps.empty_cache()`）をコンテキストマネージャで強制実行し、ステージ単体ピーク VRAM を **10 GB 以下** に抑える。
2. **混合精度推論 (FP16 / BF16)**: CUDA 環境では分離モデルおよび Transformer 採譜モデルで半精度推論を有効化する（STFT 等の数値不安定レイヤのみ FP32 維持）。
3. **チャンク推論**: 長尺音源（10 分超を含む）はオーバーラップ付きスライディングウィンドウで処理し、VRAM 容量（T4 16GB vs L4/A100 24GB+）に応じてチャンク長とバッチサイズを自動調整する。

### 6.3 外部依存ツール・環境変数・エラーハンドリング
- **外部バイナリ**: `ffmpeg`（圧縮音声デコードに必須）、`fluidsynth`（`--render-audit` 利用時のみ任意）。`music2midi doctor` で存在・バージョン・SoundFont・ONNX ExecutionProvider・TensorFlow 非混入を一括診断する。
- **永続化環境変数**:
  - `MUSIC2MIDI_CACHE_DIR`: IR キャッシュ保存先（既定 `~/.cache/music2midi/jobs`、Colab では `/content/drive/MyDrive/music2midi/cache` 推奨）
  - `MUSIC2MIDI_MODEL_DIR`: モデル重み・SoundFont 保存先（既定 `~/.cache/music2midi/models`）
  - `MUSIC2MIDI_SOUNDFONT`: FluidSynth 用 `.sf2` パス明示指定
- **重み取得とフォールバック**: モデル URL と SHA-256 チェックサムは `configs/models.yaml` で管理し、ミラー URL リストによる 404 耐性を持たせる。個別トラックの採譜失敗時は商用安全フォールバックモデルへ自動縮退し、`report.json` の `warnings` に記録する。

---

## 7. 品質評価・テスト計画

### 7.1 定量評価メトリクス（`mir_eval.transcription` / `mir_eval.beat`）

| 評価項目 | 指標 | 許容誤差 | 目標スコア |
| :--- | :--- | :--- | :--- |
| **ソロピアノ採譜** | Note Onset F1 / Onset-Offset F1 | Onset ±50ms | CI 合成回帰テスト: Onset F1 ≥ 92%<br>MAESTRO テストセット: Onset F1 ≥ 95% / Onset-Offset F1 ≥ 85% |
| **マルチ楽器採譜** | Track-level Onset F1 (Piano/Bass/Drums/Guitar) | Onset ±50ms | 合成フルミックス回帰: Basic Pitch 単体直結比 **+10pt 以上**<br>Slakh2100 サブセット: 平均 Onset F1 ≥ 72% |
| **ボーカル採譜** | Note Onset-Pitch F1 (COnP) | Onset ±50ms, Pitch ±50cent | MIR-ST500 等: COnP F1 ≥ 70% (Phase 1) / ≥ 75% (Phase 2) |
| **ビート / ダウンビート検出** | Beat F1 / Downbeat F1 | ±70ms | Beat F1 ≥ 88% / Downbeat F1 ≥ 78% |
| **後処理・MIDI 仕様整合性** | 自動単体テスト（SMF 再読込・負デルタなし・ゼロ長なし・同音重複なし・Pitch Bend リセット検証） | — | **100% Pass (違反 0 件)** |

### 7.2 テスト構成
1. **ユニットテスト (`pytest`, GPU 不要・カバレッジ 80% 以上)**:
   - 前処理（極短/無音ガード・チャンネル変換・時間長不変チューニング補正）、構造解析（アウフタクト Tick 変換・ビートレスフォールバック・拍子判定）、ライセンスレジストリ解決、内製ドラム DSP 分類（同時打点・Hi-Hat チョーク）、後処理フィルタ、SMF イベント整列と Pitch Bend 競合抑制を検証。
2. **E2E 回帰テスト**:
   - 合成マルチトラック音源＋正解 MIDI に対し、Stage 1〜6 通し実行、`refine` 1秒未満再生成、`CancellationToken` 中断、`PianoRollPayload` スキーマ整合性を検証。
3. **Colab T4 実機・聴感テスト (Audit)**:
   - 実楽曲（ポップス/ロック、ピアノアンサンブル、テンポ揺れ生演奏）に対し `--render-audit` で A/B 比較 WAV を生成し、VRAM ピーク（≤ 10 GB）と聴感品質を確認。

---

## 8. 推奨技術スタックとディレクトリ構成

### 8.1 コアライブラリと依存分離方針
- **パッケージ管理**: `uv` / `pip` (`pyproject.toml`、Colab の既存 PyTorch を壊さず `onnxruntime` と `onnxruntime-gpu` の名前空間衝突を防ぐため extras で `[colab]`, `[gpu]`, `[cpu]`, `[audit]`, `[dev]` を厳密分離)
- **深層学習・推論基盤**: `torch`, `torchaudio`, `onnxruntime-gpu` (GPU/Colab) または `onnxruntime` (CPU専用) ※ **TensorFlow 非依存**
- **音声処理**: `librosa`, `soundfile`, `soxr`, `scipy`, `numpy`, `pyloudnorm`
- **音源分離**: `demucs` (MIT 商用安全標準), `audio-separator[gpu]` / `audio-separator[cpu]` (RoFormer / De-Reverb 用)
- **構造解析**: `beat_this` (Beat This!), `librosa`
- **採譜エンジン**: `transkun` (v2), `basic-pitch` (ONNX バックエンド直接呼出), 内製 `SpectralDrumTranscriber` *(Phase 2 任意プラグイン: `larsnet`, `rosvot`/`some`, `yourmt3`)*
- **MIDI 操作・評価**: `mido`, `pretty_midi`, `mir_eval`, `pyfluidsynth`
- **CLI / スキーマ**: `typer`, `rich`, `pydantic>=2.7`, `pyyaml`

### 8.2 推奨ディレクトリ構成

```text
shiny-octo-guide/
├── pyproject.toml
├── README.md
├── docs/
│   ├── requirements.md           # 要件定義書
│   ├── specification.md          # 本システム仕様書
│   └── implementation_plan.md    # Phase 1 詳細実装計画書
├── configs/
│   ├── models.yaml               # モデルレジストリ定義（ライセンス・URL・ミラー・SHA256）
│   └── presets/
│       ├── fast.yaml
│       ├── balanced.yaml
│       ├── ultra.yaml
│       ├── solo_piano.yaml
│       ├── solo_vocal.yaml
│       ├── solo_guitar.yaml
│       ├── solo_bass.yaml
│       ├── solo_drums.yaml
│       └── solo_other.yaml
├── notebooks/
│   └── colab_quickstart.ipynb    # Google Colab T4 動作確認・試聴ノートブック
├── src/
│   └── music2midi/
│       ├── __init__.py
│       ├── cli.py                # Typer + Rich CLI エントリポイント
│       ├── config.py             # Pydantic 設定・プリセット管理
│       ├── registry.py           # モデルレジストリ & ライセンスポリシー解決器
│       ├── service.py            # Web UI レディ TranscriptionService & CancellationToken
│       ├── pipeline.py           # 6ステージ統括オーケストレータ
│       ├── cache.py              # IR キャッシュ・FLAC ステム保存・LRU 管理
│       ├── exceptions.py         # AudioInputError, LicensePolicyViolationError, JobCancelledError 等
│       ├── schemas/
│       │   ├── ir.py             # NoteEvent, ControlEvent, TrackIR, BeatGrid 等
│       │   ├── events.py         # ProgressEvent, JobSummary, JobArtifacts
│       │   ├── pianoroll.py      # PianoRollPayload (Web UI 連携スキーマ)
│       │   └── report.py         # TranscriptionReport, ModelLicenseAudit
│       ├── stages/
│       │   ├── preprocess.py     # Stage 1: デコード・正規化・時間長不変ピッチ補正
│       │   ├── structure.py      # Stage 2: Beat This!・可変テンポ・アウフタクト Tick 変換・キー推定
│       │   ├── separate.py       # Stage 3: HTDemucs / audio-separator / アクティブステム判定
│       │   ├── transcribe/       # Stage 4: プラガブル採譜アダプタ & チャンク境界結合
│       │   │   ├── base.py       # BaseTranscriber 抽象クラス・チャンク結合・異常時縮退
│       │   │   ├── piano.py      # Transkun v2 アダプタ
│       │   │   ├── vocal.py      # Basic Pitch (ボーカル特化) + pyin F0 (Phase 2: ROSVOT/SOME)
│       │   │   ├── drums.py      # SpectralDrumTranscriber (Phase 2: LarsNet プラグイン)
│       │   │   ├── bass.py       # 低域バンドパス + Basic Pitch + CQT オクターブ補正
│       │   │   └── poly.py       # Basic Pitch ONNX ポリフォニックアダプタ
│       │   ├── postprocess.py    # Stage 5: 倍音抑制・RMS ベロシティ再補正・適応クオンタイズ
│       │   └── export.py         # Stage 6: SMF Format 1 (ベンド競合制御)・FluidSynth・JSON/PNG
│       └── utils/
│           ├── audio.py          # FFmpeg / soxr / LUFS / FLAC I/O ユーティリティ
│           ├── device.py         # CUDA / MPS / CPU 自動選択・gpu_stage_scope VRAM 解放
│           └── midi.py           # GM マッピング・秒↔Tick 変換・同一 Tick イベント整列
├── tests/
│   ├── unit/
│   ├── integration/
│   └── benchmark/                # mir_eval 自動評価スクリプト
└── app/                          # (Phase 3) FastAPI / Gradio Web UI
```

---

## 9. 開発ロードマップ

| フェーズ | 目標バージョン | 主な実装スコープ | 完了条件 |
| :--- | :--- | :--- | :--- |
| **Phase 1: フルミックス対応コア & Web UI レディ基盤** | `v0.1.0` | 6ステージ全パイプライン、ライセンスレジストリ＆商用安全フォールバック（`HTDemucs` + `Beat This!` + `Transkun v2` + `Basic Pitch ONNX` + 内製 `SpectralDrumTranscriber`）、`all` モード向け `audio-separator` カスケード分離、全後処理（倍音抑制・RMS ベロシティ補正・適応クオンタイズ）、省容量 FLAC IR キャッシュ＆1秒未満 `refine`、`TranscriptionService` / `PianoRollPayload`、CLI 全コマンド、Colab T4 Notebook | [要件定義書 セクション6](./requirements.md) の全受け入れ基準（Colab T4 完走、商用安全監査、`refine < 1s`、`pytest`/`ruff`/`mypy` 全通）を達成 |
| **Phase 2: 研究用高精度プラグイン & 音楽解析拡張** | `v0.2.0` | `license_policy="all"` 向け追加プラグイン（`LarsNet` 5-stem ドラム細分化、`ROSVOT` / `SOME` + `RMVPE` / `FCPE` 歌唱採譜、`YourMT3+` マルチ楽器オプション）、深層コード進行認識モデル統合、大規模公開データセット（MAESTRO / Slakh2100 / MIR-ST500）自動ベンチマーク | `all` モードでのドラム・ボーカル F1 スコア向上、プラグイン未導入環境でも Phase 1 コアが無影響で動作すること |
| **Phase 3: インタラクティブ Web UI & エコシステム** | `v0.3.0` | `TranscriptionService` 直結の FastAPI / Gradio Web UI（ピアノロール編集・表示、ステム/MIDI A/B 同期プレイヤー、リアルタイム `refine` スライダー）、MusicXML エクスポート拡張 | コアエンジン無改修でブラウザ操作のみによる変換・試聴・微調整・MIDI 出力が完結すること |

---

## 10. 確定済み設計判断サマリー

初期検討時の設計判断ポイントはすべて確定済みであり（詳細は [要件定義書 セクション1](./requirements.md) 参照）、本仕様書全体に反映されている。

1. **主な対象音源**: フルミックス楽曲を主対象とし、6ステム分離＋楽器特化採譜＋可変テンポ同期を標準装備（`solo-*` プリセットによる単一楽器バイパスも提供）。
2. **想定実行環境**: Google Colab GPU（NVIDIA T4 16GB / L4 / A100）を第一ターゲットとしつつ、ローカル GPU / Apple Silicon / CPU でも動作する逐次 VRAM 解放アーキテクチャを採用。
3. **インターフェース優先順位**: Phase 1（`v0.1.0`）は Python Service API + CLI + Colab Notebook に集中しつつ、Phase 3 Web UI を無改修接続できるイベント・キャンセル・`PianoRollPayload` 契約を最初から実装。
4. **ライセンス制約**: デフォルト `license_policy="commercial_safe"` により商用利用可能なモデルのみで安全に動作し、`--license-policy all` 指定時のみ研究・コミュニティ重みを解禁する。
