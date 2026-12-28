# 高精度 Audio-to-MIDI 変換アプリケーション 仕様書

- **文書バージョン**: 1.0.0
- **対象リポジトリ**: `t-iku/shiny-octo-guide`
- **対象言語 / ランタイム**: Python 3.11+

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
本アプリケーションは、Python を用いて **「音源分離 × 楽器特化型 AI 採譜 × 高精度ビート解析 × 音楽理論的後処理」** を統合した **6ステージ・ハイブリッドパイプライン** を構築し、DAW（Ableton Live, Logic Pro, Cubase 等）でのアレンジ・耳コピ・リミックスにそのまま活用できる実用レベルの高精度マルチトラック MIDI を生成することを目的とする。

#### コア設計原則
1. **Divide & Conquer（分割統治）**: SOTA 音源分離モデルで楽器パートを分離し、各楽器に最適な専用採譜モデルを割り当てる。
2. **中間表現（IR）キャッシュによる高速イテレーション**: 重い深層学習推論の結果（分離ステム、フレーム確率マップ、生ノートイベント、ビートグリッド）を中間表現として保存し、クオンタイズ強度・感度・フィルタ調整時は **再推論なし（1秒未満）** で MIDI を再生成できる構造にする。
3. **プラガブル・アーキテクチャ**: 音源分離・ビート解析・各楽器トランスクリプションを共通インターフェースで抽象化し、今後の新モデルへ容易に差し替え可能にする。
4. **ハードウェア適応性とメモリ安全性**: NVIDIA GPU (CUDA) / Apple Silicon (MPS) / CPU 環境に対応し、ステージ完了ごとに VRAM を明示的に解放する逐次モデルロード戦略を採用する。

---

## 2. 高精度化のための技術戦略とアーキテクチャ

### 2.1 全体処理パイプライン

```mermaid
flowchart TD
    Input["入力音源 (WAV / FLAC / MP3 / M4A)"] --> S1["Stage 1: 前処理・基準ピッチ推定"]
    S1 --> S2["Stage 2: グローバル音楽構造解析\n(Beat This! / キー・コード推定)"]
    S1 --> Branch{"音源タイプ判定"}

    Branch -- "フルミックス" --> S3["Stage 3: 階層型音源分離 & De-Reverb\n(BS-RoFormer / Mel-Band RoFormer / HTDemucs)"]
    Branch -- "ソロ音源 (バイパス)" --> S4_Solo["Stage 4: 指定楽器専用モデルへ直結"]

    S3 --> Vocals["Vocals ステム"]
    S3 --> Piano["Piano ステム"]
    S3 --> Drums["Drums ステム"]
    S3 --> Bass["Bass ステム"]
    S3 --> Guitar["Guitar / Other ステム"]

    Vocals --> M_V["ROSVOT / SOME + RMVPE/FCPE\n(ノート + ピッチベンド)"]
    Piano --> M_P["Transkun / High-Res Piano\n(和音 + ペダルCC64 + ベロシティ)"]
    Drums --> M_D["LarsNet 5-Stem分離 + オンセット検出\n(GM Ch.10 マッピング)"]
    Bass --> M_B["低域特化 Basic Pitch / FCPE\n(モノフォニック最適化)"]
    Guitar --> M_G["Basic Pitch / YourMT3+\n(ポリフォニック + ピッチベンド)"]

    M_V --> IR["中間表現キャッシュ (IR Store)\nNoteEvents / FramePosteriors / BeatGrid"]
    M_P --> IR
    M_D --> IR
    M_B --> IR
    M_G --> IR
    S4_Solo --> IR
    S2 --> IR

    IR --> S5["Stage 5: 音楽的・信号処理的後処理\n倍音抑制 / フィルタ / ベロシティ補正 / 適応クオンタイズ"]
    S5 --> S6["Stage 6: MIDI構築 & 品質検証\nSMF Format 1 + FluidSynth試聴WAV + レポート"]
```

### 2.2 モデル選定マトリクス

各タスクにおいて、2026年時点で Python から安定動作・実用可能なオープンモデルを第一候補（Primary）および軽量/代替候補（Fallback）として定義する。

| 担当領域 | Primary（高精度・推奨） | Fallback / 軽量代替 | 選定理由 |
| :--- | :--- | :--- | :--- |
| **音源分離 (Vocal/Inst)** | **Mel-Band RoFormer** / **BS-RoFormer** (`audio-separator`) | **HTDemucs (`htdemucs_ft`)** | RoFormer 系は帯域分割＋RoPE Transformer により現行最高の分離 SDR を実現 |
| **音源分離 (6ステム)** | **BS-RoFormer-SW (6-stem)** または **カスケード分離** | **HTDemucs (`htdemucs_6s`)** | Vocals / Drums / Bass / Piano / Guitar / Other の6パート分離に対応 |
| **残響除去 (任意)** | **UVR De-Reverb / De-Echo** (`audio-separator`) | 無効（バイパス） | リバーブによるオフセット滲み・和音濁りを軽減 |
| **ビート・拍子解析** | **Beat This!** (`beat-this`, ISMIR 2024) | `librosa.beat` / `madmom` | DBN 後処理不要で可変テンポ・複雑拍子（3/4, 6/8 等）に強い SOTA |
| **ピアノ採譜** | **Transkun** | **ByteDance High-Res Piano** (`piano_transcription_inference`) | オンセット・オフセット・ベロシティ・サステインペダル(CC64)を高精度に同時推定 |
| **ボーカル採譜** | **ROSVOT** + **RMVPE / FCPE** | **SOME** (超高速・CPU可) | 歌唱特有のビブラート・しゃくりを適切にノート境界化し、連続F0からピッチベンドを復元 |
| **ドラム採譜** | **LarsNet (5-stem ドラム細分化)** + オンセット/RMS解析 | **YourMT3+** ドラムトラック | Kick / Snare / Toms / Hi-Hat / Cymbals に分離してから打点と強弱を取るため誤検出が極小 |
| **ベース採譜** | **低域最適化 Basic Pitch** + **FCPE** ハイブリッド | **Basic Pitch** (モノフォニック強制) | 低域周波数分解能の不足とオクターブ飛びを F0 推定との照合で抑制 |
| **ギター / その他** | **Basic Pitch** (ONNX/CoreML対応) | **YourMT3+** (多楽器一括) | ピッチベンド対応かつ軽量で実音源への汎化性能が安定 |
| **フルミックス一括 (高速)** | **YourMT3+** | **Basic Pitch** | 分離を省いて短時間で概略マルチトラック MIDI を得たい場合の高速パス |

> [!NOTE]
> **ライセンス・商用利用に関する設計方針**
> 一部の研究モデル（例: 非商用ライセンスの重みファイル等）と、MIT / Apache-2.0 等の商用利用可能モデル（Basic Pitch, Beat This!, audio-separator 等）を明確に分離管理する。設定オプション `license_policy: "permissive_only"` を指定した場合、商用利用可能なモデルのみで構成されるパイプラインに自動制限する。

---

## 3. 処理パイプライン詳細仕様

### Stage 1: 入力・前処理 (Ingest & Preprocessing)

1. **デコードとリサンプリング**
   - 対応入力形式: `.wav`, `.flac`, `.mp3`, `.m4a`, `.ogg`, `.aac`（`ffmpeg` / `soundfile` / `soxr` を使用）。
   - 内部標準フォーマット: **44.1 kHz / 32-bit float / Stereo**（分離モデル用）および **Mono**（構造解析用）。各採譜モデルが必要とするサンプリングレート（16kHz / 22.05kHz / 44.1kHz）への変換は高品質リサンプラ（`soxr`）で実行する。
2. **信号正規化と無音管理**
   - DC オフセット除去（高域通過フィルタ 20 Hz, 2次 Butterworth）。
   - トゥルーピーク正規化（`-1.0 dBFS`）またはラウドネス正規化（`-14.0 LUFS`）を適用し、モデル入力ダイナミクスを安定化。
   - 先頭・末尾の完全無音区間を検出するが、元音源とのタイムライン同期を保つため**オフセット秒数をメタデータに保持**する（無音カットでズレさせない）。
3. **基準ピッチ（チューニング）推定と補正**
   - CQT スペクトログラムから基準ピッチ A4 の偏差 $\Delta c \in [-50, +50]$ セントを推定（`librosa.estimate_tuning` ベース、ボーカル・ドラムを除いた調性成分を優先参照）。
   - $|\Delta c| > 15$ セントの場合、以下のいずれかを自動適用（設定可能）：
     - `auto_shift`（推奨）: 採譜入力音声のみ $-\Delta c$ セント補正して 440Hz 基準で推論し、メタデータに元のチューニング偏差を記録。
     - `passthrough`: 補正せずそのまま推論。

---

### Stage 2: グローバル音楽構造解析 (Global Musical Analysis)

1. **ビート・ダウンビート・可変テンポマップ抽出**
   - **Beat This!** を用いて全拍時刻 $B = \{b_1, b_2, \dots, b_N\}$ とダウンビート（小節頭）時刻 $D \subset B$ を検出する。
   - **拍子推定**: 連続するダウンビート間の拍数分布から最頻拍子（4/4, 3/4, 6/8 等）およびセクションごとの変拍子を推定。
   - **可変テンポマップ生成**:
     - 局所テンポ $\text{BPM}_i = \frac{60}{b_{i+1} - b_i}$ を算出。
     - 生演奏の微小なジッターでテンポイベントが過剰になるのを防ぐため、設定モードに応じて平滑化を行う：
       - `constant`: 曲全体の代表 BPM（中央値）を単一テンポとして設定（打ち込み楽曲向け）。
       - `piecewise`（デフォルト）: 小節単位の移動平均＋変化点検出（閾値 $\pm 1.5$ BPM 以上でテンポチェンジ挿入）。
       - `expressive`: 拍単位の厳密なテンポマップを保持（クラシック・ルバート演奏向け）。
2. **キー（調）およびコード進行推定**
   - Harmonic-Percussive Source Separation (HPSS) で抽出した調性成分（または分離後の Piano + Bass + Guitar 合成）の CQT クロマグラムから、Krumhansl-Schmuckler 法＋テンプレート相関によりグローバルキーおよび区間別コード進行を推定。
   - MIDI の `key_signature` メタイベント出力、および Stage 5 の低確信度ノイズ判定に利用する。

---

### Stage 3: 階層型音源分離 & 残響除去 (Hierarchical Stem Separation)

実行プリセットに応じて、分離戦略を切り替える。

| モード | 分離パイプライン | 特徴・トレードオフ |
| :--- | :--- | :--- |
| **`ultra` (最高精度・2段階カスケード)** | 1. **Mel-Band RoFormer** で `Vocals` / `Instrumental` に高精度分離<br>2. `Instrumental` を **BS-RoFormer-SW (6-stem)** または **HTDemucs 6s** で `Drums / Bass / Piano / Guitar / Other` へ分離<br>3. `Drums` を **LarsNet** で 5 パーツ（Kick/Snare/Toms/HH/Cymbals）へ細分化<br>4. 必要に応じ `Vocals` / `Piano` へ **De-Reverb** 適用 | ボーカル被りとドラム細部の精度が最大化される。GPU 推奨（処理時間: 3分曲で約 1〜2 分） |
| **`balanced` (標準推奨)** | 1. **BS-RoFormer-SW (6-stem)**（または **HTDemucs 6s**）で一括 6 ステム分離<br>2. `Drums` に **LarsNet** 適用 | 精度と処理速度のバランスが最良 |
| **`fast` (高速)** | 1. **HTDemucs 4s**（Vocals/Drums/Bass/Other）のみ、または分離なし（YourMT3+ 直結） | CPU 環境や大量バッチ処理向け |
| **`solo` (単一楽器)** | **音源分離をスキップ**（De-Reverb のみ任意適用） | ソロ音源に分離をかけると逆にアーティファクトが乗るため必須のモード |

#### アクティブステム自動判定（空トラック除外）
分離後の各ステムに対し、RMS エネルギーおよびピークレベルを計測し、曲全体に対するエネルギー比率が閾値（例: `-45 dBFS` 未満かつ有音区間 1% 未満）のステムは「該当楽器なし」と判定して後段の採譜をスキップする（無音ノイズからの誤ノート生成を完全に防止）。

---

### Stage 4: パート別特化型トランスクリプション (Instrument-Specialized Transcription)

各ステムの音響特性に合わせて推論アルゴリズムとパラメータを最適化する。

#### 4.1 Piano（ピアノ）
- **モデル**: **Transkun**（第一候補）/ ByteDance High-Res Piano（代替）
- **抽出対象**:
  - ノートイベント（Pitch: A0[21]〜C8[108], Onset, Offset, Velocity）
  - サステインペダル（CC64: 0〜127）およびソフトペダル（CC67, 対応モデル時）
- **精度向上策**: 長尺音源はオーバーラップ付きスライディングウィンドウ（例: 窓長 20 秒、オーバーラップ 4 秒）で推論し、境界部分のノート分断を結合処理する。

#### 4.2 Vocals（ボーカル）
- **モデル**: **ROSVOT**（第一候補）/ **SOME**（高速代替）
- **ピッチベンド補完**: **RMVPE** または **FCPE** を用いて 10 ms 間隔の連続基本周波数 $F_0(t)$ を別途抽出。
- **処理フロー**:
  1. ROSVOT / SOME によりビブラートやしゃくりを吸収した「音符単位の MIDI ノート（Pitch, Onset, Offset）」を決定。
  2. 各ノート区間内で $F_0(t)$ とノート基準ピッチの差分（セント）を算出し、設定が有効な場合のみ **Pitch Bend イベント**（ベンドレンジ ±2 半音または ±12 半音）として付加。
  3. 発声エネルギー包絡線（RMS）からノートのベロシティおよび任意で CC11（Expression）を生成。

#### 4.3 Drums（ドラム）
- **方式 A（推奨: 細分化分離＋オンセット解析）**:
  1. Stage 3 の **LarsNet** により `Kick`, `Snare`, `Toms`, `Hi-Hat`, `Cymbals` の 5 ステムを取得。
  2. 各パーツに対して帯域特化型のオンセット強度関数（Spectral Flux / SuperFlux）と適応的ピークピッキングを実行し、打点時刻をミリ秒単位で特定。
  3. **サブクラス細分化**:
     - `Hi-Hat`: 打点後の減衰時間（Decay Time）と高域エネルギー持続比により **Closed Hi-Hat (42)** と **Open Hi-Hat (46)** を分類。
     - `Toms`: アタック直後の基本周波数ピークにより **High Tom (48) / Mid Tom (45) / Low Tom (41)** へ分類。
     - `Cymbals`: アタックの鋭さと減衰長・スペクトル重心により **Crash (49)** と **Ride (51)** を分類。
  4. **ベロシティ推定**: 各打点から $[t_{\text{onset}} - 5\text{ms}, t_{\text{onset}} + 35\text{ms}]$ のピーク RMS を対数圧縮し、ダイナミックレンジ `[30, 127]` にマッピング。
- **方式 B（代替 / アンサンブル補助）**: **YourMT3+** のドラム出力を利用、または方式 A の打点候補とクロスチェックして偽陽性を低減。

#### 4.4 Bass（ベース）
- **前処理**: 30 Hz〜600 Hz のバンドパスフィルタで高域ブリード（分離漏れ）を遮断。
- **採譜**: **Basic Pitch**（低域ノート範囲 E1[28]〜G4[67] 制限）＋ **FCPE / RMVPE** による F0 クロスチェック。
- **オクターブ誤認識補正**: ベースは第2倍音（1オクターブ上）が基本音より強く出ることがあるため、候補ノートに対して 1 オクターブ下（$f_0 / 2$）の CQT エネルギー比を検査し、基本音が存在する場合は 1 オクターブ下へ補正する。
- **モノフォニック化**: ベースラインの重複（オーバーラップ）を解消し、後発ノートのオンセットで先行ノートを自動トリム（スラップ等の和音モード選択時を除く）。

#### 4.5 Guitar / Other（ギター・シンセ・ストリングス等）
- **モデル**: **Basic Pitch**（ポリフォニック＋ピッチベンド対応）または **YourMT3+**（`Other` 内に複数楽器が混在する場合、GM 楽器種別ごとに自動トラック分割可能）。
- **ギター特化オプション**:
  - 音域制限: E2[40]〜E6[88]。
  - 歪みギター対策: 過大な高次倍音による偽ノートを抑えるため、オンセット閾値をやや高め（例: `0.55`）に設定し、Stage 5 の倍音抑制フィルタを強めに適用。

---

### Stage 5: 音楽的・信号処理的後処理 (Musical Post-Processing)

本ステージは **中間表現（IR）** を入力として純粋に CPU 上で高速（< 0.5 秒）に動作し、MIDI の音楽的品質を決定づける。

1. **物理音域クランプ & 最小長フィルタ**
   - 楽器ごとの妥当音域外のノートを除去。
   - 楽器別の最小持続時間未満のスパイクノイズを除去（例: Piano 35ms, Vocals 60ms, Bass 50ms, Guitar 40ms, Drums は固定長 50ms 化）。
2. **倍音ゴーストノート抑制 (Harmonic Ghost Suppression)**
   - 同一トラック内で時刻差 $|\Delta t_{\text{onset}}| \le 30\text{ms}$ 以内に存在するノートペア $(n_{\text{low}}, n_{\text{high}})$ について、ピッチ差が倍音関係（`+12` オクターブ、`+19` 12度、`+24` 2オクターブ）であり、かつ上位ノートの信頼度またはエネルギー比が閾値未満（例: `conf_high < 0.65` かつ `vel_high / vel_low < 0.45`）の場合、倍音由来の誤検出として削除する。
   - ※ ピアノの意図的なオクターブ奏法を消さないよう、ピアノトラックでは保守的な閾値（または無効）をデフォルトとする。
3. **同音フラグメント結合 & 重複解消**
   - 同一ピッチでギャップが極小（例: `< 25ms`）かつ後続ノートのオンセット確信度が低い場合、1つの持続音として結合。
   - 同一ピッチの重複ノートを正規化（先行ノートのオフセットを後発ノートのオンセット直前にトリム）。
4. **アタック RMS ベース・ベロシティ再キャリブレーション（オプション）**
   - Basic Pitch 等のベロシティ推定が平坦になりやすいトラックに対し、分離済みステムの該当帯域（対象ピッチの基本音＋第2〜3倍音の狭帯域フィルタ）のアタック窓 RMS を計測し、トラック全体のダイナミクス分布を自然な MIDI ベロシティ `[20, 120]` に再マッピングする。
5. **ビート同期＆適応的クオンタイズ (Adaptive Quantization)**
   - Stage 2 のビートグリッドに基づき、各ノートのオンセットおよびオフセットを小節・拍（Tick）空間へ変換。
   - **グリッド自動判定**: 局所的な 16 分音符グリッド vs 3 連符（12 分音符）グリッドへの誤差を比較し、誤差の小さい細分化を選択（スイングやシャッフルを壊さない）。
   - **クオンタイズ強度 $\alpha \in [0.0, 1.0]$**:
     $$t_{\text{quant}} = (1 - \alpha) \cdot t_{\text{raw}} + \alpha \cdot t_{\text{grid}}$$
     - $\alpha = 0.0$: 完全ノン・クオンタイズ（人間味・グルーヴ維持、テンポマップのみ付与）
     - $\alpha = 0.5 \sim 0.7$: 適度な補正（推奨デフォルト）
     - $\alpha = 1.0$: 譜面作成向け厳密グリッドスナップ
   - **最大引き寄せ距離（Window）**: グリッドから一定距離以上の装飾音・前打音は無理に吸着させないガードを設ける。
6. **スケール外ノート診断 / 任意補正**
   - デフォルトは **非破壊（レポートに警告記録のみ）**。
   - ユーザーが `scale_snap: "soft"` を指定した場合のみ、低確信度（`< 0.45`）かつ短時間（`< 80ms`）のスケール外ノイズを近接スケール音へ補正または削除する。

---

### Stage 6: MIDI 生成・品質検証・エクスポート (MIDI Assembly & QA)

1. **MIDI ファイル仕様 (Standard MIDI File Format 1)**
   - **解像度 (PPQ)**: `480` ticks/quarter note（設定で `960` も選択可）。
   - **Track 0 (Conductor / Meta Track)**:
     - Track Name, Copyright/Tool Tag
     - `set_tempo`（Stage 2 の可変または固定テンポマップ）
     - `time_signature`（検出拍子）
     - `key_signature`（検出キー）
   - **Track 1..N (Instrument Tracks)**:
     - General MIDI (GM1) 準拠の Program Change とトラック名を設定。
     - チャンネル割当: Ch.1〜9, 11〜16 を音高楽器へ自動割当、**Ch.10 (0-indexed: 9) は Drums 専用固定**。
     - 含めるコントロール情報: Sustain Pedal (`CC64`), Pitch Bend（ボーカル・ギター等、ベンドレンジ RPN `±2` 半音を先頭に送信）, Expression (`CC11`, 任意)。
   - **個別トラック MIDI 出力オプション**: 統合マルチトラック `.mid` に加え、DAW へのドラッグ＆ドロップを容易にするパート別 `.mid` の一括出力にも対応。
2. **可聴品質確認（Audio Audit）機能**
   - `FluidSynth` + 汎用 SoundFont（例: FluidR3_GM / GeneralUser GS）を用いて、生成した MIDI を自動で WAV レンダリング可能とする。
   - **A/B 比較ミックス生成**: 左チャンネル＝元音源、右チャンネル＝MIDI レンダリング音源（または 50/50 ミックス）を自動書き出しし、聴感によるズレ・誤音チェックを即座に行えるようにする。
3. **変換レポート & ビジュアル出力**
   - `report.json`: 推定 BPM、拍子、キー、チューニング偏差（セント）、各トラックのノート数・音域・平均信頼度・各ステージ所要時間を出力。
   - ピアノロール PNG 画像（オプション）を出力し、CLI 実行結果を一目で確認可能にする。

---

## 4. データモデル・中間表現 (IR) 仕様

再推論を省いて高速に後処理パラメータを調整するため、ワークスペース内のジョブディレクトリに以下の中間表現（IR）を永続化する。

```text
.cache/jobs/<audio_sha256>/
├── manifest.json          # 入力メタデータ、使用モデル、設定ハッシュ
├── preprocessed.wav       # Stage 1 出力（任意保持）
├── structure.json         # Stage 2 出力（beats, downbeats, tempo_map, key, chords, tuning_cents）
├── stems/                 # Stage 3 出力（分離済みステム WAV）
│   ├── vocals.wav
│   ├── piano.wav
│   ├── bass.wav
│   ├── guitar.wav
│   ├── other.wav
│   └── drums/
│       ├── kick.wav
│       ├── snare.wav
│       ├── toms.wav
│       ├── hihat.wav
│       └── cymbals.wav
└── raw_transcription/     # Stage 4 出力（後処理前の生ノート・連続曲線）
    ├── piano.json
    ├── vocals.json
    ├── vocals_f0.npz      # 時系列 F0 配列（ピッチベンド再生成用）
    ├── drums.json
    ├── bass.json
    └── guitar.json
```

### 中間表現 `NoteEvent` データ構造（Pydantic モデル）

```python
from pydantic import BaseModel, Field

class PitchBendPoint(BaseModel):
    time_sec: float          # ノート開始からの相対秒 or 絶対秒
    cents: float             # 基準ピッチからの偏差（セント）

class NoteEvent(BaseModel):
    pitch: int = Field(ge=0, le=127)
    onset_sec: float = Field(ge=0.0)
    offset_sec: float = Field(ge=0.0)
    velocity: int = Field(ge=1, le=127)
    confidence: float = Field(ge=0.0, le=1.0)
    instrument: str          # "piano", "vocals", "drums", "bass", "guitar", "other"
    gm_program: int = Field(ge=0, le=127)
    is_drum: bool = False
    pitch_bends: list[PitchBendPoint] = []
    source_model: str        # 生成元モデル識別子（例: "transkun_v2"）

class ControlEvent(BaseModel):
    time_sec: float = Field(ge=0.0)
    cc_number: int = Field(ge=0, le=127)  # 例: 64 (Sustain), 11 (Expression)
    value: int = Field(ge=0, le=127)
```

---

## 5. インターフェース仕様

### 5.1 CLI 仕様 (`music2midi`)

`Typer` + `Rich` を用いた直感的なコマンド体系を提供する。

```bash
# 1. 基本変換（標準バランスモード）
music2midi transcribe input.wav -o output.mid

# 2. 最高精度モード（カスケード分離 + 全専用モデル + 試聴WAV生成）
music2midi transcribe input.flac -o output.mid \
  --preset ultra \
  --quantize 0.6 \
  --tempo-mode piecewise \
  --render-audit

# 3. ソロ楽器モード（分離スキップで高精度）
music2midi transcribe piano_solo.wav -o piano.mid --preset solo-piano

# 4. キャッシュを利用した高速再調整（Stage 5-6 のみ再実行・1秒未満）
music2midi refine input.wav -o output_tight.mid \
  --quantize 0.9 \
  --harmonic-suppress 0.8 \
  --min-note-ms 45 \
  --tracks piano,bass,drums

# 5. フォルダ一括バッチ処理
music2midi batch ./audio_dir/ --out-dir ./midi_dir/ --preset balanced

# 6. モデルの事前ダウンロード・環境診断（GPU/VRAM/FFmpeg/FluidSynth確認）
music2midi doctor
music2midi models download --preset ultra
```

### 5.2 設定ファイル仕様 (`config.yaml`)

すべてのパラメータは YAML 設定ファイルおよび CLI 引数でオーバーライド可能とする。

```yaml
preset: balanced  # fast | balanced | ultra | solo-piano | solo-vocal | solo-guitar
device: auto      # auto | cuda | mps | cpu
license_policy: all  # all | permissive_only

preprocessing:
  target_sr: 44100
  normalize_lufs: -14.0
  tuning_correction: auto_shift  # auto_shift | passthrough
  tuning_threshold_cents: 15.0

structure:
  beat_model: beat_this
  tempo_mode: piecewise          # constant | piecewise | expressive
  tempo_change_threshold_bpm: 1.5

separation:
  enabled: true
  cascade_vocal_first: false     # ultra プリセット時は true
  stem_model: bs_roformer_6s     # bs_roformer_6s | htdemucs_6s | htdemucs_ft
  drum_sub_separation: true      # LarsNet による 5 パーツ分離
  de_reverb_stems: []            # ultra 時は ["vocals", "piano"]
  min_stem_rms_db: -45.0

transcription:
  tracks: [vocals, piano, bass, drums, guitar, other]
  models:
    piano: transkun
    vocals: rosvot
    drums: larsnet_onset
    bass: basic_pitch_bass
    guitar: basic_pitch
    other: basic_pitch
  vocal_pitch_bend: true
  guitar_pitch_bend: true

postprocessing:
  quantize_strength: 0.5         # 0.0 (生演奏) 〜 1.0 (厳密スナップ)
  quantize_grid: auto            # auto | 16th | 32nd | triplet
  harmonic_suppression: true
  recalibrate_velocity_from_audio: true
  scale_snap: none               # none | soft
  min_note_duration_ms:
    piano: 35
    vocals: 60
    bass: 50
    guitar: 40

output:
  ppq: 480
  split_tracks: false            # true でパート別 MIDI も併せて出力
  render_audit_wav: false        # FluidSynth による確認用音声出力
  export_pianoroll_png: false
  keep_cache: true
```

### 5.3 Python Library API

```python
from music2midi import Pipeline, PipelineConfig

config = PipelineConfig.from_preset("ultra")
config.postprocessing.quantize_strength = 0.7

pipeline = Pipeline(config)
result = pipeline.transcribe("song.wav", output_midi="song.mid")

print(f"Estimated BPM: {result.report.median_bpm:.1f}, Key: {result.report.key}")
print(f"Tracks: {[t.name for t in result.tracks]}")

# キャッシュを使い、パラメータのみ変えて即座に MIDI 再出力
pipeline.refine(
    job_id=result.job_id,
    output_midi="song_unquantized.mid",
    quantize_strength=0.0,
)
```

### 5.4 ローカル Web UI（Phase 3 拡張仕様）

Phase 1–2 でコアエンジンと CLI を完成させた後、ローカルで起動するインタラクティブ UI（**FastAPI + フロントエンド** または **Gradio**）を提供する。
- **ドラッグ＆ドロップ変換**およびステージ別進捗バー表示
- **ピアノロール可視化**（トラック別色分け・ズーム・小節線表示）
- **同期オーディオプレイヤー**（元音源 / 分離ステム / MIDI レンダリング音声のソロ・ミュート・A/B 切替）
- **リアルタイム後処理スライダー**（クオンタイズ強度、感度、倍音除去、トラック有効/無効を変更し、IR キャッシュから即座に MIDI 更新・ダウンロード）

---

## 6. 非機能要件・実行環境

### 6.1 推奨動作環境

| 環境レベル | ハードウェア要件 | 対応プリセット | 処理時間目安（3分曲） |
| :--- | :--- | :--- | :--- |
| **推奨 (GPU)** | NVIDIA GPU (VRAM 8 GB 以上, CUDA 12.x) / RAM 16 GB | `ultra`, `balanced`, `fast`, `solo-*` | `balanced`: 30〜60秒 / `ultra`: 1〜2分 |
| **Apple Silicon** | M1 / M2 / M3 / M4 (Unified Memory 16 GB 以上, MPS) | `balanced`, `fast`, `solo-*` (`ultra` 可) | `balanced`: 1〜2分 |
| **最小 (CPU のみ)** | 4 Core 以上 CPU / RAM 16 GB | `fast`, `solo-piano` (軽量), `solo-vocal` (SOME) | 3〜8分 |

### 6.2 VRAM 管理・メモリ最適化戦略
複数モデルを同時に GPU メモリへ常駐させると OOM（Out Of Memory）が発生するため、以下のライフサイクル管理を厳守する。
1. **逐次ロード＆明示的アンロード**: 各ステージ／各楽器モデルの推論終了ごとにモデルオブジェクトを解放し、`gc.collect()` および `torch.cuda.empty_cache()`（MPS 時は `torch.mps.empty_cache()`）を実行する。
2. **混合精度推論 (FP16 / BF16)**: CUDA 環境では分離モデルおよび Transformer 採譜モデルで半精度推論を有効化し、VRAM 使用量と推論時間を約 40〜50% 削減する。
3. **チャンク推論**: 10 分以上の長尺音源はオーバーラップ付きチャンク分割（例: 60 秒単位）で処理し、ピークメモリを一定以下に抑える。

### 6.3 外部依存ツールとエラーハンドリング
- 外部バイナリ: `ffmpeg`（必須: 音声デコード）、`fluidsynth`（任意: 試聴用レンダリング）。起動時および `music2midi doctor` で存在とバージョンを検証する。
- モデル重みは初回実行時に自動ダウンロード（Hugging Face Hub / 公式リリース）し、SHA256 チェックサム検証とローカルキャッシュ（`~/.cache/music2midi/models/`）を行う。
- 一部トラックの採譜モデルが失敗した場合でもパイプライン全体をクラッシュさせず、フォールバックモデル（例: Basic Pitch）へ自動切替し、`report.json` に警告を記録する。

---

## 7. 品質評価・テスト計画

精度の客観的評価と継続的改善のため、`mir_eval` を用いた自動ベンチマークスイートをリポジトリに組み込む。

### 7.1 定量評価メトリクス（`mir_eval.transcription` / `mir_eval.beat`）

| 評価項目 | 指標 | 許容誤差 | 目標スコア（初期マイルストーン） |
| :--- | :--- | :--- | :--- |
| **ソロピアノ採譜** (MAESTRO テストセット) | Note Onset F1 / Onset-Offset-Velocity F1 | Onset ±50ms | Onset F1 ≥ 95% / Onset-Offset F1 ≥ 85% |
| **マルチ楽器採譜** (Slakh2100 サブセット) | Track-level Onset F1 (Piano/Bass/Drums/Guitar) | Onset ±50ms | 平均 Onset F1 ≥ 72% 以上（単体汎用モデル比 +10pt 以上） |
| **ボーカル採譜** (MIR-ST500 等) | Note Onset-Pitch F1 (COnP) | Onset ±50ms, Pitch ±50cent | COnP F1 ≥ 75% |
| **ビート / ダウンビート検出** | Beat F1 / Downbeat F1 | ±70ms | Beat F1 ≥ 88% / Downbeat F1 ≥ 78% |
| **後処理・MIDI 整合性** | 自動単体テスト（SMF パース・重複なし・範囲検証） | — | 100% Pass |

### 7.2 テスト構成
1. **ユニットテスト (`pytest`)**:
   - 前処理（正規化・チューニング推定）、IR シリアライズ、後処理フィルタ（倍音除去・クオンタイズ・オクターブ補正・モノフォニック化）、SMF 出力の妥当性検証（合成正弦波・既知 MIDI レンダリング音源を使用）。
2. **E2E 回帰テスト**:
   - 短い基準テスト音源（5〜10 秒の合成マルチトラック WAV＋正解 MIDI）に対し、パイプライン全体を実行して Note F1 がベースラインを下回らないことを検証。
3. **聴感テスト (Audit)**:
   - 実楽曲（ポップス、ロック、ジャズ、クラシックピアノ、ボーカル曲）に対し `--render-audit` で A/B 比較 WAV を生成し、ズレ・ゴーストノート・ダイナミクスを評価。

---

## 8. 推奨技術スタックとディレクトリ構成

### 8.1 コアライブラリ
- **パッケージ管理**: `uv` (`pyproject.toml` + `uv.lock`, optional extras で `[gpu]`, `[ui]`, `[dev]` を分離)
- **深層学習基盤**: `torch`, `torchaudio`, `onnxruntime` / `onnxruntime-gpu`
- **音声処理**: `librosa`, `soundfile`, `soxr`, `scipy`, `numpy`, `pyloudnorm`
- **音源分離**: `audio-separator`（BS-RoFormer / Mel-Band RoFormer / HTDemucs / De-Reverb）, `larsnet`（ドラム細分化）
- **構造解析**: `beat-this`（ビート・ダウンビート）
- **採譜エンジン**: `transkun`, `basic-pitch`, `rosvot` / `some`（ラッパーモジュール経由）, `yourmt3`（任意プラグイン）
- **MIDI 操作・評価**: `pretty_midi`, `mido`, `symusic`, `mir_eval`, `pyfluidsynth`
- **CLI / スキーマ**: `typer`, `rich`, `pydantic`, `pyyaml`

### 8.2 推奨ディレクトリ構成

```text
shiny-octo-guide/
├── pyproject.toml
├── README.md
├── docs/
│   └── specification.md          # 本仕様書
├── configs/
│   └── presets/
│       ├── fast.yaml
│       ├── balanced.yaml
│       ├── ultra.yaml
│       ├── solo_piano.yaml
│       └── solo_vocal.yaml
├── src/
│   └── music2midi/
│       ├── __init__.py
│       ├── cli.py                # Typer CLI エントリポイント
│       ├── config.py             # Pydantic 設定・プリセット管理
│       ├── pipeline.py           # 6ステージ統括オーケストレータ
│       ├── cache.py              # IR キャッシュ・ジョブ管理
│       ├── schemas/
│       │   ├── ir.py             # NoteEvent, BeatGrid, TrackIR 等
│       │   └── report.py         # 変換レポート・診断結果
│       ├── stages/
│       │   ├── preprocess.py     # Stage 1: デコード・正規化・チューニング推定
│       │   ├── structure.py      # Stage 2: Beat This!・テンポマップ・キー推定
│       │   ├── separate.py       # Stage 3: RoFormer/Demucs/LarsNet/De-Reverb
│       │   ├── transcribe/       # Stage 4: プラガブル採譜アダプタ群
│       │   │   ├── base.py       # BaseTranscriber 抽象クラス
│       │   │   ├── piano.py      # Transkun / ByteDance アダプタ
│       │   │   ├── vocal.py      # ROSVOT / SOME + F0 ピッチベンド
│       │   │   ├── drums.py      # LarsNet + オンセット/サブクラス分類
│       │   │   ├── bass.py       # 低域最適化 + オクターブ補正
│       │   │   ├── poly.py       # Basic Pitch アダプタ
│       │   │   └── multi.py      # YourMT3+ アダプタ
│       │   ├── postprocess.py    # Stage 5: 倍音抑制・ベロシティ補正・適応クオンタイズ
│       │   └── export.py         # Stage 6: SMF 生成・FluidSynth レンダリング・可視化
│       └── utils/
│           ├── audio.py          # FFmpeg / soxr / RMS ユーティリティ
│           ├── device.py         # CUDA / MPS / CPU 自動選択・VRAM 解放
│           └── midi.py           # GM マッピング・Tick 変換ユーティリティ
├── tests/
│   ├── unit/
│   ├── integration/
│   └── benchmark/                # mir_eval 自動評価スクリプト
└── app/                          # (Phase 3) ローカル Web UI
```

---

## 9. 開発ロードマップ

| フェーズ | マイルストーン | 主な実装内容 | 完了条件 |
| :--- | :--- | :--- | :--- |
| **Phase 1: MVP コア** | 最小構成でのエンドツーエンド動作 | プロジェクト雛形、Stage 1（前処理）、Stage 2（Beat This! テンポマップ）、Stage 3（`audio-separator` 6ステム）、Stage 4（Basic Pitch + Piano[Transkun]）、Stage 5（基本フィルタ＆クオンタイズ）、Stage 6（SMF 出力）、CLI `transcribe` / `doctor` | 任意の WAV/MP3 からテンポ同期済みマルチトラック MIDI が生成でき、ユニットテストが全通すること |
| **Phase 2: 高精度化エンジン** | パート別特化＆IRキャッシュ完成 | カスケード分離（Mel-Band RoFormer + 6ステム + De-Reverb）、ドラム特化（LarsNet 5-stem＋オンセット/サブクラス分類）、ボーカル特化（ROSVOT/SOME + ピッチベンド）、ベース特化（オクターブ補正）、倍音抑制＆RMSベロシティ再計算、IR キャッシュ＆`refine` コマンド、`mir_eval` ベンチマーク | `ultra` プリセットで Phase 1 対比の定量スコア・聴感品質が有意に向上し、`refine` が 1 秒未満で動作すること |
| **Phase 3: UI & エコシステム** | 実用アプリ化 | ローカル Web UI（ピアノロール表示、ステム/MIDI A/B 同期試聴、リアルタイム後処理調整）、バッチ処理最適化、プリセット拡充、ドキュメント整備 | ブラウザ操作のみで変換・試聴・微調整・MIDI ダウンロードが完結すること |

---

## 10. 実装着手前に確認したい事項（設計判断ポイント）

本仕様書をベースに実装を進めるにあたり、以下の要件を確定させると最適な初期構成を選定できます。

1. **主な対象音源**:
   - バンド・ポップス等のフルミックス楽曲がメインか、ピアノソロやボーカル曲など特定ジャンルが中心か？
2. **想定実行環境**:
   - NVIDIA GPU（CUDA）環境を前提にできるか、Apple Silicon（Mac）や CPU のみでの動作を重視するか？
3. **インターフェースの優先順位**:
   - まずは CLI + Python ライブラリとして完成させるか、最初から Web UI（Gradio / ローカルブラウザ画面）付きで構築するか？
4. **ライセンス制約**:
   - 個人利用・研究用途（全モデル解禁）か、商用利用を前提（MIT / Apache-2.0 等の許容ライセンスモデルのみに限定）とするか？
