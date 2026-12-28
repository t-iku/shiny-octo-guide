# 高精度 Audio-to-MIDI 変換アプリケーション 要件定義書

- **文書バージョン**: 1.1.0
- **対象リポジトリ**: `t-iku/shiny-octo-guide`
- **関連文書**: [システム仕様書](./specification.md) / [Phase 1 実装計画書](./implementation_plan.md)

---

## 1. プロジェクト前提と確定方針

本プロジェクトは、フルミックス楽曲から実用レベルの高精度マルチトラック MIDI を自動生成する Python アプリケーション（パッケージ名仮称: `music2midi`）を構築する。以下の4点を確定前提とする。

| 項目 | 確定方針 | 設計への反映ポイント |
| :--- | :--- | :--- |
| **1. 主な対象音源** | **フルミックス楽曲**（バンド・ポップス・ロック・打ち込み等） | 6ステム音源分離を標準装備し、楽器特化型採譜＋可変テンポ同期を前提設計とする（ソロ音源バイパスも維持） |
| **2. 想定実行環境** | **Google Colab 等のクラウド GPU 環境**（T4 16GB / L4 24GB / A100 40GB） | 16GB VRAM での OOM 回避（逐次アンロード）、Google Drive へのモデル/IR キャッシュ永続化、TensorFlow 非依存のクリーンな依存管理 |
| **3. UI 優先順位** | **Phase 1 は Python ライブラリ & CLI**（将来 Web UI 接続を前提設計） | `print()` 非依存の Service Layer、構造化イベントによる進捗通知、キャンセル機構、ジョブ管理、ピアノロール JSON 出力契約を Phase 1 から実装 |
| **4. ライセンス要件** | **商用利用可能なフォールバックオプション付き** | モデルごとにコード/重みライセンスをレジストリ管理し、デフォルトの `license_policy="commercial_safe"` 指定時は MIT / Apache-2.0 / BSD / ISC 系のみへ自動フォールバック |

---

## 2. 機能要件 (Functional Requirements)

### FR-01: 音声入力・前処理機能
- **FR-01.1 (対応フォーマットとチャンネル正規化)**: WAV, FLAC, MP3, M4A, OGG, AAC を `ffmpeg` / `soundfile` 経由でデコードできること。モノラル音源は分離モデル入力時にステレオ複製（Dual-Mono）し、3ch 以上のマルチチャンネル音源（5.1ch 等）はステレオへ自動ダウンミックスすること。破損ファイル・非音声・0秒音声は明確な例外（`AudioInputError`）で拒否すること。
- **FR-01.2 (標準化とサンプルレート検証)**: 内部標準フォーマット（44.1 kHz / float32 / Stereo、および構造解析用 Mono）へ `soxr` による高品質リサンプリングを実行できること。入力サンプルレートが 16 kHz 未満の場合は高域楽器（シンバル等）の精度低下警告をレポートに記録すること。
- **FR-01.3 (正規化・極短/無音ガード・時間軸保全)**:
  - DC オフセット除去（20 Hz HPF）およびラウドネス正規化（目標 `-14.0 LUFS`、トゥルーピーク上限 `-1.0 dBFS`）を行うこと。ただし `0.4 秒` 未満の極短音源（LUFS 計測ブロック長未満）はピーク正規化のみへ自動フォールバックし、完全無音音源（ピーク `< -80 dBFS`）は増幅せず警告付きで空 MIDI を出力して異常増幅（`NaN`/`Inf`）を防ぐこと。
  - 元音源とのタイムライン同期を厳密に維持するため、**音声波形の先頭無音は物理カットせず**（有効区間 `[active_start_sec, active_end_sec]` をメタデータ記録するのみ）、全ステージの時刻基準を元音源の先頭（`t = 0.0 秒`）に統一すること。
- **FR-01.4 (基準ピッチ推定・時間長不変補正)**: A4 = 440 Hz からのチューニング偏差（セント）を推定し、閾値（デフォルト `±15` セント）を超える場合は採譜用音声のみに**時間長を変えないピッチシフト補正（`auto_shift`、サンプル数厳密保持）**を自動適用し、元の偏差値をメタデータに記録すること（再生・Web UI 配信用ステム音声および元音源比較ミックスのピッチ・再生時間は変更しない）。

### FR-02: グローバル音楽構造解析機能
- **FR-02.1 (ビート・ダウンビート追跡とフォールバック)**: **Beat This!**（保守オプション: `librosa.beat`）を用いて全拍時刻および小節頭（ダウンビート）時刻を高精度に検出できること。極短音源・アンビエント・アカペラ自由リズム等で有効ビートが 4 拍未満しか検出できない場合は、例外停止せず固定テンポ（`120.0 BPM`, `4/4` 拍子）へ自動フォールバックし、適応クオンタイズを自動スキップして警告を記録すること。
- **FR-02.2 (可変テンポマップ・拍子推定・秒↔Tick 変換)**:
  - 連続ダウンビート間の拍数分布および拍内3連符エネルギー比から拍子（4/4, 3/4, 2/4, 6/8 等）を自動推定すること。
  - `constant`（単一BPM）、`piecewise`（小節単位平滑化＋変化点検出、デフォルト）、`expressive`（拍単位厳密追従）の3モードでテンポマップを生成できること。
  - アウフタクト（弱起・第1拍や最初のダウンビートが `t > 0` から始まる楽曲）および最終拍以降の余韻区間に対して、負の Tick を一切発生させず `t = 0.0 秒 = 0 Tick` を維持したまま小節頭が DAW の小節線と一致するよう、先頭リードイン区間（ピックアップ小節または初期テンポ補間）と末尾外挿を定義すること。
- **FR-02.3 (キー・コード概略推定)**: CQT クロマグラムから楽曲の調（Key Signature）および区間コードを推定し、MIDI メタイベントおよび後処理診断に提供すること。

### FR-03: 階層型音源分離機能（フルミックス対応）
- **FR-03.1 (マルチステム分離)**: フルミックス音源を最大 6 ステム（`vocals`, `drums`, `bass`, `piano`, `guitar`, `other`）へ分離できること。
- **FR-03.2 (プリセット別分離・ルーティング仕様)**:
  - `balanced`（標準）: 6 ステム分離モデルを 1 パス実行。
  - `ultra`（最高精度）: 2 段階カスケード分離（1段目で `Vocals` / `Instrumental` 高精度分離 → 2段目で `Instrumental` を 6 ステム分離し、2段目の残差 `vocals` ステムは破棄して1段目の `Vocals` を採用 → `license_policy="all"` 時は任意で De-Reverb）。
  - `fast`（高速）: 4 ステム分離（`vocals`, `drums`, `bass`, `other`）を実行し、`piano`・`guitar` を含む和音楽器群は `other` トラックとしてポリフォニック採譜へルーティングすること。
  - `solo-*`（バイパス）: 単一楽器音源用に `solo-piano`, `solo-vocal`, `solo-guitar`, `solo-bass`, `solo-drums`, `solo-other` を提供し、音源分離をスキップして指定楽器の採譜エンジンへ直結すること。
- **FR-03.3 (アクティブステム自動判定)**: RMS レベル（デフォルト `< -45 dBFS`）および有音区間比率（`< 1%`）に基づき、実質無音のステムを自動検出し、後段の採譜をスキップして誤ノート生成を防ぐこと。全ステムが無音と判定された場合もクラッシュせず、Track 0（メタイベント）のみの有効な SMF を出力し警告を記録すること。

### FR-04: 楽器特化型トランスクリプション機能
- **FR-04.1 (プラガブル採譜インターフェースと長尺チャンク結合)**: すべての採譜エンジンは共通基底クラス `BaseTranscriber` を実装し、設定・ライセンスポリシーに応じて動的に選択・差し替えできること。長尺音源のスライディングウィンドウ推論時は、オーバーラップ中央時刻での分割と境界横断同音ノートの自動結合・CC64 ペダル状態継承を行うこと。
- **FR-04.2 (パート別最適ルーティング)**:
  - **Piano**: `Transkun v2` による高解像度和音・ベロシティ・サステインペダル（CC64）採譜。
  - **Guitar / Other**: `Basic Pitch`（ONNX Runtime バックエンド、TensorFlow 非依存）によるポリフォニック＋ピッチベンド採譜。
  - **Bass**: 低域バンドパス前処理（30–600 Hz）＋ `Basic Pitch` 音域制限（E1–G4）＋ CQT 基本音エネルギー比較によるオクターブ誤認識補正＋モノフォニック化。
  - **Drums**:
    - 商用安全デフォルト（Phase 1 標準）: **帯域独立型マルチバンドオンセット検出**＋スペクトル/減衰特徴量分類（`SpectralDrumTranscriber`: Kick[36], Snare[38], Closed HH[42], Open HH[46], Low/Mid/High Tom[41/45/48], Crash[49], Ride[51]）により、**同時打点（例: Kick + Hi-Hat、Snare + Crash）を取りこぼさず検出**し、Hi-Hat チョーク制御（Open HH 発音中の Closed HH 打点で減衰カット）およびアタック RMS ベロシティ推定を行うこと。
    - 研究/非商用高精度オプション（Phase 2 拡張）: `LarsNet` 5 ステム細分化＋オンセット/サブクラス分類。
  - **Vocals**:
    - 商用安全デフォルト（Phase 1 標準）: `Basic Pitch` ボーカル音域制限（C2–C6）＋モノフォニック最適化＋`librosa.pyin` 連続 F0 抽出によるピッチベンド補完。
    - 研究/非商用高精度オプション（Phase 2 拡張）: `ROSVOT` / `SOME` による歌唱特化 AST ＋ `RMVPE` / `FCPE` F0 抽出。
- **FR-04.3 (異常系フォールバック)**: 個別トラックの専用モデルがロード失敗・推論エラーを起こした場合、パイプライン全体を中断せず商用安全なフォールバックモデルへ自動縮退し、変換レポートに警告を記録すること。

### FR-05: 音楽的・信号処理的後処理機能
- **FR-05.1 (物理音域・ノイズフィルタ)**: 楽器別音域クランプおよび最小ノート長未満のスパイク除去を行うこと。
- **FR-05.2 (倍音ゴーストノート抑制)**: 同時オンセット（`±30 ms` 以内）の上方倍音（+12, +19, +24 半音）かつ低信頼度・低エネルギー比の偽陽性ノートを抑制できること（トラック別 ON/OFF・強度調整可、ピアノはデフォルト無効または保守設定）。
- **FR-05.3 (同音フラグメント結合・重複正規化)**: 微小ギャップ（`< 25 ms`）の同音ノート結合、および同一ピッチ重複ノートの自動トリムを行うこと。
- **FR-05.4 (アタック RMS ベロシティ再キャリブレーション)**: 対象トラックの分離ステムから狭帯域アタック窓 RMS を計測し、平坦になりやすいモデルのベロシティ分布を自然な強弱へ補正するオプションを提供すること。
- **FR-05.5 (適応的クオンタイズと事後整合性保証)**:
  - Stage 2 のビートグリッドに基づき、16 分音符 / 3 連符グリッドを局所自動選択し、連続パラメータ `quantize_strength`（`0.0`〜`1.0`）および最大引き寄せ窓（グレースノート保護）でタイミングを補正できること。
  - クオンタイズに伴うノート長変化に合わせてノート内ピッチベンド点（`rel_time_sec`）を線形スケーリングし、コントロールイベント（CC64 等）も同一 Tick 空間へ変換すること。
  - クオンタイズ後にゼロ長/負長ノートや同一ピッチ再重複が発生しないよう、最小 Tick 長保証および Tick 空間での最終重複トリムを必ず実行すること。

### FR-06: MIDI 生成・品質検証（Audit）機能
- **FR-06.1 (SMF Format 1 出力・Pitch Bend 競合制御・イベント順序)**:
  - PPQ 480（960 選択可）、Track 0（可変テンポ・拍子・キー）、Track 1..N（既定 GM1 Program Change、Drums は Ch.10 固定、CC64、RPN ベンドレンジ＋Pitch Bend）として出力すること。
  - **Pitch Bend 安全制御**: MIDI Pitch Bend はチャンネル全体に作用するため、ポリフォニックトラック（`guitar`, `other`）ではデフォルトで**単音発音区間のみベンド出力し和音重なり区間ではベンドを抑制（`poly_bend_policy="monophonic_only"`）**することで和音全体のピッチ崩壊を防ぎ、さらに全ベンドノート終了時（`note_off` 時または次ノート開始直前）に **Pitch Bend Reset (`0`)** を必ず送出すること。
  - **同一 Tick イベント決定論的ソート**: 同一 Tick 上のイベントは `Meta -> Program Change -> RPN/CC -> Note Off -> Pitch Bend -> Note On` の順序で厳密に整列し、同音連打時の即消音バグを防止すること。
- **FR-06.2 (パート別分割エクスポート)**: オプション指定により統合 MIDI に加え、トラックごとの個別 `.mid` ファイルも同時出力できること。
- **FR-06.3 (可聴検証レンダリングと SoundFont 解決)**: `FluidSynth` + MIT ライセンス互換 SoundFont（設定パス → 環境変数 `MUSIC2MIDI_SOUNDFONT` → システム標準 `FluidR3_GM.sf2` → 自動ダウンロードの順で解決）が利用可能な環境で、MIDI レンダリング WAV および元音源との比較ミックス（L=元音源 / R=MIDI または 50/50 ミックス）を生成できること。
- **FR-06.4 (構造化レポート＆ピアノロール出力)**: 変換メタデータ・統計・警告・使用モデルとライセンス一覧を `report.json` として出力し、任意でピアノロール画像（PNG）および Web UI 用ピアノロール JSON（`PianoRollPayload`）を書き出せること。

### FR-07: 中間表現 (IR) キャッシュ & 高速再調整 (`refine`) 機能
- **FR-07.1 (上流設定分離ハッシュと省容量 IR 永続化)**:
  - キャッシュキーは「入力音声 SHA-256 ＋ **Stage 1〜4 の上流設定・解決済みモデルバージョンハッシュ**」から生成し、後処理・出力設定のみが異なる場合は `transcribe` でも既存 IR キャッシュを再利用できること。また音声ファイルパスから最新ジョブを逆引きできるインデックスを保持すること。
  - Google Drive（無料枠 15 GB）等の容量圧迫を防ぐため、分離ステムのキャッシュ保存形式はデフォルトで**可逆圧縮 `FLAC`（16-bit）**とし（WAV 比で約 70〜80% 容量削減）、Stage 1 の一時 `preprocessed.wav` はデフォルトで破棄可能とすること。
- **FR-07.2 (高速再生成)**: キャッシュが存在するジョブに対して後処理パラメータ（クオンタイズ強度、感度、倍音除去、出力対象トラック、テンポモード等）を変更して `refine()` を実行した場合、深層学習推論を一切行わず **1 秒未満** で新しい MIDI を生成できること。
- **FR-07.3 (Google Drive 永続化 & 容量上限管理)**: 環境変数または設定（`MUSIC2MIDI_CACHE_DIR`, `MUSIC2MIDI_MODEL_DIR`, `max_cache_size_gb`）により、Colab セッション外へキャッシュとモデル重みを配置でき、上限超過時の LRU 自動削除および手動クリーンアップを提供すること。

### FR-08: ライセンスポリシー管理 & 商用安全フォールバック機能
- **FR-08.1 (モデルレジストリとライセンス属性)**: すべての利用モデルに対し、以下の属性をコードおよび外部定義（`models.yaml`）上で厳格に宣言するレジストリを持つこと：
  - `model_id`, `role`, `code_license`, `weights_license`, `commercial_safe: bool`, `license_notes`, `fallback_model_id`, `urls`（ミラー対応）, `sha256`
- **FR-08.2 (ポリシー強制 — デフォルト `commercial_safe`)**:
  - `license_policy: "commercial_safe"`（デフォルト）を指定した場合、`commercial_safe == False` のモデルを **一切ロード・ダウンロードさせず**、自動的に商用安全なフォールバックモデルへ差し替え、レポートにフォールバック履歴を記録すること。
  - `license_policy: "strict_commercial"` を指定した場合、商用安全でないモデルが設定で明示要求された際に自動フォールバックではなく例外（`LicensePolicyViolationError`）を送出して停止できること。
  - `license_policy: "all"`（研究・個人利用向け最高精度）では全モデルを許可する。
- **FR-08.3 (ライセンス監査出力)**: 実行終了時の `report.json` および CLI サマリーに、実際に使用された全モデルとそのライセンス種別（コード／重み／注記）を明記すること。

### FR-09: Web UI レディ・サービス層インターフェース要件
Phase 1 では UI 画面自体は実装しないが、Phase 3 で FastAPI / Gradio 等の Web UI を**コアコード無改修で**接続できるよう、以下のインターフェースを Phase 1 から実装する。

- **FR-09.1 (I/O 分離)**: コアライブラリ（`music2midi.schemas` / `stages` / `pipeline` / `service`）内では標準出力への `print()` や対話入力を禁止し、ロギング（`logging`）と構造化イベントコールバックのみで外部と通信すること。
- **FR-09.2 (イベント駆動プログレス & スレッドセーフキャンセル)**:
  - `ProgressCallback = Callable[[ProgressEvent], None]` を受け取り、各ステージの進捗（`stage`, `progress: 0.0..1.0`, `stage_progress: 0.0..1.0`, `message`, `elapsed_sec`）を通知すること。
  - スレッドセーフな `CancellationToken`（内部 `threading.Event` ベース）を各ステージ境界・チャンクループでチェックし、Web UI ワーカースレッド外からのキャンセル要求時に `JobCancelledError` で安全に中断・VRAM 解放できること。
- **FR-09.3 (ジョブ管理 Service API)**: `TranscriptionService` クラスが `transcribe` / `refine` / `get_job` / `get_job_artifacts` / `get_pianoroll_payload` / `list_jobs` / `delete_job` を統一命名で提供し、すべての入出力が Pydantic モデル（JSON シリアライズ可能）であること。
- **FR-09.4 (ピアノロール JSON 契約)**: トラック一覧、ノート配列（秒 & Tick 両方）、コントロールイベント、テンポマップ、拍子、小節線時刻、ステム音声パスを含む `PianoRollPayload` スキーマを JSON 出力できること。

### FR-10: CLI & 環境診断機能
- **FR-10.1 (主要サブコマンド)**:
  - `music2midi transcribe <audio> -o <midi>`: 変換実行（`--preset`, `--license-policy`, `--quantize`, `--tracks`, `--render-audit`, `--cache-dir` 等）
  - `music2midi refine <job_id_or_audio> -o <midi>`: キャッシュ利用の高速再生成（`--job-id` 明示指定または音声ファイルからの最新ジョブ自動解決）
  - `music2midi batch <input_dir> --out-dir <dir>`: フォルダ一括変換（個別ファイルの失敗を記録して継続する `--continue-on-error` 対応）
  - `music2midi models list / download`: レジストリ内のモデル一覧（ライセンス・商用可否表示）と事前ダウンロード
  - `music2midi cache list / clean`: IR キャッシュ一覧・サイズ確認・LRU/全削除クリーンアップ
  - `music2midi doctor`: GPU/CUDA/VRAM、ONNX ExecutionProvider、FFmpeg、FluidSynth/SoundFont、キャッシュ領域、TensorFlow 非混入の一括診断
- **FR-10.2 (Colab ノートブック互換)**: CLI と同等の全操作が Python API（`TranscriptionService`）から 3〜5 行で完結し、Colab セル内で進捗表示が崩れず動作すること。

---

## 3. ライセンス分類マトリクス & フォールバック仕様

事前調査に基づき、各モデルの**コードライセンス**および**配布重みライセンス**を厳密に区別して管理する。

| 役割 | 高精度モード (`all`) | コード / 重みライセンス | 商用安全モード (`commercial_safe`) フォールバック | 商用安全ライセンス | 備考・法的留意点 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **音源分離 (6ステム)** | `BS-RoFormer-SW (6-stem)` / `Mel-Band RoFormer` カスケード | コード: MIT / **重み: 未明記またはモデル依存** | **`HTDemucs (htdemucs_6s / htdemucs_ft)`** | **MIT**（コード＆公式重み） | コミュニティ配布の RoFormer 重みは出所・ライセンス未明記が多いため、`commercial_safe` では Meta 公式 MIT の HTDemucs へ自動切替 |
| **残響除去** | `UVR De-Reverb` | コード: MIT / **重み: 未明記** | **無効（バイパス）** | — | 安全側でバイパス |
| **ビート・拍子解析** | **`Beat This!`** | **MIT**（コード＆重み） | **`Beat This!`**（保守オプション: `librosa.beat`） | **MIT** / ISC | `Beat This!` はコード・重みとも MIT だが、公式 README に「学習データの一部は著作権付き音源を含むため商用利用時は利用者判断」と明記。超保守運用向けに `--beat-model librosa` も選択可能とする |
| **ピアノ採譜** | **`Transkun v2`** | **MIT**（コード＆重み） | **`Transkun v2`** | **MIT** | 両モード共通で SOTA 精度かつ商用利用可能 |
| **ギター / ベース / その他** | **`Basic Pitch` (ONNX)** | **Apache-2.0**（コード＆重み） | **`Basic Pitch` (ONNX)** | **Apache-2.0** | 両モード共通で商用利用可能・TensorFlow 非依存 |
| **ボーカル採譜** | `ROSVOT` / `SOME` (Phase 2) | ROSVOT: コード MIT・重み M4Singer(CC BY-NC-SA) / SOME: 重み CC BY-NC-SA | **`Basic Pitch` (ボーカル特化設定) + `librosa.pyin` ピッチベンド** | **Apache-2.0 / ISC** | Phase 1 では商用安全版を標準実装し、Phase 2 で `ROSVOT` を `all` 向けプラグインとして追加 |
| **ドラム採譜** | `LarsNet` 5-stem + オンセット解析 (Phase 2) | LarsNet: **重み CC BY-NC 4.0** | **`SpectralDrumTranscriber`**（自社実装 DSP+帯域分離+特徴量分類） | **MIT**（本プロジェクト内製） | Phase 1 では商用安全な内製ドラム採譜エンジンを標準実装し、Phase 2 で `LarsNet` を `all` 向けプラグインとして追加 |
| **マルチ楽器一括 (任意)** | `YourMT3+` (Phase 2) | **GPL-3.0** | **無効（分離＋上記商用安全構成を使用）** | — | GPL コピーレフト回避のため `commercial_safe` では除外 |

> [!IMPORTANT]
> **商用利用に関する免責と透明性**
> `commercial_safe` モードは「コードおよび配布モデル重みが MIT / Apache-2.0 / BSD / ISC 等の商用許容ライセンスであることをシステム的に保証する」仕組みである。なお、学習データセットの著作権取り扱い等（例: `Beat This!` の README 注記）については `music2midi models list` および `report.json` に `license_notes` として明示し、利用者が法務判断できる透明性を担保する。

---

## 4. 非機能要件 (Non-Functional Requirements)

### NFR-01: Google Colab GPU 実行性能・VRAM 予算
| 項目 | 目標値・制約 |
| :--- | :--- |
| **最小動作 GPU** | **NVIDIA T4 (VRAM 16 GB)**（Google Colab 無料版）で `balanced` および `ultra` が OOM なく完走すること |
| **ピーク VRAM 上限** | 各ステージ単体で **≤ 10 GB VRAM** に収めること（ステージ切替時に `gc.collect()` + `torch.cuda.empty_cache()` を強制実行） |
| **処理時間目標 (3分フルミックス曲・T4 GPU)** | `fast`: ≤ 45 秒 / `balanced`: ≤ 90 秒 / `ultra`: ≤ 180 秒 / `refine`（キャッシュ済）: **≤ 1.0 秒** |
| **長尺音源耐性** | 10 分超の音源でもチャンク分割推論により OOM せずに完走すること |
| **Colab セットアップ時間** | `pip install` によるパッケージ導入が 2〜3 分以内で完了し、Colab プリインストール済み `torch` / `cuda` を破壊せず、`onnxruntime` と `onnxruntime-gpu` の競合を起こさないこと |

### NFR-02: 精度要件（Phase 1 完了時点のベンチマーク目標）
- **ソロピアノ**:
  - CI 合成/回帰テストセット: Note Onset F1 ≥ 92%（Transkun v2 利用）
  - MAESTRO 公開テストセット評価目標: Note Onset F1 ≥ 95% / Onset-Offset F1 ≥ 85%
- **フルミックス 4〜6 パート**:
  - 合成マルチトラック回帰テスト音源: 音源分離なし（Basic Pitch 単体直結）ベースラインと比較して、Note Onset F1 が **+10pt 以上向上**すること（Slakh2100 サブセット目標: 平均 Track Onset F1 ≥ 72%）
  - ビート検出精度（Beat F1 ±70ms）≥ 88% / ダウンビート検出精度（Downbeat F1 ±70ms）≥ 78%
- **MIDI 仕様整合性**: 生成 MIDI を `mido` / `pretty_midi` で再読込し、破損・負のデルタタイム・ゼロ長ノート・同一ピッチ重複・音域逸脱・未リセット Pitch Bend が **0 件**であること。

### NFR-03: 信頼性・再現性
- 外部モデル重みのダウンロードはチェックサム（SHA-256）検証または公式リビジョン固定を行い、配信元 404 発生時には明確なエラーメッセージとミラー切替設定（`configs/models.yaml` レジストリ）で復旧できること。
- 同一入力音声・同一設定・同一モデルバージョンで再実行した際、決定論的な出力（浮動小数点丸め誤差範囲内）が得られること。

### NFR-04: 保守性・品質基準
- Python 3.11 / 3.12 対応、全公開 API に型ヒント（Type Hints）を付与し、`ruff`（Lint / Format）および `mypy`（型チェック）を通過すること。
- コアロジック（前処理・後処理・キャッシュ・ライセンス解決・MIDI 構築・ドラム特徴量分類）は重い GPU モデルなしで実行可能な `pytest` 単体テストで **カバレッジ 80% 以上** を維持すること。

---

## 5. Web UI 接続用インターフェース契約（Service Layer 仕様）

Phase 3 の Web UI（FastAPI / Gradio）からコア無改修で利用する公開 API を Phase 1 で確定・実装する。GPU 推論はブロッキング処理であるため、Web UI 側からは `asyncio.to_thread` またはワーカースレッド経由で呼び出し、別スレッドから `CancellationToken.cancel()` で安全に中断できる設計とする。

```python
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable, Literal
from pydantic import BaseModel, Field

StageName = Literal[
    "preprocess", "structure", "separate",
    "transcribe", "postprocess", "export",
    "completed", "failed", "cancelled",
]

class CancellationToken:
    """スレッドセーフなジョブキャンセル制御トークン"""
    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None: ...  # JobCancelledError を送出

class ProgressEvent(BaseModel):
    job_id: str
    stage: StageName
    progress: float = Field(ge=0.0, le=1.0)        # 全体進捗
    stage_progress: float = Field(ge=0.0, le=1.0)  # 現ステージ内進捗
    message: str
    elapsed_sec: float = Field(ge=0.0)

class JobArtifacts(BaseModel):
    job_id: str
    midi_path: Path
    split_midi_paths: dict[str, Path] = Field(default_factory=dict)
    stem_paths: dict[str, Path] = Field(default_factory=dict)
    audit_wav_path: Path | None = None
    ab_mix_wav_path: Path | None = None
    pianoroll_json_path: Path | None = None
    pianoroll_png_path: Path | None = None
    report_json_path: Path

class JobSummary(BaseModel):
    job_id: str
    source_audio_name: str
    audio_sha256: str
    preset: str
    license_policy: Literal["commercial_safe", "strict_commercial", "all"]
    status: Literal["running", "completed", "failed", "cancelled"]
    created_at: datetime
    cache_size_bytes: int = Field(ge=0)

class TranscriptionResult(BaseModel):
    job_id: str
    artifacts: JobArtifacts
    report: TranscriptionReport

class TranscriptionService:
    def transcribe(
        self,
        audio_path: Path,
        output_midi: Path,
        config: PipelineConfig | None = None,
        on_progress: Callable[[ProgressEvent], None] | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> TranscriptionResult: ...

    def refine(
        self,
        job_id_or_audio: str | Path,
        output_midi: Path,
        postprocess_config: PostProcessConfig | None = None,
        enabled_tracks: list[str] | None = None,
        tempo_mode: Literal["constant", "piecewise", "expressive"] | None = None,
        render_audit: bool = False,
    ) -> TranscriptionResult: ...

    def get_job(self, job_id: str) -> JobSummary: ...
    def get_job_artifacts(self, job_id: str) -> JobArtifacts: ...
    def get_pianoroll_payload(self, job_id: str) -> PianoRollPayload: ...
    def list_jobs(self) -> list[JobSummary]: ...
    def delete_job(self, job_id: str) -> None: ...
```

---

## 6. 受け入れ基準 (Acceptance Criteria)

Phase 1 リリース（v0.1.0）は、以下の全項目を満たした時点で完了とする。

1. **フルミックス E2E 変換**: Google Colab (T4 GPU) およびローカル環境で、フルミックス楽曲（WAV/MP3）から `music2midi transcribe` によりテンポ同期済みマルチトラック MIDI（Vocals / Piano / Bass / Drums / Guitar / Other）が OOM なしで生成されること。
2. **商用安全フォールバック検証**: `--license-policy commercial_safe` 指定時、非商用・ライセンス未明記モデルが一切ロードされず、`HTDemucs + Beat This! + Transkun + Basic Pitch (ONNX) + SpectralDrumTranscriber` で完走し、`report.json` に全モデルのライセンス監査結果が記録されること。
3. **高速再調整 (`refine`)**: キャッシュ済みジョブに対し、`music2midi refine --quantize 0.8` が再推論なしで **1 秒未満** で完了し、MIDI が更新されること。
4. **Web UI レディ検証**: `TranscriptionService` が `on_progress` コールバックで全ステージの進捗を通知し、`PianoRollPayload` JSON を正常出力し、`CancellationToken` で安全に中断できることがテストで証明されていること。
5. **Colab 動作確認**: 同梱の `notebooks/colab_quickstart.ipynb` を Colab T4 で上から順に実行し、環境構築→変換→Google Drive 保存→MIDI 試聴までエラーなく完了すること。
6. **自動テスト通過**: `pytest`（単体＋合成音源 E2E 回帰テスト）、`ruff check`、`mypy` がすべて Green であること。
