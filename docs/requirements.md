# 高精度 Audio-to-MIDI 変換アプリケーション 要件定義書

- **文書バージョン**: 1.0.0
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
| **4. ライセンス要件** | **商用利用可能なフォールバックオプション付き** | モデルごとにコード/重みライセンスをレジストリ管理し、`license_policy="commercial_safe"` 指定時は MIT / Apache-2.0 / BSD 系のみへ自動フォールバック |

---

## 2. 機能要件 (Functional Requirements)

### FR-01: 音声入力・前処理機能
- **FR-01.1 (対応フォーマット)**: WAV, FLAC, MP3, M4A, OGG, AAC を `ffmpeg` / `soundfile` 経由でデコードできること。
- **FR-01.2 (標準化)**: 内部標準フォーマット（44.1 kHz / float32 / Stereo、および構造解析用 Mono）へ `soxr` による高品質リサンプリングを実行できること。
- **FR-01.3 (正規化と時間軸保全)**: DC オフセット除去（20 Hz HPF）およびラウドネス正規化（目標 `-14.0 LUFS`、ピーク上限 `-1.0 dBFS`）を行い、先頭無音をトリムする場合も元の開始オフセット秒数を保持して元音源との時刻同期を崩さないこと。
- **FR-01.4 (基準ピッチ推定・補正)**: A4 = 440 Hz からのチューニング偏差（セント）を推定し、閾値（デフォルト `±15` セント）を超える場合は採譜用音声のピッチ補正（`auto_shift`）を自動適用し、元の偏差値をメタデータに記録すること。

### FR-02: グローバル音楽構造解析機能
- **FR-02.1 (ビート・ダウンビート追跡)**: **Beat This!** を用いて全拍時刻および小節頭（ダウンビート）時刻を高精度に検出できること。
- **FR-02.2 (可変テンポマップ・拍子推定)**:
  - ダウンビート間隔から拍子（4/4, 3/4, 6/8 等）を自動推定すること。
  - `constant`（単一BPM）、`piecewise`（小節単位平滑化＋変化点検出、デフォルト）、`expressive`（拍単位厳密追従）の3モードでテンポマップを生成できること。
- **FR-02.3 (キー・コード概略推定)**: CQT クロマグラムから楽曲の調（Key Signature）を推定し、MIDI メタイベントおよび後処理診断に提供すること。

### FR-03: 階層型音源分離機能（フルミックス対応）
- **FR-03.1 (マルチステム分離)**: フルミックス音源を最大 6 ステム（`vocals`, `drums`, `bass`, `piano`, `guitar`, `other`）へ分離できること。
- **FR-03.2 (プリセット別分離モード)**:
  - `balanced`（標準）: 6 ステム分離モデルを 1 パス実行。
  - `ultra`（最高精度）: 2 段階カスケード分離（まず Vocal/Inst 高精度分離 → Inst を 6 ステム分離 → 任意で De-Reverb）。
  - `fast`（高速）: 4 ステム分離（`htdemucs` 等）で高速処理。
  - `solo-*`（バイパス）: 単一楽器音源用に音源分離をスキップ。
- **FR-03.3 (アクティブステム自動判定)**: RMS レベル（デフォルト `< -45 dBFS`）および有音区間比率（`< 1%`）に基づき、実質無音のステム（例: ピアノが入っていないロック曲の `piano` ステム）を自動検出し、後段の採譜をスキップして誤ノート生成を防ぐこと。

### FR-04: 楽器特化型トランスクリプション機能
- **FR-04.1 (プラガブル採譜インターフェース)**: すべての採譜エンジンは共通基底クラス `BaseTranscriber` を実装し、設定・ライセンスポリシーに応じて動的に選択・差し替えできること。
- **FR-04.2 (パート別最適ルーティング)**:
  - **Piano**: `Transkun v2` による高解像度和音・ベロシティ・サステインペダル（CC64）採譜。
  - **Guitar / Other**: `Basic Pitch`（ONNX Runtime バックエンド、TensorFlow 非依存）によるポリフォニック＋ピッチベンド採譜。
  - **Bass**: 低域バンドパス前処理（30–600 Hz）＋ `Basic Pitch` 音域制限（E1–G4）＋ CQT 基本音エネルギー比較によるオクターブ誤認識補正＋モノフォニック化。
  - **Drums**:
    - 商用安全デフォルト（Phase 1 標準）: マルチバンド DSP＋スペクトル特徴量分類（`SpectralDrumTranscriber`: Kick[36], Snare[38], Closed HH[42], Open HH[46], Low/Mid/High Tom[41/45/48], Crash[49], Ride[51]）＋アタック RMS ベロシティ推定。
    - 研究/非商用高精度オプション（Phase 2 拡張）: `LarsNet` 5 ステム細分化＋オンセット/サブクラス分類。
  - **Vocals**:
    - 商用安全デフォルト（Phase 1 標準）: `Basic Pitch` ボーカル音域制限＋モノフォニック最適化＋連続 F0 抽出によるピッチベンド補完。
    - 研究/非商用高精度オプション（Phase 2 拡張）: `ROSVOT` / `SOME` による歌唱特化 AST。
- **FR-04.3 (異常系フォールバック)**: 個別トラックの専用モデルがロード失敗・推論エラーを起こした場合、パイプライン全体を中断せずフォールバックモデルへ自動縮退し、変換レポートに警告を記録すること。

### FR-05: 音楽的・信号処理的後処理機能
- **FR-05.1 (物理音域・ノイズフィルタ)**: 楽器別音域クランプおよび最小ノート長未満のスパイク除去を行うこと。
- **FR-05.2 (倍音ゴーストノート抑制)**: 同時オンセット（`±30 ms` 以内）の上方倍音（+12, +19, +24 半音）かつ低信頼度・低エネルギー比の偽陽性ノートを抑制できること（トラック別 ON/OFF・強度調整可）。
- **FR-05.3 (同音フラグメント結合・重複正規化)**: 微小ギャップ（`< 25 ms`）の同音ノート結合、および同一ピッチ重複ノートの自動トリムを行うこと。
- **FR-05.4 (アタック RMS ベロシティ再キャリブレーション)**: 対象トラックの分離ステムからアタック窓 RMS を計測し、平坦になりやすいモデルのベロシティ分布を自然な強弱へ補正するオプションを提供すること。
- **FR-05.5 (適応的クオンタイズ)**: Stage 2 のビートグリッドに基づき、16 分音符 / 3 連符グリッドを局所自動選択し、連続パラメータ `quantize_strength`（`0.0`〜`1.0`）でタイミングを補正できること。

### FR-06: MIDI 生成・品質検証（Audit）機能
- **FR-06.1 (SMF Format 1 出力)**: PPQ 480（960 選択可）、Track 0（可変テンポ・拍子・キー）、Track 1..N（GM Program Change、Drums は Ch.10 固定、CC64、Pitch Bend）として出力すること。
- **FR-06.2 (パート別分割エクスポート)**: オプション指定により統合 MIDI に加え、トラックごとの個別 `.mid` ファイルも同時出力できること。
- **FR-06.3 (可聴検証レンダリング)**: `FluidSynth` + SoundFont が利用可能な環境で、MIDI レンダリング WAV および元音源との比較ミックス（L=元音源 / R=MIDI または 50/50 ミックス）を生成できること。
- **FR-06.4 (構造化レポート＆ピアノロール出力)**: 変換メタデータ・統計・警告・使用モデルとライセンス一覧を `report.json` として出力し、任意でピアノロール画像（PNG）および Web UI 用ピアノロール JSON を書き出せること。

### FR-07: 中間表現 (IR) キャッシュ & 高速再調整 (`refine`) 機能
- **FR-07.1 (IR 永続化)**: 入力音声の SHA-256 ハッシュおよび分離・採譜設定ハッシュに基づき、構造解析結果・分離ステム・生ノートイベントをジョブキャッシュディレクトリへ保存すること。
- **FR-07.2 (高速再生成)**: キャッシュが存在するジョブに対して後処理パラメータ（クオンタイズ強度、感度、倍音除去、出力対象トラック、テンポモード等）を変更して `refine()` を実行した場合、深層学習推論を一切行わず **1 秒未満** で新しい MIDI を生成できること。
- **FR-07.3 (Google Drive 永続化対応)**: 環境変数または設定（`MUSIC2MIDI_CACHE_DIR`, `MUSIC2MIDI_MODEL_DIR`）により、Colab セッション外（Google Drive マウントパス等）へキャッシュとモデル重みを透過的に配置できること。

### FR-08: ライセンスポリシー管理 & 商用安全フォールバック機能
- **FR-08.1 (モデルレジストリとライセンス属性)**: すべての利用モデルに対し、以下の属性をコード上で厳格に宣言するレジストリを持つこと：
  - `model_id`, `role`, `code_license`, `weights_license`, `commercial_safe: bool`, `license_notes`, `fallback_model_id`
- **FR-08.2 (ポリシー強制)**:
  - `license_policy: "commercial_safe"` を指定した場合、`commercial_safe == False` のモデルを **一切ロード・ダウンロードさせず**、自動的に商用安全なフォールバックモデルへ差し替え、レポートにフォールバック履歴を記録すること。
  - `license_policy: "strict_commercial"`（任意厳格オプション）を指定した場合、商用安全でないモデルが明示指定された際に自動フォールバックではなく例外（`LicensePolicyViolationError`）を送出して停止できること。
  - `license_policy: "all"`（研究・個人利用向け最高精度）では全モデルを許可する。
- **FR-08.3 (ライセンス監査出力)**: 実行終了時の `report.json` および CLI サマリーに、実際に使用された全モデルとそのライセンス種別（コード／重み）を明記すること。

### FR-09: Web UI レディ・サービス層インターフェース要件
Phase 1 では UI 画面自体は実装しないが、Phase 3 で FastAPI / Gradio 等の Web UI を**コアコード無改修で**接続できるよう、以下のインターフェースを Phase 1 から実装する。

- **FR-09.1 (I/O 分離)**: コアライブラリ（`music2midi.core` / `stages` / `service`）内では標準出力への `print()` や対話入力を禁止し、ロギング（`logging`）と構造化イベントコールバックのみで外部と通信すること。
- **FR-09.2 (イベント駆動プログレス & キャンセル)**:
  - `ProgressCallback = Callable[[ProgressEvent], None]` を受け取り、各ステージの進捗（`stage`, `progress: 0.0..1.0`, `message`, `elapsed_sec`）を通知すること。
  - `CancellationToken` を各ステージ境界・チャンクループでチェックし、Web UI からのキャンセル要求時に安全に中断・VRAM 解放できること。
- **FR-09.3 (ジョブ管理 API)**: `TranscriptionService` クラスが `submit_job` / `run_job` / `refine_job` / `get_job_artifacts` / `list_jobs` / `delete_job` を提供し、すべての入出力が Pydantic モデル（JSON シリアライズ可能）であること。
- **FR-09.4 (ピアノロール JSON 契約)**: トラック一覧、ノート配列（秒 & Tick 両方）、テンポマップ、拍子、小節線時刻、ステム音声パスを含む `PianoRollPayload` スキーマを JSON 出力できること。

### FR-10: CLI & 環境診断機能
- **FR-10.1 (主要サブコマンド)**:
  - `music2midi transcribe <audio> -o <midi>`: 変換実行（`--preset`, `--license-policy`, `--quantize`, `--tracks`, `--render-audit`, `--cache-dir` 等）
  - `music2midi refine <job_id_or_audio> -o <midi>`: キャッシュ利用の高速再生成
  - `music2midi batch <input_dir> --out-dir <dir>`: フォルダ一括変換
  - `music2midi models list / download`: レジストリ内のモデル一覧（ライセンス・商用可否表示）と事前ダウンロード
  - `music2midi doctor`: GPU/CUDA/VRAM、FFmpeg、FluidSynth、キャッシュ領域、インストール済みバックエンドの一括診断
- **FR-10.2 (Colab ノートブック互換)**: CLI と同等の全操作が Python API から 3〜5 行で完結し、Colab セル内で進捗バーが崩れず表示されること。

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
| **Colab セットアップ時間** | `pip install` によるパッケージ導入が 2〜3 分以内で完了し、Colab プリインストール済み `torch` / `cuda` を破壊しないこと |

### NFR-02: 精度要件（Phase 1 完了時点のベンチマーク目標）
- **ソロピアノ**（合成/テストセット）: Note Onset F1 ≥ 92%（Transkun v2 利用）
- **フルミックス 4〜6 パート**（合成マルチトラック回帰テスト音源）:
  - 音源分離なし（Basic Pitch 単体直結）ベースラインと比較して、Note Onset F1 が **+10pt 以上向上**すること
  - ビート検出誤差（Beat F1 ±70ms）≥ 88%
- **MIDI 仕様整合性**: 生成 MIDI を `mido` / `pretty_midi` で再読込し、破損・負のデルタタイム・同一ピッチ重複・音域逸脱が **0 件**であること。

### NFR-03: 信頼性・再現性
- 外部モデル重みのダウンロードはチェックサム（SHA-256）検証または公式リビジョン固定を行い、配信元 404 発生時には明確なエラーメッセージとミラー切替設定（TOML/YAML レジストリ）で復旧できること。
- 同一入力音声・同一設定・同一モデルバージョンで再実行した際、決定論的な出力（浮動小数点丸め誤差範囲内）が得られること。

### NFR-04: 保守性・品質基準
- Python 3.11 / 3.12 対応、全公開 API に型ヒント（Type Hints）を付与し、`ruff`（Lint / Format）および `mypy`（型チェック）を通過すること。
- コアロジック（前処理・後処理・キャッシュ・ライセンス解決・MIDI 構築・ドラム特徴量分類）は重い GPU モデルなしで実行可能な `pytest` 単体テストで **カバレッジ 80% 以上** を維持すること。

---

## 5. Web UI 接続用インターフェース契約（Service Layer 仕様）

Phase 3 の Web UI（FastAPI / Gradio）から利用するコア API を Phase 1 で確定・実装する。

```python
from pathlib import Path
from typing import Callable, Literal
from pydantic import BaseModel

class ProgressEvent(BaseModel):
    job_id: str
    stage: Literal[
        "preprocess", "structure", "separate",
        "transcribe", "postprocess", "export", "completed", "failed", "cancelled"
    ]
    progress: float          # 0.0 〜 1.0 (全体進捗)
    stage_progress: float    # 0.0 〜 1.0 (現ステージ内進捗)
    message: str
    elapsed_sec: float

class JobArtifacts(BaseModel):
    job_id: str
    midi_path: Path
    split_midi_paths: dict[str, Path] = {}
    stem_paths: dict[str, Path] = {}
    audit_wav_path: Path | None = None
    ab_mix_wav_path: Path | None = None
    pianoroll_json_path: Path | None = None
    report_json_path: Path

class TranscriptionService:
    def transcribe(
        self,
        audio_path: Path,
        output_midi: Path,
        config: PipelineConfig,
        on_progress: Callable[[ProgressEvent], None] | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> TranscriptionResult: ...

    def refine(
        self,
        job_id: str,
        output_midi: Path,
        postprocess_config: PostProcessConfig,
        enabled_tracks: list[str] | None = None,
        tempo_mode: Literal["constant", "piecewise", "expressive"] | None = None,
        render_audit: bool = False,
    ) -> TranscriptionResult: ...

    def get_pianoroll_payload(self, job_id: str) -> PianoRollPayload: ...
    def list_jobs(self) -> list[JobSummary]: ...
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
