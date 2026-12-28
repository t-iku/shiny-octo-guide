# Phase 1 詳細実装計画書 (Implementation Plan)

- **文書バージョン**: 1.0.0
- **対象リポジトリ**: `t-iku/shiny-octo-guide`
- **関連文書**: [システム仕様書](./specification.md) / [要件定義書](./requirements.md)

---

## 1. Phase 1 のゴールとスコープ

Phase 1（目標リリース: `v0.1.0`）では、**Google Colab (T4 GPU 16GB) およびローカル環境でフルミックス楽曲を高精度にマルチトラック MIDI 化できる Python ライブラリ＆CLI** を完成させる。将来の Web UI 接続（Phase 3）および研究用追加モデル統合（Phase 2）を無改修で差し込める基盤を最初から組み込む。

| 区分 | Phase 1 (In Scope) | Phase 2 以降 (Out of Scope / 拡張予定) |
| :--- | :--- | :--- |
| **対象音源** | フルミックス（6ステム分離）＋ソロ音源バイパス | — |
| **音源分離** | `BS-RoFormer-SW` / `Mel-Band RoFormer` カスケード (`audio-separator`) ＋ 商用安全フォールバック **`HTDemucs (htdemucs_6s / htdemucs_ft)`** | カスタムアンサンブル分離・De-Reverb モデル拡充 |
| **構造解析** | **`Beat This!`** (MIT) ＋ `librosa` フォールバック、可変テンポマップ、キー推定 | 高精度コード進行モデル（BTC / Chordino 等）統合 |
| **採譜モデル** | **Piano**: `Transkun v2` (MIT)<br>**Guitar/Other**: `Basic Pitch` ONNX (Apache-2.0)<br>**Bass**: 低域特化 `Basic Pitch`＋オクターブ補正＋モノフォニック化<br>**Vocals**: ボーカル特化 `Basic Pitch`＋`pyin` ピッチベンド<br>**Drums**: 内製商用安全 `SpectralDrumTranscriber` (MIT) | **Drums**: `LarsNet` (CC BY-NC) 5-stem プラグイン<br>**Vocals**: `ROSVOT` / `SOME` プラグイン<br>**Multi**: `YourMT3+` (GPL-3.0) プラグイン |
| **後処理・IR** | 全後処理フィルタ、適応クオンタイズ、IR キャッシュ、1秒未満 `refine` | 学習済みベロシティ補正モデル・スコア整形 |
| **出力・検証** | SMF Format 1、パート別分割 MIDI、`report.json`、`PianoRollPayload` JSON、FluidSynth A/B 試聴 WAV | MusicXML / 楽譜レンダリング |
| **UI / 配布** | CLI (`music2midi`), Python Service API, **Colab クイックスタート Notebook** | FastAPI + Web ピアノロール UI / Gradio UI (Phase 3) |

---

## 2. アーキテクチャ & コンポーネント設計

### 2.1 モジュール依存関係と Web UI レディ構造

```mermaid
flowchart LR
    CLI["CLI Layer\n(cli.py / Typer + Rich)"] --> SVC["Service Layer\n(service.py / TranscriptionService)"]
    NB["Colab Notebook\n(Python API)"] --> SVC
    WebUI["Future Web UI\n(Phase 3: FastAPI / Gradio)"] -. "同一インターフェースで接続" .-> SVC

    SVC --> PIPE["Pipeline Orchestrator\n(pipeline.py)"]
    SVC --> CACHE["IR Cache & Job Store\n(cache.py)"]

    PIPE --> REG["Model Registry &\nLicense Resolver\n(registry.py)"]
    PIPE --> DEV["Device & VRAM Manager\n(utils/device.py)"]

    PIPE --> S1["Stage 1: Preprocess"]
    PIPE --> S2["Stage 2: Structure"]
    PIPE --> S3["Stage 3: Separate"]
    PIPE --> S4["Stage 4: Transcribe"]
    PIPE --> S5["Stage 5: Postprocess"]
    PIPE --> S6["Stage 6: Export & Audit"]

    S4 --> CACHE
    CACHE --> S5
```

### 2.2 処理シーケンス（`transcribe` と `refine`）

```mermaid
sequenceDiagram
    participant Caller as CLI / Notebook / WebUI
    participant Svc as TranscriptionService
    participant Reg as ModelRegistry
    participant Cache as JobCacheStore
    participant GPU as GPU Stages (S2-S4)
    participant CPU as CPU Stages (S5-S6)

    Caller->>Svc: transcribe(audio, config, on_progress, cancel_token)
    Svc->>Reg: resolve_models(config, license_policy)
    Reg-->>Svc: ResolvedPlan (with fallback log & license audit)
    Svc->>Cache: lookup_or_create_job(audio_sha256, plan_hash)

    alt キャッシュ未ヒット (初回推論)
        Svc->>GPU: Stage 1-4 逐次実行 (各モデル終了時にVRAM解放)
        loop 各ステージ完了時
            GPU-->>Caller: on_progress(ProgressEvent)
            GPU->>GPU: check cancel_token
        end
        GPU->>Cache: IR保存 (structure.json, stems/, raw_notes/*.json)
    else キャッシュヒット
        Cache-->>Svc: 既存 IR を即座にロード
    end

    Svc->>CPU: Stage 5 (Postprocess) + Stage 6 (Export MIDI / JSON / Audit)
    CPU-->>Caller: TranscriptionResult (midi_path, artifacts, report)

    Note over Caller,CPU: パラメータ再調整 (refine)
    Caller->>Svc: refine(job_id, new_postprocess_config)
    Svc->>Cache: load_ir(job_id)
    Svc->>CPU: Stage 5-6 のみ再実行 (< 1秒)
    CPU-->>Caller: 更新済み TranscriptionResult
```

---

## 3. Google Colab GPU 対応 & 依存関係戦略

### 3.1 `pyproject.toml` の extras 設計
Google Colab 環境では PyTorch / CUDA が事前導入されているため、`torch` の再インストールや TensorFlow との競合を避けるパッケージ分割を行う。

```toml
[project]
name = "music2midi"
version = "0.1.0"
requires-python = ">=3.11,<3.13"
dependencies = [
    "numpy>=1.26,<3.0",
    "scipy>=1.12",
    "librosa>=0.10.2",
    "soundfile>=0.12.1",
    "soxr>=0.4.0",
    "pyloudnorm>=0.1.1",
    "pretty-midi>=0.2.10",
    "mido>=1.3.2",
    "pydantic>=2.7",
    "pyyaml>=6.0",
    "typer>=0.12",
    "rich>=13.7",
    "onnxruntime>=1.18",
]

[project.optional-dependencies]
# Google Colab 向け（プリインストール済み torch/torchaudio を活かす）
colab = [
    "demucs>=4.0.1",
    "audio-separator>=0.25",
    "beat-this>=1.1.0",
    "transkun>=2.0.1",
    "basic-pitch>=0.4.0",
    "onnxruntime-gpu>=1.18",
    "matplotlib>=3.8",
]
# ローカル GPU 環境向け（PyTorch 含む）
gpu = [
    "torch>=2.2",
    "torchaudio>=2.2",
    "music2midi[colab]",
]
# 試聴レンダリング・ベンチマーク
audit = [
    "pyfluidsynth>=1.3.3",
    "mir_eval>=0.7",
]
dev = [
    "pytest>=8.2",
    "pytest-cov>=5.0",
    "ruff>=0.6",
    "mypy>=1.11",
    "types-PyYAML",
]
```

> [!IMPORTANT]
> **TensorFlow 非依存の徹底**
> `basic-pitch` は実行時に `onnxruntime` の `ICASSP_2022_MODEL_PATH`（ONNX モデル）を明示指定して呼び出すことで、TensorFlow のインポートを回避し、Colab での CUDA バージョン衝突とメモリ浪費を防ぐ。

### 3.2 VRAM 16GB (Colab T4) 向けメモリ管理ルール
1. **コンテキストマネージャによる強制解放 (`utils/device.py`)**:
   ```python
   @contextmanager
   def gpu_stage_scope(device: str):
       try:
           yield
       finally:
           gc.collect()
           if device.startswith("cuda") and torch.cuda.is_available():
               torch.cuda.synchronize()
               torch.cuda.empty_cache()
   ```
2. **VRAM 容量に応じた自動チューニング**:
   - `torch.cuda.get_device_properties(0).total_memory` を参照し、16GB 以下（T4）の場合は分離チャンクサイズ・バッチサイズを省メモリプロファイルに自動調整、24GB 以上（L4 / A100）ではバッチサイズを上げて高速化する。
3. **Google Drive キャッシュ永続化**:
   - 環境変数 `MUSIC2MIDI_CACHE_DIR` / `MUSIC2MIDI_MODEL_DIR` が指定されていればそこを使用。Colab ノートブックには `drive.mount('/content/drive')` 後に環境変数を設定するセルを標準添付する。

---

## 4. マイルストーン別 実装タスク分解 (WBS)

### Milestone 1: プロジェクト基盤・スキーマ・ライセンスレジストリ
**目的**: アプリ全体の骨格、設定体系、Web UI 用データ契約、商用安全フォールバック解決エンジンを確立する。

| ID | タスク | 主な作成ファイル | 完了条件 (DoD) |
| :--- | :--- | :--- | :--- |
| M1-1 | `pyproject.toml`・パッケージ雛形・`ruff`/`mypy`/`pytest` 設定 | `pyproject.toml`, `src/music2midi/__init__.py` | `pytest`, `ruff check`, `mypy` が初期状態で通過 |
| M1-2 | 中間表現・イベント・レポート・ピアノロールの Pydantic スキーマ定義 | `src/music2midi/schemas/ir.py`, `events.py`, `report.py` | 全モデルが JSON 往復シリアライズ可能でバリデーションテスト通過 |
| M1-3 | 設定・プリセット管理（`fast`, `balanced`, `ultra`, `solo-*`） | `src/music2midi/config.py`, `configs/presets/*.yaml` | YAML ロード・CLI オーバーライド・バリデーションが動作 |
| M1-4 | **モデルレジストリ & ライセンスポリシー解決器** | `src/music2midi/registry.py` | `commercial_safe` 指定時に非商用/未明記モデル（BS-RoFormer, De-Reverb, LarsNet, ROSVOT 等）が自動で商用安全モデルへフォールバックされ、監査レコードが生成されることを単体テストで検証 |
| M1-5 | デバイス判定・VRAM 解放・キャンセル用トークン・IR キャッシュストア | `src/music2midi/utils/device.py`, `cache.py` | ジョブ ID 生成（音声ハッシュ＋設定ハッシュ）、IR 保存・復元、Drive パス切替の単体テスト通過 |

### Milestone 2: Stage 1 (前処理) & Stage 2 (グローバル音楽構造解析)
**目的**: 任意の音声形式を正規化・チューニング補正し、高精度な可変テンポマップ・拍子・キーを抽出する。

| ID | タスク | 主な作成ファイル | 完了条件 (DoD) |
| :--- | :--- | :--- | :--- |
| M2-1 | 音声デコード・`soxr` リサンプリング・DC除去・LUFS 正規化・無音オフセット計測 | `src/music2midi/utils/audio.py`, `stages/preprocess.py` | WAV/MP3/FLAC を読み込み、オフセットを保持して正規化 WAV を生成 |
| M2-2 | 基準ピッチ（A4=440Hz）偏差推定 & 自動ピッチシフト補正 | `src/music2midi/stages/preprocess.py` | A4=445Hz の合成正弦波から +19.5 セント前後を正しく検出し補正できる単体テスト通過 |
| M2-3 | **Beat This!** アダプタ＋`librosa` フォールバック＋可変テンポマップ平滑化（`constant`/`piecewise`/`expressive`）＋拍子推定 | `src/music2midi/stages/structure.py` | 既知 BPM（固定 120 BPM・途中 120→140 変化）のクリック音源で Beat F1 ≥ 95%・拍子一致を確認 |
| M2-4 | CQT クロマグラムによるグローバルキー推定 | `src/music2midi/stages/structure.py` | 主要長調・短調の和音進行合成音から正しいキーを推定できる単体テスト通過 |

### Milestone 3: Stage 3 (階層型音源分離 & アクティブステム判定)
**目的**: フルミックス音源を高品質に最大 6 ステムへ分離し、無音ステムを除外する。

| ID | タスク | 主な作成ファイル | 完了条件 (DoD) |
| :--- | :--- | :--- | :--- |
| M3-1 | 分離アダプタ抽象化 (`BaseSeparator`) と **`HTDemucs`** (`htdemucs_6s` / `htdemucs_ft` / `htdemucs`) 実装（商用安全） | `src/music2midi/stages/separate.py` | 6ステム WAV 出力、推論後の VRAM 解放を確認 |
| M3-2 | **`audio-separator`** アダプタ（`BS-RoFormer-SW`, `Mel-Band RoFormer`, カスケード分離, De-Reverb）実装 | `src/music2midi/stages/separate.py` | `all` ポリシー時の 2 段階カスケード分離が動作し、`commercial_safe` 時は呼ばれないことを検証 |
| M3-3 | アクティブステム判定（RMS / 有音区間比率フィルタ） | `src/music2midi/stages/separate.py` | 無音・極小ノイズステムが `active=False` となり後段をスキップする単体テスト通過 |

### Milestone 4: Stage 4 (パート別特化型トランスクリプション)
**目的**: 各ステムの特性に合わせた専用採譜アダプタ群を実装する。

| ID | タスク | 主な作成ファイル | 完了条件 (DoD) |
| :--- | :--- | :--- | :--- |
| M4-1 | `BaseTranscriber` 抽象基底クラス & 異常時フォールバックディスパッチャ | `src/music2midi/stages/transcribe/base.py` | 任意の採譜エラー時にフォールバックモデルへ縮退し警告を記録するテスト通過 |
| M4-2 | **Piano**: `Transkun v2` アダプタ（ノート＋ベロシティ＋CC64 ペダル抽出） | `src/music2midi/stages/transcribe/piano.py` | 出力ノート・ペダルが `TrackIR` へ正しく変換されること |
| M4-3 | **Poly (Guitar/Other)**: `Basic Pitch` ONNX アダプタ（TensorFlow 非依存・ピッチベンド抽出） | `src/music2midi/stages/transcribe/poly.py` | ONNX Runtime 経由で推論でき、ピッチベンドが `PitchBendPoint` へ変換されること |
| M4-4 | **Bass**: 低域バンドパス前処理＋音域制限 `Basic Pitch`＋CQT 1オクターブ下エネルギー比較補正＋モノフォニック化 | `src/music2midi/stages/transcribe/bass.py` | オクターブ上誤検出の合成ベース音で正しく基本音へ補正・モノフォニック化される単体テスト通過 |
| M4-5 | **Vocals**: ボーカル音域特化 `Basic Pitch`＋モノフォニック最適化＋`librosa.pyin` 連続 F0 からの滑らかなピッチベンド生成 | `src/music2midi/stages/transcribe/vocal.py` | ビブラート付き単音合成音から適切なノート長とピッチベンドが抽出されるテスト通過 |
| M4-6 | **Drums (商用安全内製エンジン)**: `SpectralDrumTranscriber`（低域 Kick / 中域 Snare / 過渡・減衰長による Closed vs Open HH / ピッチ帯域 Tom / 高域 Crash vs Ride のマルチバンドオンセット分類＋アタック RMS ベロシティ推定） | `src/music2midi/stages/transcribe/drums.py` | 合成 8 ビットドラムパターン（Kick/Snare/CHH/OHH/Crash）で各 GM ノート番号へ高精度分類されるテスト通過 |

### Milestone 5: Stage 5 (音楽的後処理) & Stage 6 (MIDI 出力・Audit・可視化)
**目的**: 生ノートを DAW でそのまま使える音楽的品質へ磨き上げ、SMF・検証音声・Web UI 用データを出力する。

| ID | タスク | 主な作成ファイル | 完了条件 (DoD) |
| :--- | :--- | :--- | :--- |
| M5-1 | 音域クランプ、最小ノート長フィルタ、同音フラグメント結合、重複トリム | `src/music2midi/stages/postprocess.py` | 各種エッジケース（重複・極短・微小ギャップ）の単体テスト全通 |
| M5-2 | **倍音ゴーストノート抑制**（同時オンセット +12/+19/+24 半音 & 低エネルギー比判定） | `src/music2midi/stages/postprocess.py` | 意図的に仕込んだ倍音ゴーストのみ除去され、実和音が残ることを単体テスト検証 |
| M5-3 | **アタック RMS ベロシティ再キャリブレーション** | `src/music2midi/stages/postprocess.py` | 強弱のある合成音源で平坦ベロシティが元の強弱比に復元されることを検証 |
| M5-4 | **適応的クオンタイズ**（可変ビートグリッド上の 16 分 / 3 連符自動判定＋連続強度 $\alpha$＋引き寄せガード） | `src/music2midi/stages/postprocess.py` | 16 分・3 連符・$\alpha=0.0/0.5/1.0$ の各動作が厳密に検証されること |
| M5-5 | **SMF Format 1 構築**（Track 0 メタ、GM 割当、Ch.10 Drums 固定、CC64、RPN ベンドレンジ＆Pitch Bend、個別トラック分割出力） | `src/music2midi/stages/export.py`, `utils/midi.py` | 出力 `.mid` を `mido` / `pretty_midi` で再読込し仕様整合性 100% 検証 |
| M5-6 | **FluidSynth A/B 試聴レンダリング**、`PianoRollPayload` JSON 出力、ピアノロール PNG 描画 | `src/music2midi/stages/export.py` | FluidSynth 未導入環境でも graceful に警告スキップし、導入環境では比較 WAV を生成 |

### Milestone 6: Service Layer・CLI・Colab ノートブック・総合検証
**目的**: ライブラリ API・CLI・Colab 実行体験を仕上げ、自動回帰テストとベンチマークを確立する。

| ID | タスク | 主な作成ファイル | 完了条件 (DoD) |
| :--- | :--- | :--- | :--- |
| M6-1 | `Pipeline` オーケストレータ & `TranscriptionService`（ジョブ管理・進捗イベント・キャンセル・高速 `refine`） | `src/music2midi/pipeline.py`, `service.py` | `refine` の 1 秒未満実行、進捗イベント発火、途中キャンセルの結合テスト通過 |
| M6-2 | CLI 実装（`transcribe`, `refine`, `batch`, `models list/download`, `doctor`） | `src/music2midi/cli.py` | 全サブコマンドの CLI テスト（`CliRunner`）通過 |
| M6-3 | **Google Colab クイックスタート Notebook** 作成（Drive マウント、キャッシュ設定、変換、`refine`、ブラウザ内試聴プレイヤー付き） | `notebooks/colab_quickstart.ipynb` | Notebook JSON 構造が有効で、主要コードセルの構文検証済み |
| M6-4 | 合成マルチトラック E2E 回帰テスト & `mir_eval` ベンチマークスクリプト | `tests/integration/test_e2e_pipeline.py`, `tests/benchmark/eval_mir.py` | 合成フルミックス音源に対する E2E テストと `mir_eval` スコア算出が自動実行可能 |
| M6-5 | `README.md` 整備（クイックスタート、ライセンスポリシー説明、Colab バッジ・手順、アーキテクチャ図） | `README.md` | 第三者が迷わず導入・実行できるドキュメント完備 |

---

## 5. 技術リスクと緩和策

| リスク | 影響度 | 発生要因 | 緩和策 |
| :--- | :--- | :--- | :--- |
| **Colab T4 (16GB) での OOM** | 高 | 分離モデル（RoFormer）と採譜モデルの VRAM 残存・長尺音声一括入力 | `gpu_stage_scope` による厳格な逐次アンロード、T4 自動検出時のチャンクサイズ縮小、FP32 必須レイヤ以外の混合精度管理 |
| **コミュニティ重みの URL 404 / リンク切れ** | 高 | 個人 HF / GitHub アカウント削除（過去に BS-RoFormer-SW 等で実例あり） | モデル URL をハードコードせず外部設定ファイル (`models.yaml`) で管理し、ミラー URL リストおよび自動フォールバック (`htdemucs_6s`) を実装 |
| **Colab での TensorFlow / NumPy 依存衝突** | 高 | `basic-pitch` がデフォルトで TensorFlow を引き込むケース | `onnxruntime` 専用パスを明示し、`pyproject.toml` に TensorFlow を一切含めない。`music2midi doctor` で依存不整合を即検知 |
| **商用ライセンス違反の混入** | 高 | 意図せず非商用モデル（CC BY-NC 等）を業務環境で実行してしまう | `ModelRegistry` に全モデルのライセンス属性を必須登録し、`commercial_safe` 時はダウンロード前にブロック＆自動フォールバック、さらに CI にライセンスゲート単体テストを組み込む |
| **ドラム採譜の商用安全版精度不足** | 中 | Phase 1 の DSP ベース分類が複雑キットで誤分類する可能性 | 分離済み `drums` ステムに適用するため他楽器の干渉がない強みを活かし、帯域別エネルギー比・スペクトル重心・減衰時間のキャリブレーションを合成ドラムキット複数種で自動テスト・チューニングする |
| **元音源と生成 MIDI の微妙な時間ズレ** | 中 | モデルのウィンドウパディングや無音トリムによる遅延 | Stage 1 で開始オフセットを厳密記録し、合成クリック＋ノートテスト音源でオンセット誤差（中央値 < 15ms）を回帰テスト項目に含める |

---

## 6. テスト・検証計画

### 6.1 ローカル開発環境での自動テスト（CI 対象・GPU 不要）
- **ユニットテスト (`tests/unit/`)**:
  - `test_registry.py`: `all` / `commercial_safe` / `strict_commercial` の全切替パターンとフォールバック監査ログ検証
  - `test_preprocess.py`: 正規化、無音オフセット保全、A4 チューニング偏差推定・シフト補正
  - `test_structure.py`: ビート列→可変テンポマップ生成（`constant`/`piecewise`/`expressive`）、拍子推定、キー推定
  - `test_postprocess.py`: 倍音ゴースト抑制、フラグメント結合、重複解消、オクターブ補正、適応クオンタイズ（16分/3連符）
  - `test_drums_dsp.py`: 合成ドラムキット音（Kick/Snare/CHH/OHH/Tom/Crash）の分類 F1 検証
  - `test_export_midi.py`: SMF Format 1 整合性、Ch.10 ドラム、CC64、Pitch Bend、分割出力、`PianoRollPayload` JSON
  - `test_service_cache.py`: IR キャッシュヒット、`refine()` 高速再生成、`ProgressEvent` 順序、`CancellationToken` 中断
- **モック結合テスト (`tests/integration/`)**:
  - 軽量モックまたは合成音声を用い、Stage 1〜6 の全データフローと CLI コマンドを E2E で検証。

### 6.2 Google Colab T4 実機ベンチマーク検証（Phase 1 完了前ゲート）
1. Colab 無料版（NVIDIA T4 16GB）で新規ランタイムを起動し、`notebooks/colab_quickstart.ipynb` を実行。
2. 以下 3 種類の実音源（各 2〜4 分）で変換を実行し、VRAM ピーク・処理時間・聴感品質（FluidSynth A/B ミックス）を記録：
   - 現代ポップス / ロック（ボーカル＋ギター＋ベース＋ドラム＋キーボード）
   - ピアノ主体アンサンブル / バラード
   - テンポ揺れのある生演奏 / アコースティック曲
3. `--license-policy all`（RoFormer 構成）と `--license-policy commercial_safe`（HTDemucs 構成）の両方で完走と `report.json` ライセンス監査出力を確認。
4. `refine` コマンドでクオンタイズ強度を変更し、1 秒未満での再出力を確認。
