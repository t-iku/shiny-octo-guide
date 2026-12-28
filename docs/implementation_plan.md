# Phase 1 詳細実装計画書 (Implementation Plan)

- **文書バージョン**: 1.1.0
- **対象リポジトリ**: `t-iku/shiny-octo-guide`
- **関連文書**: [システム仕様書](./specification.md) / [要件定義書](./requirements.md)

---

## 1. Phase 1 のゴールとスコープ

Phase 1（目標リリース: `v0.1.0`）では、**Google Colab (T4 GPU 16GB) およびローカル環境でフルミックス楽曲を高精度にマルチトラック MIDI 化できる Python ライブラリ＆CLI** を完成させる。将来の Web UI 接続（Phase 3）および研究用追加モデル統合（Phase 2）を無改修で差し込める基盤を最初から組み込む。

| 区分 | Phase 1 (In Scope: `v0.1.0`) | Phase 2 以降 (Out of Scope / 拡張予定) |
| :--- | :--- | :--- |
| **対象音源** | フルミックス（6ステム分離 / 4ステム高速分離）＋ソロ音源バイパス (`solo-*`) | — |
| **音源分離** | 商用安全標準 **`HTDemucs (htdemucs_6s / htdemucs_ft / htdemucs)`** [MIT] ＋ `all` モード用 `BS-RoFormer-SW` / `Mel-Band RoFormer` カスケード & `De-Reverb` (`audio-separator`) | カスタムアンサンブル分離・De-Reverb モデル拡充 |
| **構造解析** | **`Beat This!`** (MIT) ＋ `librosa` フォールバック、ビートレス音源フォールバック、可変テンポマップ、アウフタクト対応秒↔Tick変換、キー推定 | 深層コード進行モデル（BTC / Chordino 等）統合 |
| **採譜モデル** | **Piano**: `Transkun v2` (MIT)<br>**Guitar/Other**: `Basic Pitch` ONNX (Apache-2.0)<br>**Bass**: 低域バンドパス＋`Basic Pitch`＋CQTオクターブ補正＋モノフォニック化<br>**Vocals**: ボーカル特化 `Basic Pitch`＋`librosa.pyin` F0 ピッチベンド<br>**Drums**: 内製商用安全 `SpectralDrumTranscriber`（帯域独立・同時打点対応＋Hi-Hatチョーク, MIT） | **Drums**: `LarsNet` (CC BY-NC) 5-stem プラグイン<br>**Vocals**: `ROSVOT` / `SOME` + `RMVPE` / `FCPE` プラグイン<br>**Multi**: `YourMT3+` (GPL-3.0) プラグイン |
| **後処理・IR** | 全後処理フィルタ、クオンタイズ後破綻防止ガード、FLAC省容量 IR キャッシュ（上流設定分離ハッシュ＋LRU管理）、1秒未満 `refine` | 学習済みベロシティ補正モデル・スコア整形 |
| **出力・検証** | SMF Format 1（ポリフォニック Pitch Bend 競合制御・リセット・同Tick決定論ソート）、パート別分割 MIDI、`report.json`、`PianoRollPayload` JSON、FluidSynth A/B 試聴 WAV | MusicXML / 楽譜レンダリング |
| **UI / 配布** | CLI (`music2midi`), `TranscriptionService` API, **Colab クイックスタート Notebook** | FastAPI + Web ピアノロール UI / Gradio UI (Phase 3) |

---

## 2. アーキテクチャ & コンポーネント設計

### 2.1 モジュール依存関係と Web UI レディ構造

```mermaid
flowchart LR
    CLI["CLI Layer\n(cli.py / Typer + Rich)"] --> SVC["Service Layer\n(service.py / TranscriptionService)"]
    NB["Colab Notebook\n(Python API)"] --> SVC
    WebUI["Future Web UI\n(Phase 3: FastAPI / Gradio)"] -. "同一インターフェースで接続" .-> SVC

    SVC --> PIPE["Pipeline Orchestrator\n(pipeline.py)"]
    SVC --> CACHE["IR Cache & Job Store\n(cache.py / FLAC + LRU)"]

    PIPE --> REG["Model Registry &\nLicense Resolver\n(registry.py + models.yaml)"]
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
    participant GPU as GPU Stages (S1-S4)
    participant CPU as CPU Stages (S5-S6)

    Caller->>Svc: transcribe(audio, output_midi, config, on_progress, cancel_token)
    Svc->>Reg: resolve_models(config, license_policy)
    Reg-->>Svc: ResolvedPlan (with fallback log & license audit)
    Svc->>Cache: lookup_or_create_job(audio_sha256, upstream_s1_s4_hash)

    alt キャッシュ未ヒット (初回推論)
        Svc->>GPU: Stage 1-4 逐次実行 (各モデル終了時にVRAM解放)
        loop 各ステージ・チャンク境界
            GPU-->>Caller: on_progress(ProgressEvent)
            GPU->>GPU: cancel_token.raise_if_cancelled()
        end
        GPU->>Cache: IR保存 (structure.json, stems/*.flac, raw_transcription/*.json)
    else キャッシュヒット (後処理設定のみ変更時も含む)
        Cache-->>Svc: 既存 IR を即座にロード
    end

    Svc->>CPU: Stage 5 (Postprocess) + Stage 6 (Export MIDI / PianoRoll JSON / Audit)
    CPU-->>Caller: TranscriptionResult (job_id, artifacts, report)

    Note over Caller,CPU: パラメータ再調整 (refine)
    Caller->>Svc: refine(job_id_or_audio, output_midi, new_postprocess_config)
    Svc->>Cache: load_ir(job_id_or_audio)
    Svc->>CPU: Stage 5-6 のみ再実行 (< 1秒)
    CPU-->>Caller: 更新済み TranscriptionResult
```

---

## 3. Google Colab GPU 対応 & 依存関係戦略

### 3.1 `pyproject.toml` の extras 設計（ONNX 競合・PyTorch 上書き防止）
1. **Colab プリインストール PyTorch 保護**: Colab 向け `[colab]` extra には `torch` / `torchaudio` を含めず、ランタイム既存の CUDA 対応 PyTorch をそのまま利用する。
2. **`onnxruntime` vs `onnxruntime-gpu` 名前空間衝突の回避**: 両パッケージを同一環境に同時導入すると `CUDAExecutionProvider` が消失または破損するため、**ベース `dependencies` にはどちらも含めず**、`[cpu]` と `[colab]`/`[gpu]` で排他的に分離する（`audio-separator` も同様に `[cpu]` / `[gpu]` extra を使い分ける）。
3. **CLI エントリポイント登録**: `[project.scripts]` に `music2midi` コマンドを定義する。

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
]

[project.scripts]
music2midi = "music2midi.cli:app"

[project.optional-dependencies]
# CPU 環境向け（GPU なしローカル検証・CI 用）
cpu = [
    "onnxruntime>=1.18",
    "demucs>=4.0.1",
    "audio-separator[cpu]>=0.25",
    "beat_this @ git+https://github.com/CPJKU/beat_this.git",
    "transkun>=2.0.1",
    "basic-pitch>=0.4.0",
    "matplotlib>=3.8",
]
# Google Colab GPU 向け（プリインストール済み torch/torchaudio を活かす）
colab = [
    "onnxruntime-gpu>=1.18",
    "demucs>=4.0.1",
    "audio-separator[gpu]>=0.25",
    "beat_this @ git+https://github.com/CPJKU/beat_this.git",
    "transkun>=2.0.1",
    "basic-pitch>=0.4.0",
    "matplotlib>=3.8",
]
# ローカル CUDA GPU 環境向け（PyTorch + GPU 推論一式）
gpu = [
    "torch>=2.2",
    "torchaudio>=2.2",
    "music2midi[colab]",
]
# 試聴レンダリング・定量ベンチマーク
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
> **TensorFlow 非依存とリビジョン固定の徹底**
> - `basic-pitch` は実行時に `basic_pitch.ICASSP_2022_MODEL_PATH`（`.onnx` モデル）を `onnxruntime.InferenceSession` で直接ロードする軽量ラッパーを実装し、TensorFlow が未導入でも確実に動作させる（プラットフォーム別 wheel が `tensorflow` を推移的依存として要求する場合は M1-1 で依存解決設定 / `uv` override により除外し、`music2midi doctor` で検証する）。
> - GitHub 配布パッケージ（`beat_this` 等）は M1-1 で検証済みコミット SHA または公式タグへ固定する。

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
           elif device == "mps" and hasattr(torch, "mps") and torch.mps.is_available():
               torch.mps.empty_cache()
   ```
2. **VRAM 容量に応じた自動チューニング**:
   - `torch.cuda.get_device_properties(0).total_memory` を参照し、16GB 以下（T4）の場合は分離チャンクサイズ・バッチサイズを省メモリプロファイル（ピーク ≤ 10 GB）に自動調整、24GB 以上（L4 / A100）ではバッチサイズを拡大して高速化する。
3. **Google Drive キャッシュ永続化 & FLAC 省容量化**:
   - 環境変数 `MUSIC2MIDI_CACHE_DIR` / `MUSIC2MIDI_MODEL_DIR` に対応し、分離ステムは 16-bit FLAC で保存することで Google Drive 無料枠（15 GB）でも多数の楽曲をキャッシュ可能にする。

---

## 4. マイルストーン別 実装タスク分解 (WBS)

### Milestone 1: プロジェクト基盤・スキーマ・ライセンスレジストリ
**目的**: アプリ全体の骨格、設定体系、Web UI 用データ契約、商用安全フォールバック解決エンジンを確立する。

| ID | タスク | 主な作成ファイル | 完了条件 (DoD) |
| :--- | :--- | :--- | :--- |
| M1-1 | `pyproject.toml`（`[cpu]`/`[colab]`/`[gpu]` 分離・CLI scripts 登録）・パッケージ雛形・`ruff`/`mypy`/`pytest` 設定 | `pyproject.toml`, `src/music2midi/__init__.py`, `exceptions.py` | `pytest`, `ruff check`, `mypy` が初期状態で通過し、`onnxruntime` 重複導入がないこと |
| M1-2 | 中間表現 (`TrackIR`, `BeatGrid`)・イベント・レポート・`PianoRollPayload` の Pydantic スキーマ定義 | `src/music2midi/schemas/ir.py`, `events.py`, `pianoroll.py`, `report.py` | `NoteEvent` 長さ検証等のバリデータを含む全スキーマの JSON 往復シリアライズテスト通過 |
| M1-3 | 設定・プリセット管理（`fast`, `balanced`, `ultra`, `solo-piano/vocal/guitar/bass/drums/other`） | `src/music2midi/config.py`, `configs/presets/*.yaml` | デフォルト `license_policy="commercial_safe"` での YAML ロード・CLI オーバーライド・バリデーション動作 |
| M1-4 | **モデルレジストリ & ライセンスポリシー解決器**（ミラー URL & SHA-256 管理） | `src/music2midi/registry.py`, `configs/models.yaml` | `commercial_safe` 時に非商用/未明記モデルが自動で商用安全モデルへフォールバックされ、`strict_commercial` 時は `LicensePolicyViolationError` を送出することを単体テストで検証 |
| M1-5 | デバイス判定・VRAM 解放・スレッドセーフ `CancellationToken`・FLAC 省容量 IR キャッシュストア | `src/music2midi/utils/device.py`, `cache.py` | Stage 1〜4 上流設定分離ハッシュによるジョブ ID 生成、16-bit FLAC ステム保存・復元、LRU 容量上限削除、Drive パス切替の単体テスト通過 |

### Milestone 2: Stage 1 (前処理) & Stage 2 (グローバル音楽構造解析)
**目的**: 任意の音声形式をタイムラインずれなく正規化・チューニング補正し、高精度な可変テンポマップ・拍子・キーを抽出する。

| ID | タスク | 主な作成ファイル | 完了条件 (DoD) |
| :--- | :--- | :--- | :--- |
| M2-1 | 音声デコード・チャンネル正規化（Mono/5.1ch対応）・`soxr` リサンプリング・DC除去・極短/無音ガード付き LUFS 正規化 | `src/music2midi/utils/audio.py`, `stages/preprocess.py` | `<0.4s` 極短音・完全無音・マルチチャンネルでもクラッシュせず、波形先頭 `t=0.0s` を維持して正規化できること |
| M2-2 | 基準ピッチ（A4=440Hz）偏差推定 & **時間長不変ピッチシフト補正** (`auto_shift`) | `src/music2midi/stages/preprocess.py` | A4=445Hz の合成音から +19.5 セント前後を検出し、補正前後でサンプル数が 1 サンプルも変化しないことを単体テストで検証 |
| M2-3 | **Beat This!** アダプタ＋`librosa` フォールバック＋ビートレス音源フォールバック＋可変テンポマップ＋アウフタクト対応 秒↔Tick 変換＋拍子推定（3連符比率判定含む） | `src/music2midi/stages/structure.py`, `utils/midi.py` | 固定/可変 BPM クリック音で Beat F1 ≥ 95%、アウフタクト音源および `<4` 拍音源で負の Tick が一切発生しないことを検証 |
| M2-4 | CQT クロマグラムによるグローバルキー・概略コード推定 | `src/music2midi/stages/structure.py` | 主要長調・短調の和音進行合成音から正しいキーを推定できる単体テスト通過 |

### Milestone 3: Stage 3 (階層型音源分離 & アクティブステム判定)
**目的**: フルミックス音源を高品質に分離し、無音ステムおよびカスケード残差ステムを適切に処理する。

| ID | タスク | 主な作成ファイル | 完了条件 (DoD) |
| :--- | :--- | :--- | :--- |
| M3-1 | 分離アダプタ抽象化 (`BaseSeparator`) と **`HTDemucs`** (`htdemucs_6s` / `htdemucs_ft` / `htdemucs` 4s) 実装（商用安全） | `src/music2midi/stages/separate.py` | 6ステム/4ステム出力、`ultra` カスケード時の2段目残差 `vocals` 破棄、推論後の VRAM 解放を確認 |
| M3-2 | **`audio-separator`** アダプタ（`BS-RoFormer-SW`, `Mel-Band RoFormer`, カスケード分離, De-Reverb）実装 | `src/music2midi/stages/separate.py` | `all` ポリシー時の 2 段階カスケード分離が動作し、`commercial_safe` 時は一切ロードされないことを検証 |
| M3-3 | アクティブステム判定（RMS / 有音区間比率フィルタ）と全ステム無音時の安全終了 | `src/music2midi/stages/separate.py` | 無音ステムが `active=False` でスキップされ、全無音時も有効な空 SMF が出力される単体テスト通過 |

### Milestone 4: Stage 4 (パート別特化型トランスクリプション)
**目的**: 各ステムの特性に合わせた専用採譜アダプタ群と長尺チャンク境界結合を実装する。

| ID | タスク | 主な作成ファイル | 完了条件 (DoD) |
| :--- | :--- | :--- | :--- |
| M4-1 | `BaseTranscriber` 抽象基底クラス、スライディングウィンドウ境界結合（`t_mid` 分割・横断ノート結合・CC64継承）、異常時フォールバック | `src/music2midi/stages/transcribe/base.py` | チャンク境界を跨ぐ持続ノートが二重化せず結合され、エラー時にフォールバックモデルへ縮退するテスト通過 |
| M4-2 | **Piano**: `Transkun v2` アダプタ（ノート＋ベロシティ＋CC64 ペダル抽出） | `src/music2midi/stages/transcribe/piano.py` | 出力ノート・ペダルが `TrackIR` へ正しく変換されること |
| M4-3 | **Poly (Guitar/Other)**: `Basic Pitch` ONNX アダプタ（TensorFlow 非依存・相対時刻 `PitchBendPoint` 抽出） | `src/music2midi/stages/transcribe/poly.py` | ONNX Runtime 直接推論が動作し、ピッチベンドが `rel_time_sec` 基準で変換されること |
| M4-4 | **Bass**: 低域バンドパス前処理＋音域制限 `Basic Pitch`＋CQT 1オクターブ下エネルギー比較補正＋モノフォニック化 | `src/music2midi/stages/transcribe/bass.py` | オクターブ上誤検出の合成ベース音で正しく基本音へ補正・モノフォニック化される単体テスト通過 |
| M4-5 | **Vocals**: ボーカル音域特化 `Basic Pitch`＋モノフォニック最適化＋`librosa.pyin` 連続 F0 からのピッチベンド生成 | `src/music2midi/stages/transcribe/vocal.py` | ビブラート付き単音合成音から適切なノート長とピッチベンドが抽出されるテスト通過 |
| M4-6 | **Drums (商用安全内製エンジン)**: `SpectralDrumTranscriber`（3帯域独立オンセット検出による同時打点対応、Snare vs Tom 平坦度/F0分類、Closed vs Open HH 減衰分類＋Hi-Hatチョーク、Crash vs Ride 分類、アタック RMS ベロシティ） | `src/music2midi/stages/transcribe/drums.py` | Kick+HH 同時打点および Open→Closed HH チョークを含む合成ドラムパターンで各 GM ノート番号へ高精度分類されるテスト通過 |

### Milestone 5: Stage 5 (音楽的後処理) & Stage 6 (MIDI 出力・Audit・可視化)
**目的**: 生ノートを DAW で破綻なく使える音楽的品質へ磨き上げ、SMF・検証音声・Web UI 用データを出力する。

| ID | タスク | 主な作成ファイル | 完了条件 (DoD) |
| :--- | :--- | :--- | :--- |
| M5-1 | 音域クランプ、最小ノート長フィルタ、同音フラグメント結合、重複トリム | `src/music2midi/stages/postprocess.py` | 各種エッジケース（重複・極短・微小ギャップ）の単体テスト全通 |
| M5-2 | **倍音ゴーストノート抑制**（同時オンセット +12/+19/+24 半音 & 低エネルギー比判定、Piano 保護） | `src/music2midi/stages/postprocess.py` | 意図的に仕込んだ倍音ゴーストのみ除去され、実和音が残ることを単体テスト検証 |
| M5-3 | **アタック RMS ベロシティ再キャリブレーション** | `src/music2midi/stages/postprocess.py` | 強弱のある合成音源で平坦ベロシティが元の強弱比に復元されることを検証 |
| M5-4 | **適応的クオンタイズ & 事後破綻防止ガード**（16分/3連符自動判定、連続強度 $\alpha$、`rel_time_sec` ベンド伸縮、最小 Tick 長保証、Tick 空間再重複トリム） | `src/music2midi/stages/postprocess.py` | クオンタイズ後にゼロ長ノートや同一ピッチ重複が 0 件であることが厳密に検証されること |
| M5-5 | **SMF Format 1 構築**（Track 0 メタ、既定 GM1 割当、Ch.10 Drums 固定、CC64、**ポリフォニック Pitch Bend 競合制御 (`monophonic_only`) & Note-Off ベンドリセット (`0`)**、**同一 Tick 決定論的イベント整列**、分割出力） | `src/music2midi/stages/export.py`, `utils/midi.py` | 和音発音中のベンド汚染がないこと、ベンド後ノートにピッチずれが残らないこと、`mido`/`pretty_midi` 再読込 100% 整合を検証 |
| M5-6 | **FluidSynth A/B 試聴レンダリング**（SoundFont 自動探索付き）、`PianoRollPayload` JSON 出力、ピアノロール PNG 描画 | `src/music2midi/stages/export.py` | FluidSynth 未導入環境でも graceful に警告スキップし、導入環境では比較 WAV を生成 |

### Milestone 6: Service Layer・CLI・Colab ノートブック・総合検証
**目的**: ライブラリ API・CLI・Colab 実行体験を仕上げ、自動回帰テストとベンチマークを確立する。

| ID | タスク | 主な作成ファイル | 完了条件 (DoD) |
| :--- | :--- | :--- | :--- |
| M6-1 | `Pipeline` オーケストレータ & `TranscriptionService`（統一 API: `transcribe`, `refine`, `get_job`, `get_job_artifacts`, `get_pianoroll_payload`, `list_jobs`, `delete_job`） | `src/music2midi/pipeline.py`, `service.py` | `refine` の 1 秒未満実行、進捗イベント発火、別スレッドからの `CancellationToken` 中断の結合テスト通過 |
| M6-2 | CLI 実装（`transcribe`, `refine`, `batch`, `models list/download`, `cache list/clean`, `doctor`） | `src/music2midi/cli.py` | 全サブコマンドの CLI テスト（`CliRunner`）通過 |
| M6-3 | **Google Colab クイックスタート Notebook** 作成（Drive マウント、キャッシュ設定、変換、`refine`、ブラウザ内試聴プレイヤー付き） | `notebooks/colab_quickstart.ipynb` | Notebook JSON 構造が有効で、主要コードセルの構文検証済み |
| M6-4 | 合成マルチトラック E2E 回帰テスト & `mir_eval` ベンチマークスクリプト | `tests/integration/test_e2e_pipeline.py`, `tests/benchmark/eval_mir.py` | 合成フルミックス音源に対する E2E テストと `mir_eval` スコア算出が自動実行可能 |
| M6-5 | `README.md` 最終整備（クイックスタート、ライセンスポリシー説明、Colab バッジ・手順、アーキテクチャ図） | `README.md` | 第三者が迷わず導入・実行できるドキュメント完備 |

---

## 5. 技術リスクと緩和策

| リスク | 影響度 | 発生要因 | 緩和策 |
| :--- | :--- | :--- | :--- |
| **Colab T4 (16GB) での OOM** | 高 | 分離モデル（RoFormer/Demucs）と採譜モデルの VRAM 残存・長尺音声一括入力 | `gpu_stage_scope` による厳格な逐次アンロード、T4 自動検出時のチャンクサイズ縮小、ピーク VRAM ≤ 10 GB 制限 |
| **`onnxruntime` と `onnxruntime-gpu` の競合** | 高 | ベース依存に CPU 版 `onnxruntime` を含めると GPU 版が上書きされ CUDA 推論不能になる | `pyproject.toml` でベース依存から除外し `[cpu]` と `[colab]`/`[gpu]` を排他分離。`music2midi doctor` で `CUDAExecutionProvider` を診断 |
| **Colab での TensorFlow / NumPy 依存衝突** | 高 | `basic-pitch` がデフォルト経路で TensorFlow をインポートするケース | `.onnx` モデルパスを `onnxruntime` で直接ロードし TensorFlow 非依存化。CI で `tensorflow` 未導入環境テストを強制 |
| **Google Drive 無料枠 (15GB) のキャッシュ枯渇** | 中〜高 | 非圧縮 float32 WAV で6ステム保存すると1曲あたり 500MB〜1GB 消費する | 分離ステムをデフォルト **16-bit 可逆 `FLAC`** で保存（約75%削減）、`preprocessed.wav` 破棄、`max_cache_size_gb` LRU 自動削除を実装 |
| **ポリフォニック MIDI Pitch Bend の和音崩壊** | 高 | SMF の Pitch Bend はチャンネル全体へ作用するため、ギター和音等で1音のベンドが全音を狂わせる | `poly_bend_policy="monophonic_only"` を既定とし単音区間のみベンド出力、さらに `note_off` 時に必ず Pitch Bend Reset (`0`) を送出 |
| **コミュニティ重みの URL 404 / リンク切れ** | 高 | 個人 HF / GitHub アカウント削除（過去に BS-RoFormer-SW 等で実例あり） | モデル URL と SHA-256 を `configs/models.yaml` で管理し、ミラー URL リストおよび `htdemucs_6s` への自動フォールバックを実装 |
| **商用ライセンス違反の混入** | 高 | 意図せず非商用モデル（CC BY-NC 等）を業務環境で実行してしまう | デフォルトを `license_policy="commercial_safe"` とし、ダウンロード前にブロック＆自動フォールバック、CI にライセンスゲート単体テストを組み込む |
| **元音源と生成 MIDI の時間軸ドリフト** | 中 | 無音波形トリムやリサンプリング式ピッチシフトによる再生長変化 | 波形トリム禁止（`t=0.0s` 固定）、サンプル数厳密保持ピッチシフト、アウフタクト対応 Tick 変換を採用し、オンセット誤差 < 15ms を回帰検証 |

---

## 6. テスト・検証計画

### 6.1 ローカル開発環境での自動テスト（CI 対象・GPU 不要）
- **ユニットテスト (`tests/unit/`)**:
  - `test_registry.py`: `commercial_safe`（既定）/ `strict_commercial` / `all` の全切替パターンとフォールバック監査ログ検証
  - `test_preprocess.py`: チャンネル正規化、`<0.4s` 極短音・無音ガード、`t=0.0s` 時間軸保全、A4 チューニング偏差推定とサンプル長不変ピッチシフト検証
  - `test_structure.py`: ビート列→可変テンポマップ生成、ビートレス（`<4` 拍）フォールバック、アウフタクト秒↔Tick 非負変換、3連符比率を含む拍子推定、キー推定
  - `test_drums_dsp.py`: 合成ドラムキット音（**Kick+HH 同時打点**、Open→Closed HH チョーク、Snare vs Tom 分類、Crash vs Ride 分類）の F1 検証
  - `test_postprocess.py`: 倍音ゴースト抑制、フラグメント結合、オクターブ補正、適応クオンタイズ後のゼロ長防止・`rel_time_sec` ベンド伸縮・再重複トリム検証
  - `test_export_midi.py`: SMF Format 1 整合性、Ch.10 ドラム、CC64、**和音区間 Pitch Bend 抑制 & Note-Off ベンドリセット (`0`)**、同一 Tick イベント順序、分割出力、`PianoRollPayload` JSON
  - `test_service_cache.py`: 上流設定分離ハッシュによる IR キャッシュヒット、FLAC ステム保存と LRU 削除、`refine()` 1秒未満再生成、`ProgressEvent` 順序、別スレッドからの `CancellationToken` 中断
- **モック結合テスト (`tests/integration/`)**:
  - 軽量モックおよび合成マルチトラック音声を用い、Stage 1〜6 の全データフローと CLI 全サブコマンドを E2E で検証。

### 6.2 Google Colab T4 実機ベンチマーク検証（Phase 1 完了前ゲート）
1. Colab 無料版（NVIDIA T4 16GB）で新規ランタイムを起動し、`notebooks/colab_quickstart.ipynb` を実行。
2. 以下 3 種類の実音源（各 2〜4 分）で変換を実行し、VRAM ピーク（≤ 10 GB）・処理時間・聴感品質（FluidSynth A/B ミックス）を記録：
   - 現代ポップス / ロック（ボーカル＋ギター＋ベース＋ドラム＋キーボード）
   - ピアノ主体アンサンブル / バラード
   - テンポ揺れ・アウフタクトのある生演奏 / アコースティック曲
3. `--license-policy commercial_safe`（既定・HTDemucs 構成）と `--license-policy all`（RoFormer 構成）の両方で完走と `report.json` ライセンス監査出力を確認。
4. `refine` コマンドでクオンタイズ強度を変更し、1 秒未満での再出力を確認。
