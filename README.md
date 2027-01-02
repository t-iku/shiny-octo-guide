# shiny-octo-guide (`music2midi`)

フルミックス楽曲から DAW でそのまま活用できる高精度マルチトラック MIDI（Vocals / Piano / Bass / Drums / Guitar / Other）を自動生成する Python ライブラリ & CLI（`v0.1.0`）です。

## 特徴

1. **6ステージ・ハイブリッドパイプライン**: 前処理（無音/極短ガード・時間長不変チューニング補正）→ 構造解析（`Beat This!` / `librosa`、可変テンポ、アウフタクト対応）→ 階層型音源分離（`HTDemucs` / `RoFormer` カスケード）→ 楽器特化型採譜（`Transkun v2`, TensorFlow 非依存 `Basic Pitch` ONNX, 内製マルチバンド `SpectralDrumTranscriber`）→ 音楽的後処理（倍音ゴースト抑制・RMS ベロシティ再補正・適応クオンタイズ）→ SMF Format 1 出力（Pitch Bend 競合制御・リセット・同 Tick 決定論ソート・FluidSynth A/B 試聴）。
2. **商用安全ライセンス管理 (`license_policy="commercial_safe"` 既定)**: `configs/models.yaml` レジストリでコードおよび重みライセンスを管理し、デフォルトでは MIT / Apache-2.0 / ISC 系モデルのみで安全に動作します（`strict_commercial` で違反時例外停止、`all` で研究・コミュニティ重みを解禁）。
3. **省容量 FLAC 中間表現（IR）キャッシュ & 1秒未満の再調整 (`refine`)**: 分離ステムを 16-bit FLAC で保存し、クオンタイズ強度・トラック選択・テンポモードの変更時は再推論なし（1秒未満）で MIDI を再出力します。
4. **Web UI レディ Service API & Colab T4 対応**: `print()` 非依存の `TranscriptionService`、`CancellationToken`、`ProgressEvent`、`PianoRollPayload` JSON 契約を備え、無料版 Google Colab T4 (16GB VRAM) で完走できるよう逐次 VRAM 解放を行います。

## アーキテクチャ

```mermaid
flowchart LR
    Input["入力音源 (WAV/FLAC/MP3/M4A/OGG/AAC)"] --> S1["Stage 1: 前処理・チューニング補正"]
    S1 --> S2["Stage 2: ビート・可変テンポ・キー解析"]
    S1 --> S3["Stage 3: 階層型音源分離"]
    S3 --> S4["Stage 4: 楽器特化採譜 (チャンク結合)"]
    S2 --> IR["FLAC IR Cache"]
    S4 --> IR
    IR --> S5["Stage 5: 後処理・適応クオンタイズ"]
    S5 --> S6["Stage 6: SMF Format 1 / PianoRoll JSON / Audit WAV"]
```

## インストール

### 1. システム依存ツール
```bash
sudo apt-get update && sudo apt-get install -y ffmpeg fluidsynth fluid-soundfont-gm
```

### 2. Python パッケージ（環境別に排他 extras を選択）

> `onnxruntime` と `onnxruntime-gpu` の競合を避けるため、ベース依存には含めていません。

- **CPU / ローカル検証**: `pip install -e ".[cpu,audit,dev]"`
- **Google Colab GPU**（プリインストール済み CUDA PyTorch を保護）: `pip install ".[colab,audit]"`
- **ローカル CUDA GPU 一式**: `pip install -e ".[gpu,audit]"`

## クイックスタート

### CLI (`music2midi`)
```bash
# 環境診断（GPU/VRAM・ONNX ExecutionProvider・FFmpeg・FluidSynth・TensorFlow 非混入）
music2midi doctor

# モデルレジストリとライセンス一覧
music2midi models list

# フルミックス変換（商用安全既定）
music2midi transcribe input.wav -o output.mid --preset balanced

# 音楽理論補正（Step 1: 和声・コード境界濁り除去 / Step 2: 楽器物理制約 / Step 3: グルーヴ・音価整形）を任意選択
music2midi transcribe input.wav -o output_theory.mid --preset balanced --theory-steps 1,2,3
music2midi transcribe input.wav -o output_harmony.mid --preset balanced --theory-step1 --theory-step2

# 研究/個人利用向け最高精度モード（RoFormer + De-Reverb + A/B 試聴 WAV）
music2midi transcribe input.flac -o output.mid --preset ultra --license-policy all --render-audit

# ソロ楽器バイパス
music2midi transcribe piano.wav -o piano.mid --preset solo-piano

# 中間出力（前処理WAV / 構造解析JSON / 分離ステム / 生採譜IR・MIDI / 理論補正前後MIDI）を書き出し
music2midi transcribe input.wav -o output.mid --preset balanced --theory-steps all --save-intermediates
music2midi transcribe input.wav -o output.mid --intermediates-dir ./debug_intermediates

# IR キャッシュを使った高速再調整（< 1 秒、再推論なしで音楽理論補正の ON/OFF 聴き比べが可能）
music2midi refine input.wav -o output_tight.mid --quantize 0.85 --theory-steps all --tracks piano,bass,drums
music2midi refine input.wav -o output_tight.mid --theory-steps all --save-intermediates

# フォルダ一括処理・キャッシュ管理
music2midi batch ./audio_dir --out-dir ./midi_dir --theory-steps 1,2 --continue-on-error
music2midi cache list
music2midi cache clean --max-gb 5.0
```

### Python Service API
```python
from pathlib import Path
from music2midi import PipelineConfig, PostProcessConfig, TheoryConfig, TranscriptionService

config = PipelineConfig.from_preset("balanced", license_policy="commercial_safe")
service = TranscriptionService()

result = service.transcribe(
    audio_path=Path("song.wav"),
    output_midi=Path("song.mid"),
    config=config,
    on_progress=lambda ev: print(f"[{ev.stage}] {ev.progress:.0%} {ev.message}"),
)

refined = service.refine(
    job_id_or_audio=result.job_id,
    output_midi=Path("song_tight.mid"),
    postprocess_config=PostProcessConfig(
        quantize_strength=0.85,
        theory=TheoryConfig(step1_harmony=True, step2_idiom=True, step3_groove=True),
    ),
    enabled_tracks=["piano", "bass", "drums"],
)
pianoroll = service.get_pianoroll_payload(result.job_id)
```

### Google Colab クイックスタート
用途に応じて以下の 2 種類のノートブックから選択し、Google Colab でランタイムを **GPU (T4 以上)** に設定して上から順に実行してください。

- **Python API 呼び出し版**: [`notebooks/colab_quickstart_python.ipynb`](./notebooks/colab_quickstart_python.ipynb)（`TranscriptionService` / `PipelineConfig` を直接呼び出す構成）
- **CLI コマンド実行版**: [`notebooks/colab_quickstart_cli.ipynb`](./notebooks/colab_quickstart_cli.ipynb)（`!music2midi transcribe` / `refine` 等のコマンドを実行する構成）

## 設計ドキュメント
- **[要件定義書 (`docs/requirements.md`)](./docs/requirements.md)**
- **[システム仕様書 (`docs/specification.md`)](./docs/specification.md)**
- **[Phase 1 詳細実装計画書 (`docs/implementation_plan.md`)](./docs/implementation_plan.md)**

## 開発・検証
```bash
pytest --cov=music2midi --cov-report=term-missing
ruff check src tests
mypy src/music2midi
```