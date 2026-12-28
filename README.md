# shiny-octo-guide (`music2midi`)

フルミックス楽曲から DAW でそのまま活用できる高精度マルチトラック MIDI（Vocals / Piano / Bass / Drums / Guitar / Other）を自動生成する Python ライブラリ & CLI プロジェクトです。

## ドキュメント一覧

実装に先立ち、以下の設計ドキュメント（v1.1.0）で要件・システム仕様・実装計画を定義しています。

- **[要件定義書 (`docs/requirements.md`)](./docs/requirements.md)**: プロジェクト確定方針、機能要件（FR-01〜FR-10）、ライセンス分類マトリクス、非機能要件、Web UI 連携用 `TranscriptionService` API 契約、受け入れ基準
- **[システム仕様書 (`docs/specification.md`)](./docs/specification.md)**: 6ステージ・ハイブリッドパイプライン（前処理 → 構造解析 → 音源分離 → 楽器特化型採譜 → 音楽的後処理 → SMF Format 1 生成・品質検証）の詳細アルゴリズム仕様、IR / `PianoRollPayload` / `report.json` スキーマ定義
- **[Phase 1 詳細実装計画書 (`docs/implementation_plan.md`)](./docs/implementation_plan.md)**: Google Colab GPU (T4 16GB) 対応パッケージ戦略（ONNX GPU/CPU 競合防止・TensorFlow 非依存）、VRAM 管理、マイルストーン別 WBS（M1〜M6）、技術リスク緩和策、テスト計画

## 主な設計上の特徴

1. **6ステージ分割統治パイプライン**: 音源分離（`HTDemucs` / `RoFormer`）＋ビート・可変テンポ追跡（`Beat This!`）＋パート別特化採譜（`Transkun v2`, `Basic Pitch` ONNX, 帯域独立マルチバンド `SpectralDrumTranscriber` 等）＋音楽的後処理（倍音ゴースト抑制・アタック RMS ベロシティ補正・適応クオンタイズ）を統合。
2. **商用安全ライセンス管理 (`license_policy="commercial_safe"` 既定)**: モデルレジストリでコードおよび重みのライセンスを厳格に管理し、デフォルトでは MIT / Apache-2.0 / BSD / ISC 系モデルのみで安全に動作（`--license-policy all` で研究・コミュニティ重みを解禁）。
3. **省容量 FLAC 中間表現（IR）キャッシュ & 1秒未満の高速再調整 (`refine`)**: 分離ステムと生ノート IR をキャッシュし、クオンタイズ強度や出力トラックの変更時は再推論なし（1秒未満）で MIDI を再出力。
4. **Google Colab T4 (16GB VRAM) & 将来 Web UI 対応**: ステージ単位の逐次 VRAM 解放により無料版 Colab T4 で完走可能とし、Phase 3 の Web UI をコア無改修で接続できる `TranscriptionService` と `PianoRollPayload` JSON 契約を Phase 1 から提供。