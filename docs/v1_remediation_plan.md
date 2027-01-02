# music2midi v0.1.0 → v1.0.0 指摘事項の実装評価および修正手順書

- **文書バージョン**: 1.0.0
- **対象リポジトリ**: `t-iku/shiny-octo-guide` @ `5ed4138`
- **評価対象レビュー**: `v1_performance_review.md`
- **関連文書**: [要件定義書](./requirements.md) / [システム仕様書](./specification.md) / [Phase 1 実装計画書](./implementation_plan.md)

---

## 1. 実装評価サマリ

`v1_performance_review.md` の全指摘事項を現行コード（`@ 5ed4138`）と突き合わせて精査した結果、**全ての指摘事項が現行実装に実在する妥当な問題**であることを確認した。加えて、コード精査の過程で以下の**設計上の重要注意点および追加発見事項**を抽出した。

| 区分 | 指摘内容 | 妥当性 | 精査で判明した補足・追加発見事項 |
| :--- | :--- | :--- | :--- |
| **P0-1** | `piecewise` テンポマップの拍ずれ | **妥当（最重要）** | 「表示用テンポと Tick 写像の分離」は DAW 再生時の音声-MIDI 同期を崩すため NG。SMF の `set_tempo` 自体がノット間で正確な Tick を刻む**ドリフト許容値付きの区間厳密写像**にすべき。 |
| **P0-2** | ドラムのチャンク単位統計による感度・ベロシティ変動 | **妥当** | `SpectralDrumTranscriber` だけでなくフォールバックの `SimpleThreeBandDrumTranscriber` も同一の問題を持つ。 |
| **P0-3** | `Transkun` のチャンク毎再ロードと外部分割 | **妥当** | `transcribe_chunk` 内で毎回 `torch.load` ＆ `del model` を実行している。全曲一括処理化時は `cancel_token` チェックと `close()` での確実な VRAM 解放を維持する必要がある。 |
| **P0-4** | Basic Pitch のノート単位中点カット結合 | **妥当** | 内部で 2 秒窓処理済みのため 25 秒外部分割は不要。ただし `cancel_token` と進捗コールバックを `predict_activations` 内の窓ループへ移管する必要がある。 |
| **P0-5** | 定量評価基盤の欠如 | **妥当** | `eval_mir.py` は単一 MIDI ペア比較のみで、非ドラム統合・ドラムクラス無視。NFR-02（MAESTRO ≥ 95%, Slakh ≥ 72%, Beat ≥ 88%）の判定不能。 |
| **P0-6** | キャッシュキーへのバージョン未反映 | **妥当** | `compute_upstream_hash` に `__version__` とステージ別 `ALGO_VERSION` を追加すべき。追加発見: `registry.py:272` の `User-Agent` にも `"0.1.0"` がハードコードされている。 |
| **P1** | ドラム・ベース・ボーカル・分離・前処理・構造・後処理の精度改善 | **妥当** | `configs/` と `src/music2midi/_bundled_configs/` の二重配置があるため、プリセットや `models.yaml` 更新時は両方の同期が必須。 |
| **P2** | 並列化・ONNX バッチ化・セッション共有・ベクトル化・厳格モード・細部修正 | **妥当（要制約配慮）** | **重要**: Stage 2（`beat_this`）と Stage 3（`HTDemucs`）は両方 GPU を使うため、単純並列化すると T4 16GB の VRAM 予算（NFR-01: ≤ 10 GB）を超過する恐れがある。`beat_this` の CPU 実行または非 GPU 処理のみの並列化を検討すべき。また ONNX のバッチ化は `nmp.onnx` の入力テンソル動的バッチ軸対応の事前検証が必要。 |
| **ライセンス** | 学習データ非商用モデルの `commercial_safe: true` 注記 | **妥当（一部既対応）** | `beat_this` の `license_notes` には既に学習データ注記があるが、`transkun_v2` には MAESTRO（CC BY-NC-SA）に関する記載が欠落している。 |

---

## 2. 指摘事項ごとの詳細実装評価

### 2.1 P0: v1.0 までに必ず直すべき問題

#### P0-1: `piecewise` テンポマップで拍がずれる
- **該当箇所**:
  - `src/music2midi/utils/midi.py`: `build_tempo_and_timesig_map`（L216–415、特に `piecewise` 分岐 L349–371 および累積 Tick 再計算 L373–402）
  - `src/music2midi/stages/postprocess.py`: `_finalize_track_ticks`（L470–477、`tk // ppq` を拍インデックスとして扱っている）
  - `src/music2midi/stages/structure.py`: `recompute_beat_grid_tempo`（L246–271）
- **現状評価**:
  - `piecewise` 分岐では小節ごとの中央値 BPM が `tempo_change_threshold_bpm`（既定 `1.5` BPM）以上変化したときだけ `tempo_knots` に追加している。
  - その後の L373–402 で、`anchor_time` 以外のすべてのノットについて `tk_k`（正確な拍 Tick）を無視し、`running_tick += round(dt * prev_bpm / 60 * ppq)` で累積計算しているため、微小なテンポ揺らぎが累積して拍と Tick が乖離する。
- **設計上の注意点**:
  - SMF（Standard MIDI File）では DAW 上の再生時刻が Track 0 の `set_tempo` イベントの積分で決定されるため、「Tick 写像と SMF の `set_tempo` を別物にする」と元音源と MIDI の再生同期が崩れる。
  - **推奨解**: `piecewise` でも各ノット `(t_k, tk_k)` 間の区間 BPM を `exact_bpm = ((tk_end - tk_start) / ppq) * 60.0 / (t_end - t_start)` で逆算し、**連続小節を統合した際の中間拍ドリフトが許容誤差（例: ≤ 10 ms かつ ≤ 1/32 拍）以内なら統合、超えるならノットを打つ**方式（誤差保証付き区分線形テンポマップ）にする。これにより DAW のテンポトラックを簡潔に保ちつつ、全拍のずれを 1/16 拍未満に数学的に保証できる。

#### P0-2: ドラムの検出感度とベロシティがチャンクごとに変動する
- **該当箇所**:
  - `src/music2midi/stages/transcribe/drums.py`: `_detect_band_onsets`（L54–65）、`_map_velocities_percentile`（L97–122）、`SpectralDrumTranscriber.transcribe_chunk`（L187–359）、`SimpleThreeBandDrumTranscriber.transcribe_chunk`（L367–411）
  - `src/music2midi/stages/transcribe/base.py`: `BaseTranscriber.transcribe`（L151–239）
- **現状評価**:
  - 両クラスとも `BaseTranscriber.transcribe()` の 25 秒チャンク分割をそのまま継承しており、静かな区間チャンクではノイズに対して `rel_threshold * odf_peak` が下がり誤検出が増え、ベロシティの `p10/p95` もチャンク内で引き伸ばされる。
  - また、Open HH（46）のチョーク処理（L350–357）もチャンク境界を跨ぐと不整合になる。
  - DSP 処理は VRAM を消費しないため外部分割の必要がなく、曲全体の一括処理にすべきである。

#### P0-3: `Transkun` のチャンク毎再ロードと不要な外部分割
- **該当箇所**:
  - `src/music2midi/stages/transcribe/piano.py`: `TranskunPianoTranscriber.transcribe_chunk`（L67–106）
- **現状評価**:
  - L77–92 でチャンクごとに `pkg_resources.as_file` + `torch.load` + `model.load_state_dict` を実行し、L105 で `del model, x` している。3 分曲（約 9 チャンク）で 9 回重みを再ロードしており、速度・継ぎ目精度ともに致命的なロスが発生している。
  - `Transkun.transcribe(x, discardSecondHalf=False)` は内部でセグメント分割処理を行うため、ステム全体を一括投入し、モデルをインスタンスキャッシュして `close()` で解放する構造へ変更すべき。

#### P0-4: Basic Pitch のノート単位中点カット結合
- **該当箇所**:
  - `src/music2midi/stages/transcribe/base.py`: `stitch_chunk_outputs`（L32–129）、`BaseTranscriber.transcribe`（L151–239）
  - `src/music2midi/stages/transcribe/_basic_pitch_onnx.py`: `BasicPitchOnnxRunner.predict_activations`（L308–362）
- **現状評価**:
  - `BasicPitchOnnxRunner.predict_activations` 自身が既に 2 秒窓（`AUDIO_N_SAMPLES = 43844`, `DEFAULT_OVERLAPPING_FRAMES = 30`）でスライディング推論＋`_unwrap_output` による全フレーム結合を行っている。
  - にもかかわらず `BaseTranscriber.transcribe()` が 25 秒ごとに音声を分割し、デコード後のノートを `stitch_chunk_outputs` で中点カット結合しているため、二重分割＋境界欠落・重複の原因になっている。
  - 全曲一括で `predict_activations` → 1 回だけ `_decode_polyphonic_notes` を呼ぶ構造に改めることで、境界アーティファクトを根絶できる（`cancel_token` と `on_chunk_progress` は `predict_activations` 内の窓ループへ移す）。

#### P0-5: 定量評価基盤の欠如
- **該当箇所**:
  - `tests/benchmark/eval_mir.py`（L1–121）
  - `docs/requirements.md`（NFR-02: L152–160）
- **現状評価**:
  - `eval_mir.py` の `_extract_notes`（L14–28）は `is_drum == False` の全トラックを混ぜてしまい、`drums=True` の場合は `mir_eval.onset.f_measure` でピッチ（ドラムクラス）を無視した全打点オンセット F1 しか測っていない。
  - また、データセット単位の集計・ベロシティ付き評価（`mir_eval.transcription_velocity`）・ダウンビート F1・CI 回帰ゲート機能が存在しない。

#### P0-6: キャッシュキーにコードバージョンが入っていない
- **該当箇所**:
  - `src/music2midi/registry.py`: `compute_upstream_hash`（L301–327）
  - `src/music2midi/__init__.py`: `__version__`（L36）
- **現状評価**:
  - `compute_upstream_hash` には設定値と `resolved_plan.models` のバージョンは含まれるが、`music2midi.__version__` や各ステージ（preprocess / structure / separate / transcribe）のアルゴリズムバージョンが含まれていない。
  - そのため P0-1〜P0-4 や P1 のアルゴリズム修正を行っても、既存 IR キャッシュがヒットして古い誤った結果が返ってしまう。

---

### 2.2 P1: 精度底上げ（モデル・アルゴリズム改善）

1. **ドラム（`src/music2midi/stages/transcribe/drums.py`）**:
   - L223 `e_body < 0.04`、L226 `e_mid < 0.12` が絶対レベル閾値であり、録音・分離ステムのゲインに強く依存する。まずはこれらを相対比または曲全体 RMS 基準へ正規化しつつ、主モデルとして商用安全なニューラル ADT（Magenta Onsets&Frames Drums や E-GMD / Slakh 学習 CRNN の ONNX 化）を導入し、`SpectralDrumTranscriber` をフォールバックへ降格させるのが妥当。
2. **ベース（`src/music2midi/stages/transcribe/bass.py`）**:
   - L146 の `bandpass_filter(mono, sr, low_hz=30.0, high_hz=600.0, order=4)` は Basic Pitch の倍音スタッキングに必要な高次倍音（例: G4 の第2倍音 784 Hz、第3倍音 1176 Hz）を削っている。バンドパスを撤去し、音域制限はデコード時の `pitch_range=(BASS_MIN_MIDI, BASS_MAX_MIDI)` に委ねるべき。
   - L19–70 の `correct_bass_octaves` は単純比 `e_lo / e_hi >= 0.35` であり、低域ブリードで誤って 1 オクターブ下げやすい。サブハーモニック加算（$f_0, 2f_0, 3f_0$ の重み付き和の比較）または単音 F0 トラッカー＋HMM 分割への置換が妥当。
3. **ボーカル（`src/music2midi/stages/transcribe/vocal.py`）**:
   - L218–246 で Basic Pitch（ノート検出）と `librosa.pyin`（F0 ピッチベンド＆空時フォールバック）の 2 系統が混在しており、`pyin` の計算コストも高い。歌声特化 F0 推定器（RMVPE / FCPE 等、重みライセンス確認のうえ `models.yaml` に登録）＋ビブラート対応 HMM ノート分割への一本化が妥当。
4. **分離と被り（`src/music2midi/stages/separate.py`, `configs/presets/*.yaml`）**:
   - `evaluate_stem_activity`（L67–77）は曲全体の RMS と有音率のみで ON/OFF を決めており、局所的な他楽器ブリードを止められない。フレーム単位のステム/ミックスエネルギー比ゲートと、Stage 5 でのトラック間重複ノート除去（同時刻・同音高が `piano` と `other` 等に出た場合に帯域エネルギーが大きい側を残す）が必要。
   - `configs/presets/balanced.yaml` と `configs/presets/ultra.yaml` を比較すると、差分は本当に `cascade_vocal_first: false` vs `true` の 1 行のみ（L19）。`HTDemucsSeparator.separate`（L133–141）も `shifts=1, overlap=0.25` がハードコードされているため、`SeparationConfig` から `shifts` / `overlap` を渡せるようにして `ultra` を差別化すべき。
   - `htdemucs_6s` のピアノステム品質問題は、ベンチマーク基盤（P0-5）整備後に「`mix - (vocals + drums + bass)` を Transkun へ渡す」方式と定量比較して採用可否を決定する。
5. **前処理・構造解析（`src/music2midi/stages/preprocess.py`, `src/music2midi/stages/structure.py`）**:
   - `shift_pitch_preserve_length`（`preprocess.py:97–122`）は `librosa.effects.pitch_shift`（phase vocoder）を使っており、アタックのにじみを招く。高品質リサンプリング（`soxr`）で再生速度ごとシフトしてタイムスタンプを逆スケーリングするか、Basic Pitch 側の周波数ビン/contour 補正で吸収する方式へ切り替えるのが有効。
   - `structure.py:107–156` の `estimate_time_signature` は曲全体で単一の `(num, den)` しか返さず、`recompute_beat_grid_tempo`（L255–256）も `time_signatures[-1]` しか参照していない。変拍子対応にはダウンビート間拍数系列から小節ごとに拍子変化を検出する拡張が必要。
   - `structure.py:159–233` のキー・コード推定はミックスの HPSS クロマに依存している。Stage 3 分離後の和声ステム（`piano + guitar + bass + other`）や Stage 4 採譜ノートを用いた再推定（`theory.py` の `estimate_hybrid_harmony` の活用・統合）が有効。
6. **後処理（`src/music2midi/stages/postprocess.py`, `src/music2midi/stages/transcribe/__init__.py`）**:
   - `_choose_local_grid_subdivisions`（`postprocess.py:297–315`）が `_finalize_track_ticks`（L471–477）内でトラック別・拍別に呼ばれており、ノートが少ない拍で 16 分/3 連の判定が不安定になる。全トラック合算・小節単位でのヒステリシス/HMM 判定へ変更すべき。
   - `recalibrate_velocity_from_audio`（`postprocess.py:193–247`）は L236–237 で `np.min` / `np.max` を使っており外れ値に弱い。パーセンタイル（例: p5〜p95）＋ステムラウドネス基準への変更が必要。
   - `stages/transcribe/__init__.py`（L29–105）の Basic Pitch 閾値（`onset_thresh`, `frame_thresh`, `min_note_len_ms`）はハードコードされている。Slakh 検証セットでのグリッドサーチおよび activation 行列の IR キャッシュ保存（`cache.py` 拡張）により、`refine` で再推論なしに閾値再デコードが可能になる。

---

### 2.3 P2: 処理速度・堅牢性・テスト・ライセンス

1. **Stage 2 と Stage 3 の並列化（`src/music2midi/pipeline.py:438–497`）**:
   - 実装は完全に逐次実行。ただし `beat_this` も `HTDemucs` も GPU を使うため、**同じ GPU 上で無条件並列化すると T4 16GB の VRAM 予算（≤ 10 GB）を超過するリスクがある**。GPU 分離中に CPU で `beat_this`（または librosa / chroma 解析）を並列実行する構成とし、T4 でピーク VRAM を実測してから有効化すること。
2. **Basic Pitch ONNX のバッチ推論（`src/music2midi/stages/transcribe/_basic_pitch_onnx.py:342–350`）**:
   - 現在は 2 秒窓ごとに `x = win[np.newaxis, :, np.newaxis]`（`batch=1`）で `session.run` をループ実行している。`nmp.onnx` の入力 shape の第 0 軸が動的（`None` / symbolic）であることを確認したうえで、`batch_size=16〜32`（CPU は 4〜8）でまとめて推論する。固定軸だった場合は ONNX の動的軸エクスポートまたはバッチ対応チェックによるフォールバックを入れる。
3. **ONNX セッションのトラック間共有（`base.py:238–239`, `poly.py`, `bass.py`, `vocal.py`, `pipeline.py:559–564`）**:
   - `BaseTranscriber.transcribe` の `finally: self.close()` がトラックごとにセッションを破棄しており、`vocals` / `bass` / `guitar` / `other` で同じ `nmp.onnx` を最大 4 回再生成している。`pipeline.py` の Stage 4 全体で 1 つの `BasicPitchOnnxRunner` を共有注入し（既存コンストラクタに `runner` 引数がすでにあるため改修コストが小さい）、Stage 4 完了後の `finally` で一括 `close()` する。
4. **Python 素朴ループのベクトル化**:
   - 以下の 5 箇所を確認済み:
     1. `drums.py:40–44`: `_detect_band_onsets` の RMS エンベロープ計算 → `numpy.lib.stride_tricks.sliding_window_view` 等でベクトル化
     2. `preprocess.py:59–66`: `detect_active_region` のフレーム RMS → `reshape` + `np.sqrt(np.mean(..., axis=1))` + `np.flatnonzero`
     3. `export.py:124–130`: `_active_count_at_tick` の線形探索 $O(N \cdot M)$ → `bisect_right` で $O(\log N)$
     4. `export.py:230–235`: `dominant_note` 判定の二重ループ $O(N^2)$ → スイープラインまたはソート済み区間リスト＋二分探索
     5. `theory.py:371–380`: `estimate_hybrid_harmony` のノート×区間二重ループ $O(\text{Notes} \times \text{Segs})$ → `bisect` で重なる区間のみ走査
5. **フォールバックの可視化と `--strict` モード**:
   - `separate.py`（HPSS フォールバック）、`structure.py`（`librosa.beat` / 固定 120 BPM フォールバック）、`transcribe/base.py`（モデルフォールバック）は現在警告ログと `warnings` リスト追加のみで継続する。`PipelineConfig` / CLI に `--strict`（`strict_models: bool = False`）を追加し、かつ `TranscriptionReport` に `degraded_quality: bool` / `fallback_events` 構造化フィールドを追加する。
6. **細かい修正・テスト依存**:
   - ハードコードされた `"0.1.0"`: `src/music2midi/stages/export.py:60`（`"music2midi v0.1.0"`）および `src/music2midi/registry.py:272`（`"User-Agent": "music2midi/0.1.0"`）→ `from music2midi import __version__` を参照。
   - テスト依存: `pyproject.toml:62–68` の `dev` extras に `matplotlib` / `onnxruntime` がなく、`tests/unit/test_transcribers_and_device.py:362` で無条件 `import onnxruntime as ort` を実行している。テスト側で `pytest.importorskip` を入れるか、`dev` extras へ追加して `pip install -e ".[dev,audit]"` 単体で全テストが通るようにする。
7. **ライセンス注記（`configs/models.yaml` & `src/music2midi/_bundled_configs/models.yaml`）**:
   - `beat_this`（L102）には学習データの著作権注記があるが、`transkun_v2`（L130）には「コード・重みは MIT だが、学習データ MAESTRO は CC BY-NC-SA 4.0」である旨の注記がない。法務的透明性のため追記する。

---

## 3. バージョンアップ修正手順（マイルストーン別）

推奨する実装順序は以下のクリティカルパスに従う。

```mermaid
flowchart LR
    M1["v0.2: 正しさの修正<br/>P0-1, P0-2, P0-3, P0-4, P0-6<br/>テスト依存・版数・ライセンス注記"]
    M2["v0.3: 定量評価基盤<br/>P0-5 ハーネス構築<br/>ベースライン計測・CIゲート"]
    M3["v0.4: 精度底上げ (P1)<br/>ドラムADT・ベース・ボーカルF0<br/>ブリード対策・構造/後処理改善"]
    M4["v0.5: 速度と堅牢性 (P2)<br/>ONNXバッチ化・セッション共有<br/>並列化・ベクトル化・--strict"]
    M5["v1.0.0: リリース判定<br/>NFR-01/02 達成確認・凍結"]
    M1 --> M2 --> M3 --> M4 --> M5
```

> [!IMPORTANT]
> **全マイルストーン共通ルール**
> 1. `configs/models.yaml` や `configs/presets/*.yaml` を変更した場合は、必ず `src/music2midi/_bundled_configs/` 側も同じ内容に同期する（または同期チェックテストを追加する）。
> 2. 各 PR / マイルストーン完了時に `ruff check .`、`mypy src/music2midi`、`pytest` の全通過を必須とする。

---

### マイルストーン v0.2: 正しさの修正（P0-1〜P0-4, P0-6 ＋ 基盤整備）

#### 手順 1: テスト依存・ハードコード版数・ライセンス注記の修正（所要: 小）
- **対象ファイル**:
  - `pyproject.toml`
  - `tests/unit/test_transcribers_and_device.py`（および `matplotlib` 依存テスト）
  - `src/music2midi/stages/export.py`（L60）
  - `src/music2midi/registry.py`（L272）
  - `configs/models.yaml` & `src/music2midi/_bundled_configs/models.yaml`
- **作業手順**:
  1. `pyproject.toml` の `[project.optional-dependencies].dev` に `onnxruntime>=1.18` と `matplotlib>=3.8` を追加するか、あるいはオプション依存テストに `pytest.importorskip("onnxruntime")` / `pytest.importorskip("matplotlib")` を明記する（CI で両方検証できるよう `dev` 追加を推奨）。
  2. `export.py:60` を `f"music2midi v{__version__}"`、`registry.py:272` を `f"music2midi/{__version__}"` に変更する。
  3. `models.yaml`（および `_bundled_configs/models.yaml`）の `transkun_v2.license_notes` に、コード・重みは MIT であるが学習データセット（MAESTRO）が CC BY-NC-SA 4.0 由来である旨と商用利用時の留意点を明記する。
- **確認**: `pip install -e ".[dev,audit]"` 後に `pytest` が 100% パスすること。

#### 手順 2: IR キャッシュキーへのバージョン組み込み（P0-6）
- **対象ファイル**:
  - `src/music2midi/registry.py`（`compute_upstream_hash`: L301–327）
  - `tests/unit/test_registry.py` / `tests/unit/test_service_cache.py`
- **作業手順**:
  1. `src/music2midi/registry.py` にステージ別アルゴリズムバージョン定数 `STAGE_ALGO_VERSIONS = {"preprocess": 1, "structure": 2, "separate": 1, "transcribe": 2}` を定義する（アルゴリズム変更時に該当ステージの番号をインクリメントする運用にする）。
  2. `compute_upstream_hash()` の `payload` に `"package_version": __version__` と `"algo_versions": STAGE_ALGO_VERSIONS` を追加する。
  3. 単体テストで `STAGE_ALGO_VERSIONS` をモンキーパッチした際に `compute_upstream_hash` の値が変化することを検証する。

#### 手順 3: `piecewise` テンポマップの拍ずれ修正（P0-1）
- **対象ファイル**:
  - `src/music2midi/utils/midi.py`（`build_tempo_and_timesig_map`: L216–415）
  - `tests/unit/test_structure.py`
- **作業手順**:
  1. `build_tempo_and_timesig_map` の `piecewise` モードを以下のアルゴリズムへ置き換える:
     - `post_beats` と `beat_ticks`（`anchor_tick + i * ticks_per_beat`）を基準とし、小節単位のノット候補 `bar_indices` を生成する。
     - 現在の区間開始インデックス `seg_start` から次の小節境界 `cand_end` までを単一 BPM `seg_bpm = ((beat_ticks[cand_end] - beat_ticks[seg_start]) / ppq) * 60.0 / (post_beats[cand_end] - post_beats[seg_start])` で近似したとき、区間内の全拍 `k ∈ [seg_start, cand_end]` について Tick 誤差 `|predicted_tick(post_beats[k]) - beat_ticks[k]|` を計算する。
     - 最大誤差が許容値（例: `ppq / 32` かつ時間換算 `10 ms` 以内）かつ `|seg_bpm - prev_bpm| < tempo_change_threshold_bpm` であれば区間を延長し、超えた場合は直前の小節境界でノットを確定させる。
     - 1 小節内でも許容誤差を超える急激なルバートがある場合は、その小節内のみ拍単位ノットへフォールバックする。
  2. L373–402 の累積 Tick 再計算ループを廃止し、**各ノットに正確な `tk_k` を直接割り当てたうえで、隣接ノット `(t_i, tk_i) → (t_{i+1}, tk_{i+1})` 間の `bpm` を `((tk_{i+1} - tk_i) / ppq) * 60.0 / (t_{i+1} - t_i)` で厳密計算する**（`clamp_bpm` 適用時のみ Tick を再同期）。
  3. `tests/unit/test_structure.py` に 400 拍合成ビート列（一定 120 BPM + 8ms 揺らぎ、120→121.2 BPM 緩変化、急変テンポ）の回帰テストを追加し、全モード（`piecewise` / `expressive`）で最大拍ずれ `< 1/16 拍`（`ppq / 16`）を検証する。

#### 手順 4: ドラム・ピアノ・Basic Pitch の不要な外部分割廃止とモデルキャッシュ（P0-2, P0-3, P0-4）
- **対象ファイル**:
  - `src/music2midi/stages/transcribe/base.py`
  - `src/music2midi/stages/transcribe/drums.py`
  - `src/music2midi/stages/transcribe/piano.py`
  - `src/music2midi/stages/transcribe/_basic_pitch_onnx.py`
  - `src/music2midi/stages/transcribe/poly.py` / `bass.py` / `vocal.py`
  - `tests/unit/test_separate_and_chunking.py` / `tests/unit/test_drums_dsp.py` / `tests/unit/test_transcribers_and_device.py`
- **作業手順**:
  1. `BaseTranscriber` にクラス属性 `requires_external_chunking: bool = False` を導入し、`transcribe()` で `not self.requires_external_chunking` の場合は 25 秒チャンク分割をバイパスして全曲一括処理メソッド（`transcribe_full` または `transcribe_chunk` に `cancel_token` / `on_chunk_progress` を渡せる拡張）を呼ぶようにする。
  2. **P0-2（ドラム）**: `SpectralDrumTranscriber` と `SimpleThreeBandDrumTranscriber` を全曲一括処理にし、`_detect_band_onsets` の `odf_peak`、`_map_velocities_percentile` の `p10`/`p95`、Hi-Hat チョークを曲全体で計算する。30 秒超の合成ドラム音源（前半強打・後半弱打）でチャンク境界の感度・ベロシティ段差がないテストを追加する。
  3. **P0-3（Transkun）**: `TranskunPianoTranscriber` に `_model` / `_device` キャッシュ属性を追加し、初回呼び出し時のみ `torch.load` して `close()` で `del self._model` する。同時に全曲一括処理（`requires_external_chunking = False`）にして `model.transcribe(x, discardSecondHalf=False)` へステム全体を渡す。
  4. **P0-4（Basic Pitch）**: `BasicPitchOnnxRunner.predict_activations()` に `cancel_token` と `on_progress` コールバック引数を追加し、2 秒窓ループ内でキャンセル確認と進捗通知を行う。`BasicPitchPolyTranscriber` / `BassTranscriber` / `VocalTranscriber` を全曲一括処理にし、全フレームの activation を結合してから 1 回だけ `_decode_polyphonic_notes` を呼ぶ。
  5. 10 分超の長尺音源に対するメモリ上限（NFR-01）の安全策として、フレーム数が閾値を超える場合のみ activation 領域でのオーバーラップ・クロスフェード結合を行うオプションを残す。

- **v0.2 完了条件**:
  - 400 拍合成ビートの `piecewise` 最大拍ずれ `< 1/16 拍`。
  - 60 秒以上の合成音源でチャンク境界（21s, 42s 付近）におけるノート欠落・重複・ドラムベロシティ段差が 0 件。
  - `TranskunPianoTranscriber` の `torch.load` 呼び出しが 1 曲につき 1 回のみ。

---

### マイルストーン v0.3: 定量評価基盤の構築とベースライン計測（P0-5）

#### 手順 5: マルチデータセット定量ベンチマークハーネスの実装
- **対象ファイル**:
  - `tests/benchmark/eval_mir.py`（拡張）
  - `tests/benchmark/run_suite.py`（新規）
  - `tests/benchmark/fixtures/` または CI 用軽量合成・サブセット定義
- **作業手順**:
  1. `eval_mir.py` を拡張し、以下のメトリクスを算出できるようにする:
     - **トラック別評価**: GM プログラムまたはトラック名（`piano`, `bass`, `guitar`, `vocals`, `other`）ごとに `onset_f1`, `onset_offset_f1`, `onset_offset_velocity_f1`（`mir_eval.transcription_velocity`）。
     - **ドラムクラス別評価**: GM ピッチを標準 5〜9 クラス（Kick: 35/36, Snare: 38/40, Closed HH: 42/44, Open HH: 46, Toms: 41/43/45/47/48/50, Crash: 49/57, Ride: 51/59）へ正規化し、クラス別 Onset F1 およびマクロ/マイクロ平均 F1 を算出。
     - **ビート・ダウンビート評価**: `mir_eval.beat.evaluate`（±70ms）で Beat F1 および Downbeat F1 を算出。
  2. `tests/benchmark/run_suite.py` を作成し、データセット種別（`maestro`, `slakh2100`, `guitarset`, `mirst500` / `medleydb`, `egmd` / `enst` / `mdb_drums`, `ballroom` / `gtzan`）ごとの manifest（音声パス・正解 MIDI / beat ファイル）を読み込み、`music2midi` を実行して JSON + Markdown レポートを出力する。
  3. 実行時にフォールバックが発生した場合はレポートへ明記し（後述 `--strict` 連携）、ベースラインスコア（`v0.2` 時点）を記録して `docs/benchmarks/baseline_v0.2.json` 等に保存する。
  4. CI 用に 10〜30 秒の合成マルチトラック＋公開ライセンス済みミニサブセットを用いた回帰テストを追加し、前回ベースラインから `-2pt` 以上悪化した場合に失敗するゲートを設ける。

- **v0.3 完了条件**:
  - 1 コマンドでトラック別 F1・ドラムクラス別 F1・Beat/Downbeat F1・処理時間・ピーク VRAM を自動集計できる。
  - `v0.2` のベースライン数値が記録され、以降の P1 改善の効果を定量比較できる状態になっている。

---

### マイルストーン v0.4: モデル・アルゴリズム精度改善（P1）

> [!NOTE]
> 各施策は必ず v0.3 の評価ハーネスで **Before / After のスコア比較** を行い、有意に改善したもののみデフォルト採用する。

#### 手順 6: ベース採譜の改善
- **対象ファイル**: `src/music2midi/stages/transcribe/bass.py`
- **作業手順**:
  1. L146 の `bandpass_filter(mono, sr, low_hz=30.0, high_hz=600.0, order=4)` を削除し、元ステムをそのまま Basic Pitch へ入力する（音域制限は `pitch_range=(28, 67)` のみ）。
  2. `correct_bass_octaves` の単純比判定を、サブハーモニック加算スコア $S(f) = w_1 E(f) + w_2 E(2f) + w_3 E(3f)$ による $S(f_0/2)$ vs $S(f_0)$ 比較へ置き換える（さらにベンチマーク次第で単音 F0 トラッカー＋HMM 分割へ移行）。
  3. Slakh2100 ベースサブセットで Onset F1 / Octave Error 率を比較検証する。

#### 手順 7: ドラム採譜のニューラル ADT 化＋DSP 改善
- **対象ファイル**: `src/music2midi/stages/transcribe/drums.py`, `configs/models.yaml`, `src/music2midi/_bundled_configs/models.yaml`, `src/music2midi/stages/transcribe/__init__.py`
- **作業手順**:
  1. 商用利用可能な ADT モデル候補（Magenta Onsets&Frames Drums または E-GMD (CC-BY-4.0) + Slakh で学習した軽量 CRNN の ONNX モデル）のコード・重み・学習データライセンスを確定し、`models.yaml` に登録する。
  2. `NeuralDrumTranscriber(BaseTranscriber)` を実装し、`drums` の主モデルに設定、`SpectralDrumTranscriber` をフォールバックへ降格する。
  3. フォールバックの `SpectralDrumTranscriber` についても、L223 (`e_body < 0.04`) / L226 (`e_mid < 0.12`) の絶対閾値を曲全体のバンド RMS 基準の相対閾値へ置換する。
  4. E-GMD / MDB-Drums サブセットでクラス別 F1 がベースライン比 +10pt 以上向上することを確認する。

#### 手順 8: ボーカル採譜の F0 一本化
- **対象ファイル**: `src/music2midi/stages/transcribe/vocal.py`, `configs/models.yaml`, `src/music2midi/_bundled_configs/models.yaml`
- **作業手順**:
  1. 歌声向け F0 推定器（RMVPE / FCPE 等）のコード・重みライセンスを確認し、`models.yaml` に `commercial_safe` 判定付きで登録する（商用安全版と `all` 版を明確に分離）。
  2. 連続 F0 + 発声確率からビブラートを吸収してノート境界を決定する HMM ノート分割器（Tony / pYIN-notes 方式）を実装し、Basic Pitch と `pyin` の 2 系統混在を F0 系統へ一本化する。
  3. MIR-ST500 / MedleyDB サブセットで Onset F1・ピッチ誤差を比較検証する。

#### 手順 9: 分離品質向上とブリード（被り）対策
- **対象ファイル**: `src/music2midi/stages/separate.py`, `src/music2midi/config.py`, `src/music2midi/stages/postprocess.py`, `configs/presets/ultra.yaml`, `src/music2midi/_bundled_configs/presets/ultra.yaml`
- **作業手順**:
  1. `SeparationConfig` に `shifts: int = 1`、`overlap: float = 0.25` を追加し、`HTDemucsSeparator.separate` へ渡す。`ultra.yaml` では `shifts: 2`（または GPU 予算内で 3〜5）、`overlap: 0.5` を設定して `balanced` と明確に差別化する。
  2. 時間ごとのステムゲート関数（フレーム単位の $\text{RMS}_{\text{stem}}(t) / \text{RMS}_{\text{mix}}(t)$ 比率に基づくソフトゲート）を `separate.py` または Stage 4 入力前に導入する。
  3. Stage 5（`postprocess.py`）にトラック間ブリード重複除去を追加: 同一時刻（`±35 ms`）・同音高（またはオクターブ差）のノートが `piano` と `other` / `guitar` に重複出力された場合、該当帯域のステムエネルギーが高いトラックのみを残す。
  4. `htdemucs_6s` のピアノステムが弱いケースに対し、「`mix - (vocals + drums + bass)` を Transkun へ投入する」オプションを実験実装し、Slakh2100 ピアノ F1 で優位性を確認したうえで採用を判断する。

#### 手順 10: 前処理・構造解析・後処理の精度改善
- **対象ファイル**: `src/music2midi/stages/preprocess.py`, `src/music2midi/stages/structure.py`, `src/music2midi/stages/postprocess.py`, `src/music2midi/cache.py`, `src/music2midi/stages/transcribe/__init__.py`
- **作業手順**:
  1. **チューニング補正（`preprocess.py`）**: `librosa.effects.pitch_shift` を廃止し、`soxr` による再生速度変更リサンプリング（係数 $r = 2^{-\Delta c / 1200}$）＋採譜後タイムスタンプの逆スケーリング（$t_{\text{orig}} = t_{\text{shifted}} \cdot r$）へ置き換え、アタックのにじみを防止する。
  2. **変拍子・キー/コード（`structure.py`）**: `estimate_time_signature` を小節列ごとの拍子変化検出（`list[TimeSignatureEvent]`）へ拡張し、`recompute_beat_grid_tempo` が全拍子イベントを保持するよう修正する。さらに Stage 3 分離後の和声ステム合算クロマ（または Stage 4 ノート）でキー・コードを再推定できるようにする。
  3. **3 連/16 分判定の安定化（`postprocess.py`）**: `_choose_local_grid_subdivisions` を拍別・トラック別から「全トラック合算・小節単位＋ヒステリシス（または 2 状態 HMM）」へ変更する。
  4. **ベロシティ再補正（`postprocess.py`）**: `recalibrate_velocity_from_audio` の `min`/`max` 正規化をパーセンタイル（例: p5〜p95）＋ステム統合ラウドネス基準へ変更し、外れ値によるダイナミクス潰れを防ぐ。
  5. **Basic Pitch 閾値最適化と activation キャッシュ**: Slakh 検証セットで楽器別 `onset_thresh` / `frame_thresh` / `min_note_len_ms` をグリッドサーチして `TranscriptionConfig` に外出しする。さらに `cache.py` に `activations/<track>.npz`（float16 圧縮）を保存できるようにし、`refine` で閾値を変えて 1 秒未満で再デコード可能にする。

---

### マイルストーン v0.5: 処理速度と堅牢性の改善（P2）

#### 手順 11: ONNX バッチ推論とセッションのトラック間共有
- **対象ファイル**:
  - `src/music2midi/stages/transcribe/_basic_pitch_onnx.py`
  - `src/music2midi/stages/transcribe/__init__.py`
  - `src/music2midi/stages/transcribe/base.py`
  - `src/music2midi/pipeline.py`
- **作業手順**:
  1. `nmp.onnx` の入力 shape の第 0 軸が動的かを `session.get_inputs()[0].shape[0]` で実行時確認する。動的であれば `batch_size`（CUDA: 16〜32, CPU: 4〜8）単位で窓をスタックして `session.run` を実行し、静的であれば自動で `batch_size=1` にフォールバックする。
  2. `pipeline.py` の Stage 4 ループ前に共有 `BasicPitchOnnxRunner(device=device, model_dir=config.cache.model_dir)` を 1 つだけ生成し、`build_transcribers(..., shared_runner=shared_runner)` 経由で `BasicPitchPolyTranscriber` / `BassTranscriber` / `VocalTranscriber` に注入する。
  3. `BaseTranscriber.transcribe` の `finally: self.close()` は「自前所有（`_owned_runner`）のみ閉じる」挙動を維持し、共有 `shared_runner` は `pipeline.py` の Stage 4 `finally` ブロックで 1 回だけ `close()` する。

#### 手順 12: Stage 2 と Stage 3 の安全な並列化
- **対象ファイル**: `src/music2midi/pipeline.py`（L438–497）
- **作業手順**:
  1. `ThreadPoolExecutor(max_workers=2)` を用いて Stage 3（分離: GPU）と Stage 2（構造解析）を並列実行する。
  2. **VRAM 競合ガード**: `device.startswith("cuda")` かつ VRAM < 20 GB（T4 16GB 等）の場合は、Stage 2 の `beat_this` を `device="cpu"` で実行する（または Stage 2 の CPU 処理部である chroma / key / chord を並列化し、GPU 推論は排他ロックで直列化する）ことで、NFR-01 のピーク VRAM ≤ 10 GB を厳守する。
  3. 進捗コールバック（`_emit`）と `CancellationToken` のスレッドセーフ性を確認・テストする。

#### 手順 13: Python ループのベクトル化
- **対象ファイル**:
  - `src/music2midi/stages/transcribe/drums.py`（L40–44）
  - `src/music2midi/stages/preprocess.py`（L59–66）
  - `src/music2midi/stages/export.py`（L124–130, L230–235）
  - `src/music2midi/stages/theory.py`（L371–380）
- **作業手順**:
  1. `drums.py:_detect_band_onsets` の RMS エンベロープを `sliding_window_view` によるベクトル計算へ置換。
  2. `preprocess.py:detect_active_region` をブロック分割 NumPy 演算＋`np.flatnonzero` へ置換。
  3. `export.py:_active_count_at_tick` を事前抽出した `ticks` 配列に対する `bisect_right`（$O(\log N)$）へ置換。
  4. `export.py:_build_instrument_track` の `dominant_note` 判定をスイープラインまたはソート済みアクティブ区間探索へ置換（$O(N^2) \to O(N \log N)$）。
  5. `theory.py:estimate_hybrid_harmony` のノート×区間二重ループを `bisect_right(boundaries, n.onset_sec)` による該当区間のみの走査へ置換。
  6. すべての置換前後で既存単体テストの出力が完全一致することを検証する。

#### 手順 14: 品質低下フォールバックの明示化と `--strict` モード
- **対象ファイル**: `src/music2midi/config.py`, `src/music2midi/cli.py`, `src/music2midi/schemas/report.py`, `src/music2midi/pipeline.py`, `src/music2midi/stages/separate.py`, `src/music2midi/stages/structure.py`
- **作業手順**:
  1. `PipelineConfig` に `strict: bool = False`、CLI の `transcribe` / `batch` に `--strict` オプションを追加する。
  2. `strict=True` の場合、HPSS 分離フォールバック、`librosa.beat` / 固定 120 BPM フォールバック、または採譜モデルのランタイムフォールバックが発生した時点で例外を送出して停止する。
  3. `TranscriptionReport` に `degraded_quality: bool` と `fallback_events: list[dict[str, str]]` を追加し、ベンチマーク実行時（`run_suite.py`）は既定で `--strict` を有効化する。

- **v0.5 完了条件**:
  - 3 分フルミックス曲・T4 GPU で `balanced` ≤ 90 秒、`ultra` ≤ 180 秒、ピーク VRAM ≤ 10 GB（NFR-01）。
  - `refine` ≤ 1.0 秒（activation キャッシュ利用時の閾値変更含む）。

---

### マイルストーン v1.0.0: リリース判定・凍結

#### 手順 15: KPI ゲート検証とリリース準備
- **作業手順**:
  1. `v0.3` のベンチマークスイートを `--strict` で全データセットに対して実行し、NFR-02 の全目標値（MAESTRO Onset F1 ≥ 95%, Slakh Track Onset F1 ≥ 72%, Beat F1 ≥ 88%, Downbeat F1 ≥ 78%, MIDI 整合性エラー 0 件）の達成を確認する。
  2. `pyproject.toml` と `src/music2midi/__init__.py` のバージョンを `1.0.0` へ更新する。
  3. `README.md` にベンチマーク結果表（データセット・モデル構成・F1・処理時間・ライセンス注記）を掲載する。
  4. `ruff check .`、`mypy src/music2midi`、`pytest --cov=music2midi`（カバレッジ ≥ 80%）および `music2midi doctor` の通過を確認してタグを切る。
