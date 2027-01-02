"""Stage 4 commercial-safe multi-band DSP drum transcriber (SpectralDrumTranscriber)."""

from __future__ import annotations

import librosa
import numpy as np
from scipy import signal

from music2midi.schemas.ir import NoteEvent, TrackKind
from music2midi.stages.transcribe.base import BaseTranscriber, TranscriptionOutput
from music2midi.utils.audio import bandpass_filter, linear_to_db
from music2midi.utils.midi import TRACK_MIDI_SPECS

# General MIDI Drum Map
GM_KICK = 36
GM_SNARE = 38
GM_LOW_TOM = 41
GM_CLOSED_HH = 42
GM_MID_TOM = 45
GM_OPEN_HH = 46
GM_HIGH_TOM = 48
GM_CRASH = 49
GM_RIDE = 51


def _detect_band_onsets(
    band: np.ndarray,
    sr: int,
    min_interval_ms: float = 45.0,
    hop_length: int = 128,
    rel_threshold: float = 0.16,
) -> list[float]:
    """Detect sharp energy-rise onsets inside an isolated frequency band."""
    if band.size < hop_length * 4:
        return []
    frame_len = max(hop_length * 2, int(round(sr * 0.008)))
    n_frames = 1 + max(0, (band.size - frame_len) // hop_length)
    if n_frames < 3:
        return []
    env = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        s = i * hop_length
        seg = band[s : s + frame_len]
        env[i] = float(np.sqrt(np.mean(np.square(seg))))

    global_peak = float(np.max(env))
    if global_peak < 1e-4:
        return []

    # Half-wave rectified first-order flux emphasizes true re-attacks over ringing tails.
    diff = np.diff(env, prepend=0.0)
    odf = np.maximum(0.0, diff)
    # Local adaptive baseline via median/max smoothing
    odf_peak = float(np.max(odf))
    if odf_peak < 1e-5:
        return []

    min_dist = max(1, int(round((min_interval_ms / 1000.0) * sr / hop_length)))
    abs_floor = max(1e-4, rel_threshold * odf_peak)
    peak_indices, _ = signal.find_peaks(
        odf,
        height=abs_floor,
        prominence=abs_floor * 0.45,
        distance=min_dist,
    )

    onsets: list[float] = []
    for idx in peak_indices:
        # Walk slightly back to the local onset rise start for tight timing accuracy.
        start_i = int(idx)
        thresh_rise = 0.25 * float(odf[idx])
        while start_i > 0 and odf[start_i - 1] > thresh_rise and (idx - start_i) < 3:
            start_i -= 1
        t_sec = max(0.0, float(start_i * hop_length) / float(sr))
        onsets.append(t_sec)
    return onsets


def _band_rms(band: np.ndarray, sr: int, start_sec: float, end_sec: float) -> float:
    i0 = max(0, int(round(start_sec * sr)))
    i1 = min(band.size, int(round(end_sec * sr)))
    if i1 <= i0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(band[i0:i1]))))


def _attack_peak_rms_db(band: np.ndarray, sr: int, onset_sec: float) -> float:
    i0 = max(0, int(round((onset_sec - 0.005) * sr)))
    i1 = min(band.size, int(round((onset_sec + 0.030) * sr)))
    if i1 <= i0:
        return -80.0
    seg = band[i0:i1]
    rms = float(np.sqrt(np.mean(np.square(seg))))
    return linear_to_db(rms, floor_db=-80.0)


def _map_velocities_percentile(
    dbs: list[float], low_vel: int = 30, high_vel: int = 127
) -> list[int]:
    if not dbs:
        return []
    arr = np.array(dbs, dtype=np.float64)
    p10 = float(np.percentile(arr, 10))
    p95 = float(np.percentile(arr, 95))
    if p95 - p10 < 1.5:
        # Low dynamic variation: map absolute level moderately around mezzoforte.
        out = []
        for d in arr:
            norm = float(np.clip((d + 36.0) / 30.0, 0.0, 1.0))
            out.append(int(round(low_vel + norm * (high_vel - low_vel))))
        return out
    span = p95 - p10
    return [
        max(
            low_vel,
            min(
                high_vel,
                int(round(low_vel + np.clip((d - p10) / span, 0.0, 1.0) * (high_vel - low_vel))),
            ),
        )
        for d in arr
    ]


def _estimate_pitch_autocorr(
    seg: np.ndarray, sr: int, fmin: float = 65.0, fmax: float = 350.0
) -> tuple[float, float]:
    """Return (fundamental_hz, normalized_autocorr_peak) for a short drum body window."""
    if seg.size < 128:
        return 0.0, 0.0
    x = seg.astype(np.float64) - float(np.mean(seg))
    energy = float(np.dot(x, x))
    if energy <= 1e-8:
        return 0.0, 0.0
    win = np.hanning(x.size)
    xw = x * win
    norm0 = float(np.dot(xw, xw))
    if norm0 <= 1e-8:
        return 0.0, 0.0
    ac = signal.correlate(xw, xw, mode="full")[xw.size - 1 :] / norm0
    lag_min = max(1, int(sr / fmax))
    lag_max = min(ac.size - 1, int(sr / fmin))
    if lag_max <= lag_min:
        return 0.0, 0.0
    region = ac[lag_min : lag_max + 1]
    rel_idx = int(np.argmax(region))
    lag = lag_min + rel_idx
    return float(sr) / float(lag), float(region[rel_idx])


def _measure_decay_ms(
    band: np.ndarray,
    sr: int,
    onset_sec: float,
    max_search_sec: float = 0.8,
    drop_db: float = 15.0,
) -> float:
    """Measure time (ms) for smoothed high-band envelope to decay by drop_db below peak."""
    hop_ms = 5.0
    hop_len = max(1, int(round(sr * (hop_ms / 1000.0))))
    i0 = max(0, int(round(onset_sec * sr)))
    i1 = min(band.size, int(round((onset_sec + max_search_sec) * sr)))
    seg = band[i0:i1]
    if seg.size < hop_len * 2:
        return 50.0
    n_hops = seg.size // hop_len
    trimmed = seg[: n_hops * hop_len].reshape(n_hops, hop_len)
    env = np.sqrt(np.mean(np.square(trimmed), axis=1))
    # Peak within initial 35 ms window
    peak_win = min(n_hops, max(2, int(round(35.0 / hop_ms))))
    peak_idx = int(np.argmax(env[:peak_win]))
    peak_val = float(env[peak_idx])
    if peak_val <= 1e-6:
        return 50.0
    target_val = peak_val * float(10.0 ** (-drop_db / 20.0))
    for k in range(peak_idx + 1, n_hops):
        if env[k] <= target_val:
            return float((k - peak_idx) * hop_ms)
    return float((n_hops - peak_idx) * hop_ms)


class SpectralDrumTranscriber(BaseTranscriber):
    """Multi-hot 3-band independent drum onset detector and spectral/decay classifier."""

    model_id: str = "spectral_drum"
    requires_external_chunking: bool = False

    def transcribe_chunk(
        self,
        audio: np.ndarray,
        sr: int,
        track_name: TrackKind,
        device: str = "cpu",
    ) -> TranscriptionOutput:
        mono = audio.mean(axis=1) if audio.ndim == 2 else audio
        mono = np.asarray(mono, dtype=np.float32)
        if mono.size < 256 or float(np.max(np.abs(mono))) < 1e-5:
            return TranscriptionOutput(notes=[], source_model=self.model_id)

        duration_sec = float(mono.size) / float(sr)
        spec = TRACK_MIDI_SPECS["drums"]

        # Parallel independent frequency bands
        low_band = bandpass_filter(mono, sr, 30.0, 160.0, order=4)
        sub_band = bandpass_filter(mono, sr, 30.0, 82.0, order=4)
        tom_low_band = bandpass_filter(mono, sr, 88.0, 220.0, order=4)
        mid_band = bandpass_filter(mono, sr, 160.0, 3500.0, order=4)
        body_band = bandpass_filter(mono, sr, 60.0, 1200.0, order=4)
        cymbal_mid = bandpass_filter(mono, sr, 2000.0, 5000.0, order=4)
        high_band = bandpass_filter(mono, sr, 5000.0, min(16000.0, sr * 0.48), order=4)

        raw_hits: list[tuple[float, float, int, float]] = []  # (onset, offset, pitch, attack_db)

        # 1) Body & Mid-Snap Band: Snare (38) vs Low/Mid/High Toms (41 / 45 / 48)
        mid_onsets = _detect_band_onsets(mid_band, sr, min_interval_ms=45.0, rel_threshold=0.18)
        tom_times: list[float] = []
        snare_times: list[float] = []
        for t_on in mid_onsets:
            e_mid = _band_rms(mid_band, sr, t_on, t_on + 0.04)
            e_body = _band_rms(body_band, sr, t_on, t_on + 0.04)
            e_low = _band_rms(low_band, sr, t_on, t_on + 0.04)
            e_high = _band_rms(high_band, sr, t_on, t_on + 0.04)
            # Ignore pure hi-hat bleed into the upper mid band when low-mid body is absent.
            if e_high > e_body * 3.5 and e_body < 0.04:
                continue
            # Ignore pure kick transient leaking slightly above 160 Hz when mid snap is weak.
            if e_low > e_mid * 3.0 and e_mid < 0.12:
                continue
            if max(e_mid, e_body) < 1e-4:
                continue

            i0 = max(0, int(round(t_on * sr)))
            i1 = min(mono.size, int(round((t_on + 0.05) * sr)))
            seg_mid = mid_band[i0:i1]
            seg_body = body_band[i0:i1]
            if seg_mid.size < 64:
                continue
            flatness = float(
                np.mean(librosa.feature.spectral_flatness(y=seg_mid, n_fft=min(512, seg_mid.size)))
            )
            f0_hz, ac_peak = _estimate_pitch_autocorr(seg_body, sr, fmin=65.0, fmax=350.0)
            # Also check snare wire air ratio: snares have strong >5kHz snap + high flatness.
            wire_ratio = e_high / (e_body + 1e-6)
            is_tonal_tom = flatness < 0.14 and ac_peak >= 0.45 and wire_ratio < 0.25

            if is_tonal_tom and f0_hz > 0.0:
                if f0_hz < 110.0:
                    pitch = GM_LOW_TOM
                elif f0_hz <= 175.0:
                    pitch = GM_MID_TOM
                else:
                    pitch = GM_HIGH_TOM
                tom_times.append(t_on)
            else:
                pitch = GM_SNARE
                snare_times.append(t_on)

            atk_db = _attack_peak_rms_db(body_band + mid_band * 0.5, sr, t_on)
            raw_hits.append((t_on, min(duration_sec, t_on + 0.050), pitch, atk_db))

        # 2) Low Band: Kick (36) — independent from HH/Snare for simultaneous hits!
        kick_onsets = _detect_band_onsets(low_band, sr, min_interval_ms=45.0, rel_threshold=0.18)
        for t_on in kick_onsets:
            e_sub = _band_rms(sub_band, sr, t_on, t_on + 0.06)
            e_tom_lo = _band_rms(tom_low_band, sr, t_on, t_on + 0.06)
            # Guard: skip if this peak coincides with a tonal Tom hit lacking sub-bass punch.
            if any(abs(t_on - tt) <= 0.025 for tt in tom_times) and e_sub < e_tom_lo * 0.65:
                continue
            if e_sub < 1e-4 and e_tom_lo < 1e-4:
                continue
            # Also check if a low tom hit occurred directly here without mid-band peak.
            if e_tom_lo > e_sub * 2.2:
                i0 = max(0, int(round(t_on * sr)))
                i1 = min(mono.size, int(round((t_on + 0.06) * sr)))
                f0_hz, ac_peak = _estimate_pitch_autocorr(
                    body_band[i0:i1], sr, fmin=65.0, fmax=220.0
                )
                if ac_peak >= 0.55 and not any(abs(t_on - tt) <= 0.03 for tt in tom_times):
                    pitch = GM_LOW_TOM if f0_hz < 110.0 else GM_MID_TOM
                    atk_db = _attack_peak_rms_db(low_band, sr, t_on)
                    raw_hits.append((t_on, min(duration_sec, t_on + 0.050), pitch, atk_db))
                    continue

            atk_db = _attack_peak_rms_db(low_band, sr, t_on)
            raw_hits.append((t_on, min(duration_sec, t_on + 0.050), GM_KICK, atk_db))

        # 3) High / Air Band: Closed HH (42), Open HH (46), Crash (49), Ride (51)
        high_onsets = _detect_band_onsets(high_band, sr, min_interval_ms=40.0, rel_threshold=0.14)
        for idx, t_on in enumerate(high_onsets):
            e_high = _band_rms(high_band, sr, t_on, t_on + 0.04)
            e_mid_snap = _band_rms(mid_band, sr, t_on, t_on + 0.04)
            e_cym_mid = _band_rms(cymbal_mid, sr, t_on, t_on + 0.04)
            if e_high < 1e-4:
                continue
            # Suppress snare-wire bleed when a snare fires right here without dominant air energy.
            if any(abs(t_on - st) <= 0.015 for st in snare_times) and e_high < e_mid_snap * 1.1:
                continue

            next_t = high_onsets[idx + 1] if idx + 1 < len(high_onsets) else duration_sec
            max_win = max(0.06, min(0.85, next_t - t_on))
            decay_ms = _measure_decay_ms(high_band, sr, t_on, max_search_sec=max_win, drop_db=15.0)

            i0 = max(0, int(round(t_on * sr)))
            i1 = min(mono.size, int(round((t_on + 0.04) * sr)))
            seg_hi = high_band[i0:i1]
            hi_rms = float(np.sqrt(np.mean(np.square(seg_hi)))) if seg_hi.size else 1e-6
            hi_peak = float(np.max(np.abs(seg_hi))) if seg_hi.size else 0.0
            crest = hi_peak / max(hi_rms, 1e-6)
            mid_spread = e_cym_mid / max(e_high, 1e-6)

            if decay_ms > 350.0 and mid_spread >= 0.35:
                pitch = GM_CRASH
                dur_sec = min(duration_sec - t_on, max(0.35, decay_ms / 1000.0))
            elif decay_ms >= 200.0 and crest >= 4.2 and mid_spread < 0.65:
                pitch = GM_RIDE
                dur_sec = min(duration_sec - t_on, max(0.20, decay_ms / 1000.0))
            elif decay_ms >= 120.0:
                pitch = GM_OPEN_HH
                dur_sec = min(duration_sec - t_on, max(0.15, decay_ms / 1000.0))
            else:
                pitch = GM_CLOSED_HH
                dur_sec = min(duration_sec - t_on, 0.050)

            dur_sec = max(0.020, dur_sec)
            atk_db = _attack_peak_rms_db(high_band, sr, t_on)
            raw_hits.append((t_on, min(duration_sec, t_on + dur_sec), pitch, atk_db))

        # Ensure strictly positive durations and map velocities from attack peak RMS dB.
        raw_hits.sort(key=lambda h: (h[0], h[2]))
        dbs = [h[3] for h in raw_hits]
        velocities = _map_velocities_percentile(dbs, low_vel=30, high_vel=127)

        notes: list[NoteEvent] = []
        for (t_on, t_off, pitch, _), vel in zip(raw_hits, velocities, strict=False):
            safe_off = max(t_on + 0.015, t_off)
            notes.append(
                NoteEvent(
                    pitch=pitch,
                    onset_sec=t_on,
                    offset_sec=safe_off,
                    velocity=vel,
                    confidence=0.85,
                    instrument="drums",
                    gm_program=spec.gm_program,
                    is_drum=True,
                    source_model=self.model_id,
                )
            )

        # Hi-Hat Choke: Closed HH (42) cuts off any ringing Open HH (46).
        closed_times = sorted(n.onset_sec for n in notes if n.pitch == GM_CLOSED_HH)
        choked_notes: list[NoteEvent] = []
        for n in notes:
            if n.pitch == GM_OPEN_HH:
                choke_t = next((ct for ct in closed_times if n.onset_sec < ct < n.offset_sec), None)
                if choke_t is not None:
                    n = n.model_copy(update={"offset_sec": max(n.onset_sec + 0.010, choke_t)})
            choked_notes.append(n)

        return TranscriptionOutput(notes=choked_notes, source_model=self.model_id)


class SimpleThreeBandDrumTranscriber(BaseTranscriber):
    """Lightweight 3-band Kick/Snare/Closed-HH fallback drum transcriber (MIT)."""

    model_id: str = "simple_drum_3band"
    requires_external_chunking: bool = False

    def transcribe_chunk(
        self,
        audio: np.ndarray,
        sr: int,
        track_name: TrackKind,
        device: str = "cpu",
    ) -> TranscriptionOutput:
        mono = audio.mean(axis=1) if audio.ndim == 2 else audio
        mono = np.asarray(mono, dtype=np.float32)
        if mono.size < 256:
            return TranscriptionOutput(notes=[], source_model=self.model_id)
        duration_sec = float(mono.size) / float(sr)
        spec = TRACK_MIDI_SPECS["drums"]

        bands = [
            (bandpass_filter(mono, sr, 30.0, 160.0, order=4), GM_KICK, 45.0),
            (bandpass_filter(mono, sr, 180.0, 3500.0, order=4), GM_SNARE, 45.0),
            (
                bandpass_filter(mono, sr, 5000.0, min(16000.0, sr * 0.48), order=4),
                GM_CLOSED_HH,
                40.0,
            ),
        ]
        hits: list[tuple[float, int, float]] = []
        for band, pitch, min_ms in bands:
            for t_on in _detect_band_onsets(band, sr, min_interval_ms=min_ms):
                hits.append((t_on, pitch, _attack_peak_rms_db(band, sr, t_on)))
        hits.sort(key=lambda h: (h[0], h[1]))
        vels = _map_velocities_percentile([h[2] for h in hits], low_vel=30, high_vel=127)
        notes = [
            NoteEvent(
                pitch=pitch,
                onset_sec=t_on,
                offset_sec=max(t_on + 0.015, min(duration_sec, t_on + 0.050)),
                velocity=vel,
                confidence=0.75,
                instrument="drums",
                gm_program=spec.gm_program,
                is_drum=True,
                source_model=self.model_id,
            )
            for (t_on, pitch, _), vel in zip(hits, vels, strict=False)
        ]
        return TranscriptionOutput(notes=notes, source_model=self.model_id)
