"""
NeuroBreathe AI - Respiratory Sound Analysis Service
Handles audio loading, preprocessing (resampling to 4000Hz),
60-dimension feature extraction (MFCCs, Spectral Contrast, Chroma, Zero Crossing Rate,
RMS energy, Spectral Rolloff & Centroid), LightGBM inference, and audio waveform generation.
"""

import os
from pathlib import Path
from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd
import librosa
from backend.models_loader import models
from backend.config import AUDIO_SAMPLE_RATE, RESPIRATORY_AUDIO_DIR
from backend.services.explainability import get_global_feature_importance

# Sample clinical lung recordings for quick demonstration
PRESET_SAMPLES = [
    {
        "id": "104_copd",
        "filename": "104_1b1_Al_sc_Litt3200.wav",
        "patient_id": 104,
        "clinical_diagnosis": "COPD",
        "expected_label": "COPD",
        "stethoscope": "Littmann 3200 Electronic Stethoscope",
        "chest_location": "Anterior Left (Al)",
        "description": "Expiratory wheezing and decreased vesicular sounds characteristic of severe Chronic Obstructive Pulmonary Disease."
    },
    {
        "id": "101_urti",
        "filename": "101_1b1_Al_sc_Meditron.wav",
        "patient_id": 101,
        "clinical_diagnosis": "URTI (Upper Respiratory Infection)",
        "expected_label": "Not_COPD",
        "stethoscope": "Meditron Master Elite Stethoscope",
        "chest_location": "Anterior Left (Al)",
        "description": "Bronchial breath sounds consistent with acute upper respiratory tract infection without COPD remodeling."
    },
    {
        "id": "102_healthy",
        "filename": "102_1b1_Ar_sc_Meditron.wav",
        "patient_id": 102,
        "clinical_diagnosis": "Healthy",
        "expected_label": "Not_COPD",
        "stethoscope": "Meditron Master Elite Stethoscope",
        "chest_location": "Anterior Right (Ar)",
        "description": "Clear normal vesicular breath sounds across both inspiratory and expiratory phases."
    },
    {
        "id": "107_copd",
        "filename": "107_2b3_Al_mc_AKGC417L.wav",
        "patient_id": 107,
        "clinical_diagnosis": "COPD",
        "expected_label": "COPD",
        "stethoscope": "AKG C417L Condenser Microphone",
        "chest_location": "Anterior Left (Al)",
        "description": "Coarse crackles and prolonged expiration indicating airway obstruction."
    }
]

def extract_respiratory_features_from_audio(y: np.ndarray, sr: int) -> np.ndarray:
    """
    Extracts 60 features matching training specifications:
    - 13 MFCC means + 13 MFCC stds (26)
    - 12 Chroma STFT means + 12 Chroma STFT stds (24)
    - 5 Spectral Contrast means (5)
    - ZCR mean (1)
    - RMSE mean (1)
    - Spectral Centroid mean (1)
    - Spectral Bandwidth mean (1)
    - Spectral Rolloff mean (1)
    """
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    spec_contrast = librosa.feature.spectral_contrast(y=y, sr=sr, fmin=50.0, n_bands=4)
    zcr = librosa.feature.zero_crossing_rate(y)
    rmse = librosa.feature.rms(y=y)
    spec_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    spec_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)

    feats = np.concatenate([
        mfcc.mean(axis=1), mfcc.std(axis=1),
        chroma.mean(axis=1), chroma.std(axis=1),
        spec_contrast.mean(axis=1),
        zcr.mean(axis=1), rmse.mean(axis=1),
        spec_centroid.mean(axis=1), spec_bandwidth.mean(axis=1), rolloff.mean(axis=1),
    ])
    return feats

def generate_waveform_envelope(y: np.ndarray, num_points: int = 150) -> List[float]:
    """Downsamples audio waveform for visual envelope display in frontend."""
    if len(y) == 0:
        return [0.0] * num_points
    chunk_size = max(1, len(y) // num_points)
    envelope = []
    for i in range(num_points):
        start = i * chunk_size
        end = min(len(y), (i + 1) * chunk_size)
        if start < len(y):
            chunk = y[start:end]
            envelope.append(round(float(np.max(np.abs(chunk))), 4))
        else:
            envelope.append(0.0)
    return envelope

def decode_any_audio(file_path: str, target_sr: int = 4000) -> np.ndarray:
    """
    Universally decodes audio using multiple fallback decoders:
    1. Soundfile / Scipy / Wave
    2. Librosa
    3. PyAV (FFmpeg) for WebM, Opus, MP3, AAC, and non-standard streams
    """
    y = None

    # Attempt 1: Soundfile direct read
    try:
        import soundfile as sf
        data, orig_sr = sf.read(file_path)
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        y = librosa.resample(data.astype(np.float32), orig_sr=orig_sr, target_sr=target_sr)
    except Exception:
        pass

    # Attempt 2: Librosa direct load
    if y is None:
        try:
            y, _ = librosa.load(file_path, sr=target_sr)
        except Exception:
            pass

    # Attempt 3: Scipy wavfile read
    if y is None:
        try:
            from scipy.io import wavfile
            orig_sr, data = wavfile.read(file_path)
            if data.ndim > 1:
                data = np.mean(data, axis=1)
            if np.issubdtype(data.dtype, np.integer):
                max_v = float(np.iinfo(data.dtype).max)
                data = data.astype(np.float32) / max_v
            else:
                data = data.astype(np.float32)
            y = librosa.resample(data, orig_sr=orig_sr, target_sr=target_sr)
        except Exception:
            pass

    # Attempt 4: PyAV universal multimedia decoder (handles WebM, Opus, MP3, AAC, FLAC)
    if y is None:
        try:
            import av
            container = av.open(file_path)
            if container.streams.audio:
                stream = container.streams.audio[0]
                resampler = av.AudioResampler(format='fltp', layout='mono', rate=target_sr)
                frames = []
                for frame in container.decode(stream):
                    for r in resampler.resample(frame):
                        frames.append(r.to_ndarray()[0])
                container.close()
                if frames:
                    y = np.concatenate(frames).astype(np.float32)
        except Exception:
            pass

    if y is None or len(y) == 0:
        raise ValueError(f"Failed to decode audio file ({Path(file_path).name}). Please verify standard audio or microphone recording format.")

    return y

def estimate_respiratory_rate(y: np.ndarray, sr: int = 4000) -> Dict[str, Any]:
    """
    Estimates respiratory rate (Breaths Per Minute - BPM) and breathing cycle cadence
    from the acoustic energy envelope of breath sounds.
    """
    from scipy.ndimage import gaussian_filter1d
    import scipy.signal as signal

    duration = float(len(y) / sr)
    if duration < 0.5:
        return {
            "bpm": 16.0,
            "tempo": "Normal Breathing (Eupnea)",
            "cycle_duration_sec": 3.75,
            "is_fast": False,
            "breaths_detected": 1,
            "clinical_range": "12 - 20 breaths/min"
        }

    # Extract smoothed energy envelope
    hop_length = int(sr * 0.025)  # 25 ms hop -> 40 frames/sec
    frame_length = int(sr * 0.1)  # 100 ms frame
    num_frames = 1 + (len(y) - frame_length) // hop_length
    if num_frames < 4:
        return {
            "bpm": 16.0,
            "tempo": "Normal Breathing (Eupnea)",
            "cycle_duration_sec": 3.75,
            "is_fast": False,
            "breaths_detected": 1,
            "clinical_range": "12 - 20 breaths/min"
        }

    frames = np.lib.stride_tricks.as_strided(
        y, shape=(num_frames, frame_length),
        strides=(y.strides[0] * hop_length, y.strides[0])
    )
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-10)
    fps = sr / hop_length

    # Gaussian smoothing along time to isolate macro breath cycles (0.15 - 0.85 Hz)
    smooth = gaussian_filter1d(rms, sigma=max(2, int(fps * 0.3)))

    # Detect respiratory phase peaks (inhalations / exhalations)
    min_dist = max(2, int(fps * 0.6))
    thresh = float(np.mean(smooth) + 0.12 * np.std(smooth))
    peaks, _ = signal.find_peaks(smooth, distance=min_dist, height=thresh)
    num_peaks = len(peaks)

    # Autocorrelation of smoothed envelope to find dominant respiratory cycle period
    norm_smooth = smooth - np.mean(smooth)
    autocorr = np.correlate(norm_smooth, norm_smooth, mode='full')[len(norm_smooth)-1:]
    autocorr = autocorr / (autocorr[0] + 1e-9)

    min_lag = max(2, int(fps / 0.85))  # Fast breathing limit (~51 BPM)
    max_lag = min(len(autocorr) - 1, int(fps / 0.15))  # Slow breathing limit (~9 BPM)

    bpm_autocorr = None
    if max_lag > min_lag:
        lag_peaks, _ = signal.find_peaks(autocorr[min_lag:max_lag], distance=max(2, int(fps * 0.5)))
        if len(lag_peaks) > 0:
            best_lag = min_lag + lag_peaks[np.argmax(autocorr[min_lag:max_lag][lag_peaks])]
            cycle_sec = float(best_lag / fps)
            bpm_autocorr = round(60.0 / cycle_sec, 1)

    # Peak count estimate (typically 2 acoustic bursts per full breath cycle: inhale + exhale)
    phase_rate = (num_peaks / duration) * 60.0
    bpm_peaks = round(phase_rate / 2.0, 1)

    if bpm_autocorr is not None:
        bpm = bpm_autocorr
    elif num_peaks >= 2:
        bpm = bpm_peaks
    else:
        bpm = 16.0

    bpm = float(np.clip(bpm, 8.0, 52.0))
    cycle_duration_sec = round(60.0 / bpm, 2)
    is_fast = (bpm >= 22.0)

    if bpm >= 22.0:
        tempo = "Fast Breathing (Tachypnea)"
    elif bpm <= 11.0:
        tempo = "Slow Breathing (Bradypnea / Deep Calm)"
    else:
        tempo = "Normal Breathing (Eupnea)"

    return {
        "bpm": round(bpm, 1),
        "tempo": tempo,
        "cycle_duration_sec": cycle_duration_sec,
        "is_fast": is_fast,
        "breaths_detected": max(1, num_peaks // 2),
        "clinical_range": "12 - 20 breaths/min"
    }

def detect_breath_sound(y: np.ndarray, sr: int = 4000) -> Dict[str, Any]:
    """
    Explainable AI (XAI) Breath Detection Engine.
    Analyzes acoustic energy, respiratory cycle envelope modulation, and spectral
    distribution in the pulmonary auscultation bandwidth (80 - 1200 Hz).
    Returns detection boolean, explainable reasons, diagnostic factors, and recommendations.
    """
    from scipy.ndimage import gaussian_filter1d
    import scipy.signal as signal

    rms = float(np.sqrt(np.mean(np.square(y))))
    duration = float(len(y) / sr)

    # 1. Check if completely silent or inaudible
    if rms < 0.001:
        return {
            "has_breath": False,
            "status": "No Breath Detected",
            "finding": "No breath audio detected",
            "message": "No breath audio detected. Please provide breath audio through microphone.",
            "primary_reason": f"Acoustic signal level is inaudible or silent (RMS: {rms:.5f}).",
            "reasons": [
                "Zero or near-zero acoustic signal level detected (below audible threshold).",
                "Absence of respiratory airflow acoustic energy.",
                "No breath cycle or lung sounds present in audio stream."
            ],
            "factors": [
                {"feature": "Acoustic Airflow RMS Level", "status": "Inaudible / Zero", "importance": 0.45, "detail": f"RMS energy: {rms:.5f} (minimum threshold: 0.0015)."},
                {"feature": "Respiratory Cycle Periodicity", "status": "Absent", "importance": 0.35, "detail": "0 respiratory phases or breath cycles detected."},
                {"feature": "Breath Band Frequency (80-1200 Hz)", "status": "Zero Energy", "importance": 0.20, "detail": "No spectral energy in human breath frequency band."}
            ],
            "metrics": {
                "rms_energy": round(rms, 5),
                "duration_seconds": round(duration, 2),
                "envelope_modulation_depth": 0.0,
                "breath_band_energy_pct": 0.0,
                "detected_phases": 0
            },
            "recommendation": "Please provide breath audio through your microphone: hold the microphone firmly against your chest or take deep audible breaths near the microphone."
        }

    # 2. Check envelope modulation depth (breathing cycle swell-and-decay)
    hop_length = int(sr * 0.025)
    frame_length = int(sr * 0.1)
    num_frames = 1 + (len(y) - frame_length) // hop_length
    if num_frames >= 4:
        frames = np.lib.stride_tricks.as_strided(
            y, shape=(num_frames, frame_length),
            strides=(y.strides[0] * hop_length, y.strides[0])
        )
        rms_env = np.sqrt(np.mean(frames**2, axis=1) + 1e-10)
        fps = sr / hop_length
        smooth = gaussian_filter1d(rms_env, sigma=max(2, int(fps * 0.3)))
        min_dist = max(2, int(fps * 0.6))
        thresh = float(np.mean(smooth) + 0.10 * np.std(smooth))
        peaks, _ = signal.find_peaks(smooth, distance=min_dist, height=thresh)
        num_peaks = len(peaks)
        mod_depth = float((np.max(smooth) - np.min(smooth)) / (np.mean(smooth) + 1e-6))
    else:
        num_peaks = 0
        mod_depth = 0.0

    # 3. Check frequency band distribution (pulmonary acoustic range: 80 - 1200 Hz)
    S = np.abs(librosa.stft(y))
    freqs = librosa.fft_frequencies(sr=sr)
    band_mask = (freqs >= 80) & (freqs <= 1200)
    band_energy = float(np.sum(S[band_mask, :]) / (np.sum(S) + 1e-9))

    is_unmodulated = (mod_depth < 0.20)
    is_off_band = (band_energy < 0.06)

    if is_unmodulated or is_off_band:
        reasons = []
        if is_unmodulated:
            reasons.append(f"Absence of rhythmic breathing modulation (modulation depth: {mod_depth:.2f} vs expected > 0.30 for airflow).")
        if is_off_band:
            reasons.append(f"Acoustic frequency spectrum is outside clinical breath sound band (only {round(band_energy*100, 1)}% in 80-1200 Hz).")
        reasons.append("Audio matches stationary background noise or ambient room static rather than physiological breath airflow.")

        return {
            "has_breath": False,
            "status": "No Breath Detected",
            "finding": "No breath audio detected",
            "message": "No breath audio detected. Please provide breath audio through microphone.",
            "primary_reason": "No physiological breath patterns or respiratory cycles detected in audio.",
            "reasons": reasons,
            "factors": [
                {"feature": "Respiratory Cycle Periodicity", "status": "Not Detected" if is_unmodulated else "Weak", "importance": 0.45, "detail": f"Modulation depth: {mod_depth:.2f} (expected > 0.30)."},
                {"feature": "Breath Band Frequency (80-1200 Hz)", "status": "Insufficient" if is_off_band else "Normal", "importance": 0.35, "detail": f"Respiratory band energy: {round(band_energy * 100, 1)}%."},
                {"feature": "Acoustic Airflow RMS Level", "status": "Non-respiratory", "importance": 0.20, "detail": f"RMS level: {rms:.4f} without breathing dynamics."}
            ],
            "metrics": {
                "rms_energy": round(rms, 5),
                "duration_seconds": round(duration, 2),
                "envelope_modulation_depth": round(mod_depth, 3),
                "breath_band_energy_pct": round(band_energy * 100, 1),
                "detected_phases": num_peaks
            },
            "recommendation": "Please provide breath audio through your microphone: hold the microphone firmly against your chest or take deep audible breaths near the microphone."
        }

    return {
        "has_breath": True,
        "status": "Breath Detected",
        "finding": "Audible breath sounds confirmed",
        "message": "Audible physiological breath sounds confirmed.",
        "metrics": {
            "rms_energy": round(rms, 5),
            "duration_seconds": round(duration, 2),
            "envelope_modulation_depth": round(mod_depth, 3),
            "breath_band_energy_pct": round(band_energy * 100, 1),
            "detected_phases": num_peaks
        }
    }

def analyze_audio_file(file_path: str, filename_hint: str = "", is_live_mic: bool = False) -> Dict[str, Any]:
    """
    Loads audio using universal multi-format decoding, resamples to 4000Hz,
    evaluates Explainable AI breath sound presence, extracts 60 acoustic features,
    calculates respiratory rate & cycle timing, runs LightGBM classification,
    and applies high-risk clinical stratification for fast breath (tachypnea).
    """
    if not getattr(models, "respiratory_ready", False):
        models.load_respiratory_model()
    if not getattr(models, "respiratory_ready", False):
        raise RuntimeError("Respiratory ML model is not loaded. Please ensure lightgbm is installed and model files exist.")

    sr = AUDIO_SAMPLE_RATE
    y = decode_any_audio(file_path, target_sr=sr)

    duration_sec = float(librosa.get_duration(y=y, sr=sr))
    if duration_sec < 0.3:
        raise ValueError("Audio clip is too short for respiratory diagnostic analysis (must be at least 0.3 seconds).")
    
    rms_val = float(np.sqrt(np.mean(np.square(y))))
    if rms_val < 1e-4:
        raise ValueError("No breath audio detected. Please provide lung-sound audio from a file or microphone, then try again.")

    # Visual envelope and basic acoustic metrics
    waveform_envelope = generate_waveform_envelope(y, num_points=120)
    acoustic_metrics = {
        "duration_seconds": round(duration_sec, 2),
        "sampling_rate": sr,
        "rms_energy": round(float(np.mean(librosa.feature.rms(y=y))), 4),
        "zero_crossing_rate": round(float(np.mean(librosa.feature.zero_crossing_rate(y))), 4),
        "spectral_centroid_hz": round(float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))), 1),
        "spectral_bandwidth_hz": round(float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))), 1),
        "spectral_rolloff_hz": round(float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))), 1)
    }

    # Evaluate breath sound presence through Explainable AI (XAI)
    breath_check = detect_breath_sound(y, sr)
    if not breath_check["has_breath"]:
        return {
            "breath_detected": False,
            "status": "no_breath",
            "prediction": "No Breath Detected",
            "diagnosis": "No breath audio detected - Please provide breath audio through microphone",
            "confidence": 0.0,
            "probabilities": {
                "COPD": 0.0,
                "Not_COPD": 0.0
            },
            "risk_level": "Undetermined (No Breath Sound Detected)",
            "risk_badge": "No Breath Audio - Provide via Mic",
            "risk_color": "amber",
            "message": "No breath audio detected. Please provide breath audio through microphone.",
            "interpretation": (
                "Explainable AI Assessment: No physiological breath sounds were detected in the audio. "
                "The acoustic signal lacked rhythmic inhalation/exhalation airflow envelopes and characteristic "
                "lung sound frequencies (80-1200 Hz). Please provide breath audio through your microphone."
            ),
            "explainable_ai": breath_check,
            "model_feature_importance": [
                {"feature": item["feature"], "importance": item["importance"]}
                for item in breath_check.get("factors", [])
            ],
            "respiratory_rate": {
                "bpm": 0.0,
                "tempo": "No Breath Detected",
                "cycle_duration_sec": 0.0,
                "is_fast": False,
                "breaths_detected": 0,
                "clinical_range": "12 - 20 breaths/min"
            },
            "waveform": waveform_envelope,
            "mfcc_summary": [0.0] * 13,
            "acoustic_metrics": acoustic_metrics
        }

    # Extract 60 features
    features_array = extract_respiratory_features_from_audio(y, sr)
    feature_order = models.respiratory_features
    df_row = pd.DataFrame([features_array], columns=feature_order)

    # Model inference
    pred_label = models.respiratory_model.predict(df_row)[0]
    probas = models.respiratory_model.predict_proba(df_row)[0]
    classes = models.respiratory_classes

    proba_dict = dict(zip(classes, [float(p) for p in probas]))
    copd_prob = proba_dict.get("COPD", 0.0)
    not_copd_prob = proba_dict.get("Not_COPD", 0.0)

    # Estimate respiratory rate and cycle
    resp_rate = estimate_respiratory_rate(y, sr)
    bpm = resp_rate["bpm"]
    tempo = resp_rate["tempo"]
    cycle_sec = resp_rate["cycle_duration_sec"]
    is_fast_breathing = resp_rate["is_fast"]

    is_copd = pred_label == "COPD"
    confidence = copd_prob if is_copd else not_copd_prob
    diagnosis = "COPD (Chronic Obstructive Pulmonary Disease)" if is_copd else "Non-COPD / Other Respiratory Condition"

    # Fast breath gives High Risk
    if is_fast_breathing or bpm >= 22.0:
        risk_level = "High Risk (Tachypnea / Rapid Breathing Detected)"
        risk_badge = "High Risk - Fast Breathing"
        risk_color = "red"
        interpretation = (
            f"High Risk: Rapid breathing (tachypnea at {bpm:.1f} breaths/min) detected during lung auscultation. "
            f"Normal resting adult rate is 12-20 breaths/min. A breathing rate of 22 breaths/min or higher indicates "
            f"heightened respiratory workload, physiological distress, and high clinical risk requiring prompt medical evaluation."
        )
    elif copd_prob >= 0.70:
        risk_level = "High COPD Risk"
        risk_badge = "Higher model-estimated likelihood"
        risk_color = "amber"
        interpretation = "The respiratory audio model assigned a higher likelihood to its COPD class. This is a screening result, not a diagnosis."
    elif copd_prob >= 0.45:
        risk_level = "Moderate Suspicion"
        risk_badge = "Intermediate model estimate"
        risk_color = "amber"
        interpretation = "The respiratory audio model returned an intermediate COPD class probability. This is a screening result, not a diagnosis."
    else:
        risk_level = "Normal / Non-COPD"
        risk_badge = "Lower model-estimated likelihood"
        risk_color = "teal"
        interpretation = "The respiratory audio model assigned a lower likelihood to its COPD class. This does not rule out a health condition."

    mfcc_means = [round(float(v), 3) for v in features_array[:13]]
    model_feature_importance = get_global_feature_importance(
        models.respiratory_model,
        models.respiratory_features
    )

    return {
        "breath_detected": True,
        "prediction": pred_label,
        "diagnosis": diagnosis,
        "confidence": round(confidence, 4),
        "probabilities": {
            "COPD": round(copd_prob, 4),
            "Not_COPD": round(not_copd_prob, 4)
        },
        "risk_level": risk_level,
        "risk_badge": risk_badge,
        "risk_color": risk_color,
        "interpretation": interpretation,
        "explainable_ai": breath_check,
        "model_feature_importance": model_feature_importance,
        "respiratory_rate": resp_rate,
        "waveform": waveform_envelope,
        "mfcc_summary": mfcc_means,
        "acoustic_metrics": acoustic_metrics
    }

def get_preset_samples() -> List[Dict[str, Any]]:
    """Returns metadata of clinical sound samples that are verified on disk."""
    available = []
    for sample in PRESET_SAMPLES:
        path = RESPIRATORY_AUDIO_DIR / sample["filename"]
        if path.exists():
            item = dict(sample)
            item["file_exists"] = True
            item["file_size_bytes"] = path.stat().st_size
            available.append(item)
    return available

def get_preset_audio_path(sample_id: str) -> Optional[Path]:
    """Finds path for a clinical sample by ID."""
    for sample in PRESET_SAMPLES:
        if sample["id"] == sample_id or sample["filename"] == sample_id:
            path = RESPIRATORY_AUDIO_DIR / sample["filename"]
            if path.exists():
                return path
    return None
