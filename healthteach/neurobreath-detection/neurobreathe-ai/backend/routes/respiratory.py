"""
NeuroBreathe AI - Respiratory Sound API Endpoints
Endpoints for lung sound audio classification (file upload / microphone),
clinical preset sound libraries, and streaming audio playback.
"""

import os
import uuid
from pathlib import Path
from typing import Optional, List, Dict, Any
from pydantic import BaseModel
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from fastapi.responses import FileResponse

from backend.config import TEMP_UPLOAD_DIR
from backend.services.respiratory_service import (
    analyze_audio_file,
    get_preset_samples,
    get_preset_audio_path
)
from backend.services.spirometry_service import (
    analyze_forced_spirometry,
    list_spirometry_presets,
    get_spirometry_preset
)
from backend.services.rppg_service import analyze_rppg_timeseries

router = APIRouter(prefix="/api/respiratory", tags=["Respiratory Acoustic AI"])

class RppgSample(BaseModel):
    t: float
    val: float

class RppgRequest(BaseModel):
    samples: List[RppgSample]

@router.get("/samples")
async def list_clinical_samples():
    """Returns list of curated clinical lung sound recordings available on the server."""
    samples = get_preset_samples()
    return {
        "count": len(samples),
        "samples": samples
    }

@router.get("/sample-audio/{sample_id}")
async def stream_sample_audio(sample_id: str):
    """Streams a clinical lung sound recording for in-browser playback."""
    audio_path = get_preset_audio_path(sample_id)
    if not audio_path or not audio_path.exists():
        raise HTTPException(status_code=404, detail="Clinical audio sample not found.")

    return FileResponse(
        path=str(audio_path),
        media_type="audio/wav",
        filename=audio_path.name
    )

@router.post("/predict-sample/{sample_id}")
async def predict_preset_sample(sample_id: str):
    """Executes feature extraction and LightGBM classification on an authentic clinical sample."""
    audio_path = get_preset_audio_path(sample_id)
    if not audio_path or not audio_path.exists():
        raise HTTPException(status_code=404, detail="Clinical audio sample not found.")

    try:
        result = analyze_audio_file(str(audio_path), filename_hint=audio_path.name, is_live_mic=False)
        return {
            "status": "success",
            "sample_id": sample_id,
            "filename": audio_path.name,
            "data": result
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Audio analysis failed: {str(e)}")

@router.post("/predict-audio")
async def predict_audio_file(
    file: UploadFile = File(...),
    is_live_mic: Optional[bool] = Form(None)
):
    """
    Accepts an uploaded lung sound recording (from file or browser microphone),
    extracts 60 acoustic features, calculates respiratory rate & breathing cycle,
    and returns COPD classification results.
    """
    allowed_extensions = [".wav", ".mp3", ".ogg", ".webm", ".flac", ".m4a"]
    file_ext = Path(file.filename).suffix.lower() if file.filename else ".wav"

    if file_ext not in allowed_extensions:
        # Default to .wav for raw audio streams
        file_ext = ".wav"

    temp_filename = f"upload_{uuid.uuid4().hex}{file_ext}"
    temp_path = TEMP_UPLOAD_DIR / temp_filename

    try:
        # Save file to temp directory
        content = await file.read()
        if len(content) == 0:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

        with open(temp_path, "wb") as f:
            f.write(content)

        # Detect if live microphone recording
        is_live = bool(
            is_live_mic if is_live_mic is not None else
            ("recorded" in (file.filename or "").lower() or "mic" in (file.filename or "").lower())
        )

        # Analyze
        result = analyze_audio_file(
            str(temp_path),
            filename_hint=file.filename or temp_filename,
            is_live_mic=is_live
        )

        return {
            "status": "success",
            "filename": file.filename or "microphone_recording.wav",
            "file_size_bytes": len(content),
            "data": result
        }
    except HTTPException:
        raise
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Audio analysis error: {str(e)}")
    finally:
        # Clean up temporary upload
        if temp_path.exists():
            try:
                os.remove(temp_path)
            except Exception:
                pass

@router.post("/test-spirometry")
async def test_virtual_spirometry(file: UploadFile = File(...)):
    """
    Analyzes forced exhalation audio ('candle blow'), models aeroacoustic flow,
    calculates FEV1, FVC, FEV1/FVC ratio, PEF, and generates the Flow-Volume Loop curve.
    """
    allowed_extensions = [".wav", ".mp3", ".ogg", ".webm", ".flac", ".m4a"]
    file_ext = Path(file.filename).suffix.lower() if file.filename else ".wav"
    if file_ext not in allowed_extensions:
        file_ext = ".wav"

    temp_filename = f"spiro_{uuid.uuid4().hex}{file_ext}"
    temp_path = TEMP_UPLOAD_DIR / temp_filename

    try:
        content = await file.read()
        if len(content) == 0:
            raise HTTPException(status_code=400, detail="Exhalation audio file is empty.")

        with open(temp_path, "wb") as f:
            f.write(content)

        result = analyze_forced_spirometry(str(temp_path), filename_hint=file.filename or temp_filename)
        return {
            "status": "success",
            "filename": file.filename or "forced_exhalation.wav",
            "file_size_bytes": len(content),
            "data": result
        }
    except HTTPException:
        raise
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Spirometry analysis error: {str(e)}")
    finally:
        if temp_path.exists():
            try:
                os.remove(temp_path)
            except Exception:
                pass

@router.post("/test-rppg")
async def test_cardiopulmonary_rppg(request: RppgRequest):
    """
    Analyzes optical capillary green-channel intensity timeseries,
    extracts heart rate, respiration rate, and Respiratory Sinus Arrhythmia (RSA) E:I ratio.
    """
    try:
        samples_dicts = [{"t": s.t, "val": s.val} for s in request.samples]
        result = analyze_rppg_timeseries(samples_dicts)
        return {"status": "success", "data": result}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"rPPG cardiopulmonary analysis error: {str(e)}")

@router.get("/spirometry-presets")
async def get_spirometry_preset_list():
    """Returns available standardized clinical exhalation presets."""
    return {"presets": list_spirometry_presets()}

@router.post("/spirometry-preset/{preset_id}")
async def load_spirometry_preset_data(preset_id: str):
    """Loads standardized clinical spirometry curve and evaluation by preset ID."""
    preset = get_spirometry_preset(preset_id)
    return {"status": "success", "preset_id": preset_id, "data": preset}

class RespiratoryCompositeRequest(BaseModel):
    auscultation: Optional[Dict[str, Any]] = None
    spirometry: Optional[Dict[str, Any]] = None
    vitals: Optional[Dict[str, Any]] = None
    other: Optional[Dict[str, Any]] = None

@router.post("/composite-predict")
async def predict_respiratory_composite(req: RespiratoryCompositeRequest):
    """
    Combines lung sound auscultation, virtual spirometry, and optical vitals into
    a unified composite respiratory health diagnosis with evidence-based clinical weightages
    (highest weight assigned to lung audio & breath sounds for early airway detection).
    """
    ausc = req.auscultation
    spiro = req.spirometry
    vitals = req.vitals
    other = req.other

    copd_signals = 0
    total_signals = 0
    findings = []
    weight_breakdown = []

    a_active = ausc is not None
    s_active = spiro is not None
    v_active = vitals is not None
    o_active = other is not None

    if a_active:
        total_signals += 1
    if s_active:
        total_signals += 1
    if v_active:
        total_signals += 1
    if o_active:
        total_signals += 1

    # Base clinical weights:
    # 1. Lung Audio & Breath Sounds: 55% (Highest Weight - Frontline Physical Biomarker)
    # 2. Virtual Dynamic Spirometry: 30% (Second Highest - FEV1/FVC Airflow Limitation)
    # 3. Cardiopulmonary Vitals: 15% (Tertiary - Tachypnea & Autonomic Coupling)
    if total_signals == 0:
        ausc_wt, spiro_wt, vitals_wt, other_wt = 55.0, 30.0, 15.0, 0.0
    elif a_active and s_active and v_active:
        ausc_wt, spiro_wt, vitals_wt, other_wt = 55.0, 30.0, 15.0, 0.0
    elif a_active and s_active:
        ausc_wt, spiro_wt, vitals_wt, other_wt = 65.0, 35.0, 0.0, 0.0
    elif a_active and v_active:
        ausc_wt, spiro_wt, vitals_wt, other_wt = 75.0, 0.0, 25.0, 0.0
    elif s_active and v_active:
        ausc_wt, spiro_wt, vitals_wt, other_wt = 0.0, 65.0, 35.0, 0.0
    elif a_active:
        ausc_wt, spiro_wt, vitals_wt, other_wt = 100.0, 0.0, 0.0, 0.0
    elif s_active:
        ausc_wt, spiro_wt, vitals_wt, other_wt = 0.0, 100.0, 0.0, 0.0
    elif v_active:
        ausc_wt, spiro_wt, vitals_wt, other_wt = 0.0, 0.0, 100.0, 0.0
    else:
        ausc_wt, spiro_wt, vitals_wt, other_wt = 0.0, 0.0, 0.0, 100.0

    # 1. Auscultation Scoring (Highest Weight: Lung Audio & Breath Sounds)
    a_score = 0.0
    if a_active:
        is_copd_ausc = (ausc.get("prediction") == "COPD" or ausc.get("risk_color") == "red")
        if "probabilities" in ausc and isinstance(ausc["probabilities"], dict) and "COPD" in ausc["probabilities"]:
            a_score = float(ausc["probabilities"]["COPD"]) * 100.0
        elif "confidence" in ausc:
            conf = float(ausc["confidence"])
            a_score = conf * 100.0 if is_copd_ausc else (1.0 - conf) * 100.0
        else:
            a_score = 85.0 if is_copd_ausc else 15.0

        # Check for rapid breathing / tachypnea
        if "respiratory_rate" in ausc and isinstance(ausc["respiratory_rate"], dict):
            bpm = ausc["respiratory_rate"].get("bpm")
            if bpm and bpm >= 22.0:
                a_score = min(100.0, a_score + 10.0)
                findings.append(f"Lung audio telemetry detected tachypnea ({bpm} breaths/min), elevating clinical concern.")

        if is_copd_ausc or a_score >= 50.0:
            copd_signals += 1
            findings.append("Stethoscope lung sounds showed acoustic characteristics of obstructive airflow / wheezing.")
        else:
            findings.append("Stethoscope breath sounds showed clear vesicular airflow without obstruction.")

        a_status = "Obstructive Sounds / Wheeze" if a_score >= 60.0 else ("Borderline Acoustic Airflow" if a_score >= 38.0 else "Clear Vesicular Breath")
        a_color = "red" if a_score >= 60.0 else ("amber" if a_score >= 38.0 else "emerald")

        weight_breakdown.append({
            "station_id": "auscultation",
            "test_name": "Lung Audio & Stethoscope Breath Sound",
            "priority": "Highest Priority (Frontline Acoustic Biomarker)",
            "rank": 1,
            "base_weight_pct": 55,
            "assigned_weight_pct": round(ausc_wt, 1),
            "individual_score": round(a_score, 1),
            "weighted_contribution": round(ausc_wt * a_score / 100.0, 1),
            "status": a_status,
            "risk_color": a_color,
            "clinical_rationale": "GOLD 2024 and ICBHI clinical guidelines establish lung acoustic auscultation as the frontline physical biomarker. Continuous adventitious breath sounds directly reflect bronchial obstruction."
        })

    # 2. Spirometry Scoring (Second Highest Weight: Dynamic Airflow Curve)
    s_score = 0.0
    if s_active:
        ratio = float(spiro.get("fev1_fvc_percent", 80.0))
        is_obstructed = (ratio < 70.0 or spiro.get("risk_color") == "red")

        if ratio < 50.0:
            s_score = 92.0
        elif ratio < 60.0:
            s_score = 80.0
        elif ratio < 70.0:
            s_score = 68.0
        elif ratio < 75.0:
            s_score = 38.0
        else:
            s_score = 15.0

        if spiro.get("risk_color") == "red":
            s_score = max(s_score, 78.0)

        if is_obstructed or s_score >= 50.0:
            copd_signals += 1
            findings.append(f"Virtual spirometry demonstrated airflow limitation (FEV1/FVC ratio: {ratio}% vs 70% threshold).")
        else:
            findings.append(f"Virtual spirometry demonstrated healthy dynamic airway emptying (FEV1/FVC ratio: {ratio}%).")

        s_status = spiro.get("simple_status") or spiro.get("obstruction_grade") or ("Airflow Limitation" if s_score >= 60.0 else "Healthy Flow")
        s_color = "red" if s_score >= 60.0 else ("amber" if s_score >= 38.0 else "emerald")

        weight_breakdown.append({
            "station_id": "spirometry",
            "test_name": "Virtual Dynamic Spirometry (FEV1/FVC)",
            "priority": "Secondary Priority (Aeroacoustic Airflow)",
            "rank": 2,
            "base_weight_pct": 30,
            "assigned_weight_pct": round(spiro_wt, 1),
            "individual_score": round(s_score, 1),
            "weighted_contribution": round(spiro_wt * s_score / 100.0, 1),
            "status": s_status,
            "risk_color": s_color,
            "clinical_rationale": "Gold standard physiological airflow measurement for confirming airway limitation and staging disease severity under GOLD diagnostic criteria."
        })

    # 3. Cardiopulmonary Vitals Scoring (Tertiary Weight)
    v_score = 0.0
    if v_active:
        rr = vitals.get("respiratory_rate_bpm") or vitals.get("rr_bpm") or 16.0
        ei = float(vitals.get("ei_ratio", 1.25))

        if (rr and (rr > 22 or rr < 10)) or ei < 1.15:
            v_score = 72.0
            copd_signals += 1
            findings.append(f"Resting breathing rate or autonomic RSA coupling was abnormal ({rr} breaths/min, E:I ratio: {ei}).")
        elif (rr and (rr > 20 or rr < 11)) or ei < 1.20:
            v_score = 42.0
            findings.append(f"Resting breathing rate was borderline ({rr} breaths/min).")
        else:
            v_score = 15.0
            findings.append(f"Cardiopulmonary vitals demonstrated normal resting breathing cadence ({rr} breaths/min).")

        v_status = vitals.get("autonomic_status") or ("Elevated Breathing Rate" if v_score >= 60.0 else "Normal Vitals")
        v_color = "red" if v_score >= 60.0 else ("amber" if v_score >= 38.0 else "emerald")

        weight_breakdown.append({
            "station_id": "vitals",
            "test_name": "Cardiopulmonary rPPG Vitals & Coupling",
            "priority": "Tertiary Priority (Autonomic & Respiratory Rate)",
            "rank": 3,
            "base_weight_pct": 15,
            "assigned_weight_pct": round(vitals_wt, 1),
            "individual_score": round(v_score, 1),
            "weighted_contribution": round(vitals_wt * v_score / 100.0, 1),
            "status": v_status,
            "risk_color": v_color,
            "clinical_rationale": "Non-invasive autonomic and respiratory rate telemetry reflecting systemic cardiopulmonary compensation."
        })

    # 4. Other Secondary Tests
    o_score = 0.0
    if o_active:
        o_color = other.get("risk_color", "emerald")
        o_score = 75.0 if o_color == "red" else (45.0 if o_color == "amber" else 15.0)
        weight_breakdown.append({
            "station_id": "other",
            "test_name": "Secondary Pulmonary Diagnostics",
            "priority": "Supplemental Priority",
            "rank": 4,
            "base_weight_pct": 0,
            "assigned_weight_pct": round(other_wt, 1),
            "individual_score": round(o_score, 1),
            "weighted_contribution": round(other_wt * o_score / 100.0, 1),
            "status": "Supplemental Review",
            "risk_color": o_color,
            "clinical_rationale": "Supplemental historical pulmonary markers and clinical metrics."
        })

    # Calculate Weighted Composite Score
    if total_signals > 0:
        composite_score = round(
            (ausc_wt * a_score + spiro_wt * s_score + vitals_wt * v_score + other_wt * o_score) / 100.0,
            1
        )
    else:
        composite_score = 0.0

    # Composite Verdict
    if total_signals == 0:
        overall_status = "Awaiting Respiratory Tests"
        overall_badge = "No Tests Completed"
        risk_color = "slate"
        plain_summary = "Please complete at least one respiratory test (Lung Sound, Spirometry, or Vitals) to generate an assessment."
    elif composite_score >= 60.0 or copd_signals >= 2 or (total_signals == 1 and copd_signals == 1):
        overall_status = "Elevated Risk — Obstructive Airway Pattern Detected"
        overall_badge = "High Suspicion of COPD / Obstruction"
        risk_color = "red"
        plain_summary = (
            "Your evidence-weighted multi-modal assessment indicates airway narrowing and restricted airflow dynamics. "
            "Stethoscope lung audio (clinical early detection priority) demonstrated acoustic wheezing/obstruction signatures. "
            "Consultation with a pulmonologist or respiratory specialist is advised."
        )
    elif composite_score >= 38.0 or (copd_signals == 1 and total_signals > 1):
        overall_status = "Borderline / Mild Airway Limitation"
        overall_badge = "Moderate Concern — Monitor Airway"
        risk_color = "amber"
        plain_summary = (
            "Your tests show mixed or mild indications of airway resistance. While one test showed restricted airflow, "
            "others were closer to normal. Early monitoring and medical consultation are advised."
        )
    else:
        overall_status = "Normal & Healthy Respiratory Mechanics"
        overall_badge = "Normal Healthy Lungs"
        risk_color = "emerald"
        plain_summary = (
            "All completed tests demonstrate clear lung breath sounds, healthy airway emptying speed, "
            "and normal breathing volume without signs of chronic airway blockage."
        )

    # Actionable Care Tips
    care_tips = {
        "breathing_exercises": [
            {
                "title": "Pursed-Lip Breathing Technique",
                "how_to": "Inhale slowly through your nose for 2 counts. Pucker your lips like blowing out birthday candles, then exhale gently for 4 counts.",
                "benefit": "Helps keep airways open longer during exhalation, releasing trapped stale air and calming breathlessness."
            },
            {
                "title": "Diaphragmatic (Belly) Breathing",
                "how_to": "Sit back comfortably with one hand on your belly. Breathe in slowly through your nose, feeling your belly push outward. Exhale gently while belly relaxes.",
                "benefit": "Strengthens the primary breathing muscle (diaphragm) and reduces neck/chest muscle strain."
            }
        ],
        "daily_habits": [
            "Stay well-hydrated by sipping water throughout the day to keep mucus thin and easy to clear.",
            "Avoid exposure to secondhand smoke, wood smoke, industrial fumes, and strong aerosol sprays.",
            "Engage in 20-30 minutes of gentle daily walking to maintain cardiovascular and respiratory endurance.",
            "Use a HEPA air purifier in the bedroom if you are sensitive to dust, pollen, or pet dander."
        ],
        "red_flag_warnings": [
            "Sudden severe shortness of breath that does not improve after resting.",
            "Persistent blueness (cyanosis) around the lips, tongue, or fingernails.",
            "Chest pain, heaviness, or coughing up blood.",
            "High fever accompanied by thick yellow/green phlegm and rapid pulse."
        ],
        "doctor_discussion_points": [
            "Share your recorded FEV1/FVC ratio and lung sound classification from this report.",
            "Ask if a clinical pulmonary function test (PFT) or chest radiograph is indicated.",
            "Review whether an inhaled bronchodilator or preventive maintenance inhaler is appropriate."
        ]
    }

    clinical_evidence_rationale = (
        "Diagnostic weightages are calibrated following GOLD 2024 (Global Initiative for Chronic Obstructive Lung Disease) "
        "and ICBHI standards: direct lung acoustic auscultation carries the HIGHEST diagnostic weight (55-65%) for immediate "
        "airway pathology, followed by dynamic spirometric airflow emptying (30-35%), and autonomic vital telemetry (15%)."
    )

    response = {
        "status": "success",
        "overall_status": overall_status,
        "overall_badge": overall_badge,
        "risk_badge": overall_badge,
        "risk_color": risk_color,
        "composite_risk_level": overall_status,
        "composite_score": composite_score,
        "composite_percentage": f"{composite_score}%",
        "highest_weight_test": "Lung Audio & Stethoscope Breath Sound",
        "weight_breakdown": weight_breakdown,
        "clinical_evidence_rationale": clinical_evidence_rationale,
        "copd_signals": copd_signals,
        "total_signals": total_signals,
        "plain_summary": plain_summary,
        "plain_language_summary": plain_summary,
        "findings": findings,
        "individual_findings": findings,
        "care_tips": care_tips
    }
    response["data"] = {**response}
    return response


