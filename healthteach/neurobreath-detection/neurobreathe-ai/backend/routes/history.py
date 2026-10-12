"""
NeuroBreathe AI - Patient Diagnostic Test History API Endpoints
Enables users to save test outcomes, review past screenings,
and reload comprehensive diagnostic reports.
"""

from typing import Optional, Dict, Any, List
from fastapi import APIRouter, HTTPException, Header, Query
from pydantic import BaseModel, Field

from backend.database import (
    get_user_from_token,
    add_history_record,
    get_user_history,
    delete_history_record,
    clear_user_history
)
from backend.routes.auth import extract_token

router = APIRouter(prefix="/api/history", tags=["Patient Test History"])

class HistoryCreateRequest(BaseModel):
    disease: Optional[str] = Field(None, description="'parkinson' or 'respiratory'")
    disease_category: Optional[str] = Field(None, description="Alias for disease")
    test_type: Optional[str] = Field("composite", description="e.g. 'composite', 'vocal', 'spiral', 'auscultation', 'spirometry'")
    test_title: Optional[str] = Field(None, description="Human-readable title for test")
    diagnosis: Optional[str] = Field(None, description="Diagnosis verdict text")
    primary_verdict: Optional[str] = Field(None, description="Alias for diagnosis")
    risk_level: Optional[str] = Field("Normal / Evaluated", description="Risk stratum badge text")
    risk_color: Optional[str] = Field(None, description="'red', 'amber', or 'emerald'")
    score: Optional[float] = Field(None, description="Confidence or weighted risk index percentage")
    risk_score: Optional[float] = Field(None, description="Alias for score")
    summary: Optional[str] = Field("", description="Plain-language diagnostic summary")
    metrics: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Key acoustic and kinematic metrics")
    test_data: Optional[Dict[str, Any]] = Field(default=None, description="Alias for metrics")
    patient_name: Optional[str] = Field(None, description="Optional patient name")
    patient_id: Optional[str] = Field(None, description="Optional patient ID")

@router.get("")
async def get_history(
    disease: Optional[str] = Query(None, description="Optional filter by 'parkinson' or 'respiratory'"),
    limit: Optional[int] = Query(100, ge=1, le=500),
    authorization: Optional[str] = Header(None),
    token: Optional[str] = Query(None)
):
    """Retrieves chronological test records for authenticated user."""
    auth_token = extract_token(authorization, token)
    if not auth_token:
        raise HTTPException(status_code=401, detail="Authentication required to view diagnostic history.")

    user = get_user_from_token(auth_token)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid session. Please log in.")

    history_records = get_user_history(user["id"], disease_filter=disease, limit=limit or 100)
    return {
        "status": "success",
        "user_id": user["id"],
        "count": len(history_records),
        "history": history_records
    }

@router.post("")
async def create_history_record(
    req: HistoryCreateRequest,
    authorization: Optional[str] = Header(None),
    token: Optional[str] = Query(None)
):
    """Saves a completed diagnostic screening test to patient history."""
    auth_token = extract_token(authorization, token)
    if not auth_token:
        raise HTTPException(status_code=401, detail="Authentication required to save diagnostic history.")

    user = get_user_from_token(auth_token)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid session. Please log in.")

    disease = (req.disease or req.disease_category or "parkinson").lower().strip()
    test_type = req.test_type.strip() if req.test_type else "composite"
    test_title = req.test_title or req.test_type or "Clinical Diagnostic Screening"
    diagnosis = req.diagnosis or req.primary_verdict or "Screening Completed"
    risk_level = req.risk_level or "Evaluated"

    if req.risk_color:
        risk_color = req.risk_color.strip()
    elif "high" in risk_level.lower() or "elevated" in risk_level.lower() or "copd" in diagnosis.lower() or "parkinson" in diagnosis.lower():
        risk_color = "red"
    elif "mod" in risk_level.lower() or "concern" in risk_level.lower():
        risk_color = "amber"
    else:
        risk_color = "emerald"

    if req.score is not None:
        score_val = float(req.score)
    elif req.risk_score is not None:
        score_val = float(req.risk_score)
    else:
        score_val = 0.0

    metrics_payload = req.metrics if (req.metrics and len(req.metrics) > 0) else (req.test_data or {})
    if req.patient_name and "patient_name" not in metrics_payload:
        metrics_payload["patient_name"] = req.patient_name
    if req.patient_id and "patient_id" not in metrics_payload:
        metrics_payload["patient_id"] = req.patient_id

    history_id = add_history_record(
        user_id=user["id"],
        disease=disease,
        test_type=test_type,
        test_title=test_title,
        diagnosis=diagnosis,
        risk_level=risk_level,
        risk_color=risk_color,
        score=score_val,
        summary=req.summary or "",
        metrics_json=metrics_payload
    )

    return {
        "status": "success",
        "history_id": history_id,
        "message": f"Saved {test_title} to patient record."
    }

@router.delete("/{history_id}")
async def delete_record(
    history_id: int,
    authorization: Optional[str] = Header(None),
    token: Optional[str] = Query(None)
):
    """Deletes a specific test record from patient history."""
    auth_token = extract_token(authorization, token)
    if not auth_token:
        raise HTTPException(status_code=401, detail="Authentication required.")

    user = get_user_from_token(auth_token)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid session. Please log in.")

    success = delete_history_record(user["id"], history_id)
    if not success:
        raise HTTPException(status_code=404, detail="History record not found or unauthorized.")

    return {
        "status": "success",
        "message": "Record removed from history."
    }

@router.delete("")
async def clear_all_history(
    authorization: Optional[str] = Header(None),
    token: Optional[str] = Query(None)
):
    """Clears entire diagnostic history for currently logged-in user."""
    auth_token = extract_token(authorization, token)
    if not auth_token:
        raise HTTPException(status_code=401, detail="Authentication required.")

    user = get_user_from_token(auth_token)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid session. Please log in.")

    clear_user_history(user["id"])
    return {
        "status": "success",
        "message": "Diagnostic test history cleared."
    }
