"""
NeuroBreathe AI - Authentication API Endpoints
Endpoints for user registration, login, profile check, and logout.
"""

from typing import Optional, Dict, Any
from fastapi import APIRouter, HTTPException, Header, Query
from pydantic import BaseModel, EmailStr, Field

from backend.database import (
    create_user,
    get_user_by_email,
    authenticate_user,
    create_session,
    get_user_from_token,
    delete_session
)

router = APIRouter(prefix="/api/auth", tags=["Authentication"])

class RegisterRequest(BaseModel):
    email: str = Field(..., description="Patient / Clinician email address")
    password: str = Field(..., min_length=5, description="Account password (min 5 characters)")
    full_name: str = Field(..., min_length=2, description="Full patient or clinician name")
    age: Optional[int] = Field(50, ge=1, le=120, description="Age in years")
    gender: Optional[str] = Field("Unspecified", description="Biological Sex / Gender")
    role: Optional[str] = Field("Clinician", description="User role or medical specialty")
    clinic: Optional[str] = Field("NeuroBreathe Clinic", description="Clinic or Hospital affiliation")

class LoginRequest(BaseModel):
    email: str
    password: str

def extract_token(authorization: Optional[str] = None, token_param: Optional[str] = None) -> Optional[str]:
    """Helper to extract token from 'Bearer <token>' or query param."""
    if authorization and authorization.lower().startswith("bearer "):
        return authorization.split(" ", 1)[1].strip()
    return token_param or authorization

@router.post("/register")
async def register(req: RegisterRequest):
    """Registers a new user and returns authentication token."""
    email_clean = req.email.strip().lower()
    if "@" not in email_clean or "." not in email_clean:
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")

    existing = get_user_by_email(email_clean)
    if existing:
        raise HTTPException(
            status_code=400,
            detail="An account with this email address already exists. Please log in instead."
        )

    try:
        clinic_name = (req.clinic or "NeuroBreathe Clinic").strip()
        user_id = create_user(
            email=email_clean,
            password=req.password,
            full_name=req.full_name,
            age=req.age or 50,
            gender=req.gender or "Unspecified",
            role=req.role or "Clinician",
            clinic=clinic_name
        )
        token = create_session(user_id)
        user = {
            "id": user_id,
            "email": email_clean,
            "full_name": req.full_name.strip(),
            "age": req.age or 50,
            "gender": req.gender or "Unspecified",
            "role": req.role or "Clinician",
            "clinic": clinic_name
        }
        return {
            "status": "success",
            "message": "Account registered successfully.",
            "token": token,
            "user": user
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Registration failed: {str(e)}")

@router.post("/login")
async def login(req: LoginRequest):
    """Authenticates user with email and password and returns session token."""
    email_clean = req.email.strip().lower()
    user = authenticate_user(email_clean, req.password)
    if not user:
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password. Please verify your credentials or use the 1-click Demo Account."
        )

    token = create_session(user["id"])
    return {
        "status": "success",
        "message": f"Welcome back, {user['full_name']}!",
        "token": token,
        "user": user
    }

@router.get("/me")
async def get_current_user(
    authorization: Optional[str] = Header(None),
    token: Optional[str] = Query(None)
):
    """Returns profile for currently authenticated user."""
    auth_token = extract_token(authorization, token)
    if not auth_token:
        raise HTTPException(status_code=401, detail="Authentication token missing.")

    user = get_user_from_token(auth_token)
    if not user:
        raise HTTPException(status_code=401, detail="Session expired or invalid token. Please log in again.")

    return {
        "status": "success",
        "user": user
    }

@router.post("/logout")
async def logout(
    authorization: Optional[str] = Header(None),
    token: Optional[str] = Query(None)
):
    """Terminates active session."""
    auth_token = extract_token(authorization, token)
    if auth_token:
        delete_session(auth_token)
    return {"status": "success", "message": "Logged out successfully."}
