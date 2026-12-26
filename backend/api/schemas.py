from pydantic import BaseModel


class LoginRequest(BaseModel):
    email: str = ''
    userName: str | None = None
    password: str


class RegisterRequest(BaseModel):
    userName: str
    email: str
    password: str


class ForgotPasswordRequest(BaseModel):
    email: str


class ResetPasswordRequest(BaseModel):
    token: str
    newPassword: str


class ThreatAlertRequest(BaseModel):
    level: str
    summary: str
    action: str
    confidence: float = 0


class CameraFrameRequest(BaseModel):
    image: str
    motionScore: float = 0
    movingPersons: int = 0
    movingObjects: int = 0


class PredictRequest(BaseModel):
    imagePath: str


class AgentFeedbackRequest(BaseModel):
    email: str
    observedActivity: str
    correctedActivity: str
    threatLevel: str = 'LOW'
