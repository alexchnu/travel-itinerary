"""FastAPI service for the travel itinerary generator."""

import logging
from datetime import date
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from src.config import ROOT

logger = logging.getLogger(__name__)

app = FastAPI(title="Travel Itinerary Generator", version="1.0.0")

# Mount static files
static_dir = ROOT / "static"
templates_dir = ROOT / "templates"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
templates = Jinja2Templates(directory=str(templates_dir))


# --- Pydantic schemas ---

class GenerateRequest(BaseModel):
    profile_text: str = Field(..., min_length=10, max_length=2000)
    city: str = Field(default="Philadelphia", max_length=100)
    days: int = Field(default=3, ge=1, le=7)
    daily_budget: float = Field(default=100.0, ge=0, le=10000)
    pace: str = Field(default="moderate", pattern="^(relaxed|moderate|intensive)$")
    start_date: Optional[str] = Field(default=None, description="ISO date string YYYY-MM-DD")
    hotel_lat: Optional[float] = None
    hotel_lng: Optional[float] = None


class ExcludeRequest(BaseModel):
    profile_text: str
    city: str
    day_number: int = Field(..., ge=1, le=7)
    excluded_ids: list[str]
    days_total: int = Field(default=3, ge=1, le=7)
    daily_budget: float = Field(default=100.0, ge=0)
    pace: str = Field(default="moderate", pattern="^(relaxed|moderate|intensive)$")
    start_date: Optional[str] = None


# --- Lazy service initialization ---

_service_ready = False


def _ensure_service():
    global _service_ready
    if not _service_ready:
        from src.inference import get_service
        try:
            get_service()
            _service_ready = True
        except Exception as e:
            logger.error(f"Service initialization failed: {e}")
            raise


# --- Routes ---

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.post("/api/generate")
async def generate(req: GenerateRequest):
    try:
        _ensure_service()
        from src.inference import generate_itinerary

        start_date = None
        if req.start_date:
            try:
                start_date = date.fromisoformat(req.start_date)
            except ValueError:
                raise HTTPException(400, "Invalid start_date format; use YYYY-MM-DD")

        result = generate_itinerary(
            profile_text=req.profile_text,
            city=req.city,
            days=req.days,
            daily_budget=req.daily_budget,
            pace=req.pace,
            start_date=start_date,
            hotel_lat=req.hotel_lat,
            hotel_lng=req.hotel_lng,
        )
        return JSONResponse(content={"itinerary": result})
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error generating itinerary")
        raise HTTPException(500, f"Generation failed: {str(e)}")


@app.post("/api/exclude")
async def exclude_attraction(req: ExcludeRequest):
    try:
        _ensure_service()
        from src.inference import regenerate_day

        start_date = None
        if req.start_date:
            try:
                start_date = date.fromisoformat(req.start_date)
            except ValueError:
                raise HTTPException(400, "Invalid start_date format")

        result = regenerate_day(
            profile_text=req.profile_text,
            city=req.city,
            day_number=req.day_number,
            excluded_ids=req.excluded_ids,
            days_total=req.days_total,
            daily_budget=req.daily_budget,
            pace=req.pace,
            start_date=start_date,
        )
        return JSONResponse(content={"day": result})
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error regenerating day")
        raise HTTPException(500, f"Regeneration failed: {str(e)}")
