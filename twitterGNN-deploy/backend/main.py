"""
main.py - FastAPI application for TwitterGNN deployment.

Endpoints:
  GET  /api/health
  GET  /api/events
  GET  /api/events/random          NEW - demo mode
  GET  /api/events/{event_id}
  POST /api/predict/{event_id}
"""

import logging
import sys
import os
import random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from model_loader import load_all, get_device
from inference import get_event_list, get_event_meta, run_inference, _load_metadata, _event_ids, _labels

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up - loading models...")
    load_all()
    logger.info("Models ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="TwitterGNN Deploy API",
    description="Deployment and visualization API for TwitterGNN. Trained on Twitter15 (HYBRID GCN+GAT/ASAG). Demo events from Twitter16.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health():
    device = get_device()
    return {
        "status": "ok",
        "device": str(device),
        "model": "HYBRID GCN+GAT (ASAG) - best_hybrid_fold1.pth",
        "training_dataset": "Twitter15",
        "demo_dataset": "Twitter16",
        "cv_accuracy": "81.74 +/- 1.58%",
    }


@app.get("/api/events")
async def list_events():
    try:
        events = get_event_list()
        return {"count": len(events), "events": events}
    except Exception as e:
        logger.exception("Failed to list events")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/events/random")
async def random_event(mode: str = Query("any", description="any | correct | incorrect")):
    """
    Return a random event ID for Demo Mode.
    mode=any        -> random event
    mode=correct    -> event where model prediction matches ground truth
    mode=incorrect  -> event where model prediction differs from ground truth
    Runs actual inference to determine match/mismatch - no hardcoding.
    """
    try:
        _load_metadata()
        import inference as inf_mod
        ids = list(inf_mod._event_ids or [])
        if not ids:
            raise HTTPException(status_code=404, detail="No events loaded")

        if mode == "any":
            return {"event_id": random.choice(ids)}

        # For correct/incorrect: sample up to 30 events until we find one
        random.shuffle(ids)
        for eid in ids[:30]:
            try:
                result = run_inference(eid)
                match = result["prediction"] == result["ground_truth_label"]
                if (mode == "correct" and match) or (mode == "incorrect" and not match):
                    return {
                        "event_id": eid,
                        "prediction": result["prediction"],
                        "ground_truth_label": result["ground_truth_label"],
                        "confidence": result["confidence"],
                        "match": match,
                    }
            except Exception:
                continue
        # fallback
        return {"event_id": random.choice(ids)}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("random_event failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/events/{event_id}")
async def event_detail(event_id: str):
    try:
        return get_event_meta(event_id)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception(f"Error fetching event {event_id}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/predict/{event_id}")
async def predict(event_id: str):
    try:
        result = run_inference(event_id)
        return result
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception(f"Inference failed for event {event_id}")
        raise HTTPException(status_code=500, detail=str(e))