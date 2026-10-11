"""FastAPI app factory. Provide a configured DuckDB store and actual agent callable at startup."""
from __future__ import annotations
from typing import Any, Callable
from uuid import uuid4
from datetime import datetime, timezone
import time

try:
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.responses import Response
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover
    raise ImportError("API requires phantom-maritime-intelligence[api]") from exc


class AgentRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10000)
    scene_id: str | None = None


class AgentResponse(BaseModel):
    run_id: str
    answer: str
    abstained: bool
    latency_ms: float
    tool_trace: list[dict[str, Any]]
    numeric_claim_validation: dict[str, Any] | None = None


def create_app(*, store: Any | None = None, agent_callable: Callable[[str], dict[str, Any]] | None = None, brief_callable: Callable[[str], bytes] | None = None) -> FastAPI:
    app = FastAPI(title="PHANTOM Maritime Intelligence API", version="0.2.0")
    app.state.store = store; app.state.agent_callable = agent_callable; app.state.brief_callable = brief_callable
    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status":"ok","service":"phantom-api","utc":datetime.now(timezone.utc).isoformat()}

    @app.get("/detections")
    def detections(min_lon: float=Query(ge=-180,le=180), min_lat: float=Query(ge=-90,le=90), max_lon: float=Query(ge=-180,le=180), max_lat: float=Query(ge=-90,le=90), start_time: str | None=None, end_time: str | None=None, min_length_m: float | None=Query(default=None,ge=0), max_length_m: float | None=Query(default=None,ge=0), min_score: float=Query(default=0,ge=0,le=1), limit: int=Query(default=1000,ge=1,le=10000), scene_id: str | None=None, sort_by: str="acquired_at", descending: bool=True) -> dict[str, Any]:
        if app.state.store is None: raise HTTPException(status_code=503,detail="Detection store is not configured")
        if min_lon>max_lon or min_lat>max_lat: raise HTTPException(status_code=422,detail="Invalid bounding box")
        rows=app.state.store.query_detections(min_lon=min_lon,min_lat=min_lat,max_lon=max_lon,max_lat=max_lat,start_time=start_time,end_time=end_time,min_length_m=min_length_m,max_length_m=max_length_m,min_score=min_score,limit=limit,scene_id=scene_id,sort_by=sort_by,descending=descending)
        features=[]
        for row in rows:
            lon=float(row["lon"]); lat=float(row["lat"])
            properties={k:v for k,v in row.items() if k not in {"lon","lat"}}
            for key,value in list(properties.items()):
                if hasattr(value,"isoformat"): properties[key]=value.isoformat()
            features.append({"type":"Feature","id":str(row.get("detection_id","")),"geometry":{"type":"Point","coordinates":[lon,lat]},"properties":properties})
        return {"type":"FeatureCollection","features":features,"count":len(features)}

    @app.post("/agent",response_model=AgentResponse)
    def agent(request: AgentRequest) -> AgentResponse:
        if app.state.agent_callable is None: raise HTTPException(status_code=503,detail="Agent callable is not configured")
        run_id=str(uuid4()); start=time.perf_counter()
        try: result=app.state.agent_callable(request.question)
        except Exception as exc: raise HTTPException(status_code=500,detail=f"Agent run failed ({type(exc).__name__}); run id {run_id}") from exc
        latency=(time.perf_counter()-start)*1000
        # Persist if the configured store offers an agent run interface. Never log secrets.
        if app.state.store is not None and hasattr(app.state.store,"log_agent_run"):
            app.state.store.log_agent_run(run_id=run_id,question=request.question,result=result,latency_ms=latency,cost_usd=result.get("cost_usd"),model_name=result.get("model_name"),prompt_version=result.get("prompt_version"))
        return AgentResponse(run_id=run_id,answer=str(result.get("answer","")),abstained=bool(result.get("abstained",False)),latency_ms=float(result.get("latency_ms",latency)),tool_trace=list(result.get("tool_trace",[])),numeric_claim_validation=result.get("numeric_claim_validation"))

    @app.get("/brief/{scene_id}.pdf")
    def brief(scene_id: str) -> Response:
        if app.state.brief_callable is None: raise HTTPException(status_code=503,detail="Brief generator is not configured")
        payload=app.state.brief_callable(scene_id)
        return Response(content=payload,media_type="application/pdf",headers={"Content-Disposition":f'attachment; filename="phantom-{scene_id}.pdf"'})
    return app


app = create_app()
