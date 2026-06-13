"""FastAPI app: upload video, theo dõi tiến độ, tải / xem point cloud."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import settings
from .jobs import job_manager

app = FastAPI(title="Scan-3D", description="Dựng mô hình 3D từ video bằng COLMAP")

STATIC_DIR = Path(__file__).parent / "static"

ALLOWED_VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "enable_dense": settings.enable_dense,
        "use_gpu": settings.use_gpu,
        "frames_per_second": settings.frames_per_second,
        "max_frames": settings.max_frames,
    }


@app.post("/api/jobs")
async def create_job(video: UploadFile = File(...)) -> JSONResponse:
    ext = Path(video.filename or "").suffix.lower()
    if ext not in ALLOWED_VIDEO_EXT:
        raise HTTPException(400, f"Định dạng không hỗ trợ: '{ext}'. "
                                 f"Chấp nhận: {', '.join(sorted(ALLOWED_VIDEO_EXT))}")

    data = await video.read()
    if not data:
        raise HTTPException(400, "File rỗng.")
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(413, f"Video quá lớn (> {settings.max_upload_bytes // (1024*1024)}MB).")

    job = job_manager.create(data, video.filename or "input.mp4")
    return JSONResponse({"job_id": job.id, "status": job.status}, status_code=201)


@app.get("/api/jobs")
def list_jobs() -> dict:
    return {"jobs": [
        {"id": j.id, "status": j.status, "progress": j.progress,
         "step": j.step, "message": j.message, "created_at": j.created_at}
        for j in job_manager.list()
    ]}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(404, "Không tìm thấy job.")
    return {
        "id": job.id,
        "status": job.status,
        "step": job.step,
        "progress": job.progress,
        "message": job.message,
        "error": job.error,
        "result": job.result,
    }


@app.get("/api/jobs/{job_id}/model")
def get_model(job_id: str, kind: str = "sparse") -> FileResponse:
    """Trả về file .ply để Three.js render hoặc người dùng tải về."""
    path = job_manager.result_file(job_id, kind=kind)
    if path is None:
        raise HTTPException(404, "Chưa có kết quả cho job này.")
    return FileResponse(path, media_type="application/octet-stream", filename=path.name)


# Mount static cuối cùng để không che các route /api.
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
