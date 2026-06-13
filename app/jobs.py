"""Quản lý job dựng 3D: tạo, chạy nền, theo dõi trạng thái.

Dùng một ThreadPoolExecutor để job chạy nền và xếp hàng (CPU -> max_workers=1).
Trạng thái lưu in-memory + ghi xuống <job_dir>/status.json để sống sót qua restart.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from .config import settings
from .pipeline import PipelineError, Reconstructor, cleanup_intermediate


@dataclass
class Job:
    id: str
    status: str = "queued"          # queued | running | done | error
    step: str = ""                  # tên bước hiện tại
    progress: float = 0.0           # 0..1
    message: str = ""
    error: Optional[str] = None
    result: dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def touch(self) -> None:
        self.updated_at = time.time()


class JobManager:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=settings.max_workers)
        settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        settings.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._load_existing()

    # ----------------------------------------------------------- persistence
    def _job_dir(self, job_id: str) -> Path:
        return settings.jobs_dir / job_id

    def _persist(self, job: Job) -> None:
        path = self._job_dir(job.id) / "status.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(job), ensure_ascii=False, indent=2), encoding="utf-8")

    def _load_existing(self) -> None:
        for status_file in settings.jobs_dir.glob("*/status.json"):
            try:
                data = json.loads(status_file.read_text(encoding="utf-8"))
                job = Job(**data)
                # Job đang chạy dở khi server tắt -> đánh dấu lỗi.
                if job.status in ("queued", "running"):
                    job.status = "error"
                    job.error = "Server khởi động lại trong lúc job đang chạy."
                self._jobs[job.id] = job
            except Exception:
                continue

    # ----------------------------------------------------------------- public
    def create(self, video_bytes: bytes, filename: str) -> Job:
        job_id = uuid.uuid4().hex[:12]
        job_dir = self._job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)

        suffix = Path(filename).suffix or ".mp4"
        video_path = job_dir / f"input{suffix}"
        video_path.write_bytes(video_bytes)

        job = Job(id=job_id, message="Đang xếp hàng...")
        with self._lock:
            self._jobs[job_id] = job
        self._persist(job)

        self._executor.submit(self._run_job, job_id, video_path)
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def result_file(self, job_id: str, kind: str = "sparse") -> Optional[Path]:
        job = self.get(job_id)
        if not job or job.status != "done":
            return None
        job_dir = self._job_dir(job_id)
        name = job.result.get("dense_point_cloud") if kind == "dense" else job.result.get("point_cloud")
        if not name:
            return None
        path = job_dir / name
        return path if path.exists() else None

    # -------------------------------------------------------------- internal
    def _update(self, job: Job, **kwargs) -> None:
        with self._lock:
            for k, v in kwargs.items():
                setattr(job, k, v)
            job.touch()
        self._persist(job)

    def _run_job(self, job_id: str, video_path: Path) -> None:
        job = self.get(job_id)
        if job is None:
            return
        self._update(job, status="running", message="Bắt đầu xử lý...")

        def on_progress(step: str, progress: float, message: str) -> None:
            self._update(job, step=step, progress=progress, message=message)

        try:
            recon = Reconstructor(self._job_dir(job_id), video_path, on_progress)
            result = recon.run()
            cleanup_intermediate(self._job_dir(job_id))
            self._update(job, status="done", progress=1.0, result=result,
                         message="Hoàn tất! Có thể xem / tải mô hình.")
        except PipelineError as exc:
            self._update(job, status="error", error=str(exc), message="Xử lý thất bại.")
        except Exception as exc:  # pragma: no cover - lỗi không mong đợi
            self._update(job, status="error", error=f"Lỗi không xác định: {exc}",
                         message="Xử lý thất bại.")


job_manager = JobManager()
