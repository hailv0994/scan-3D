"""Pipeline dựng mô hình 3D từ video bằng COLMAP (Structure-from-Motion).

Các bước:
  1. extract_frames  : tách video thành ảnh (ffmpeg)
  2. feature_extractor: trích đặc trưng SIFT cho từng ảnh (colmap)
  3. sequential_matcher: khớp đặc trưng giữa các ảnh (colmap)
  4. mapper          : ước lượng pose camera + sparse point cloud (colmap)
  5. model_converter : xuất sparse model ra file .ply để xem trên web
  6. (tùy chọn) dense MVS: image_undistorter + patch_match_stereo + stereo_fusion
                          -> dense point cloud. BẮT BUỘC GPU/CUDA.

Mỗi bước ghi log ra <job_dir>/pipeline.log để dễ debug.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .config import settings


class PipelineError(RuntimeError):
    """Lỗi xảy ra trong quá trình dựng 3D."""


@dataclass
class StepResult:
    name: str
    ok: bool
    detail: str = ""


# Callback báo tiến độ: (step_name, progress_0_to_1, message)
ProgressCallback = Callable[[str, float, str], None]


def _noop_progress(step: str, progress: float, message: str) -> None:  # pragma: no cover
    pass


class Reconstructor:
    """Chạy toàn bộ pipeline cho một job nằm trong job_dir."""

    def __init__(self, job_dir: Path, video_path: Path, on_progress: ProgressCallback | None = None):
        self.job_dir = job_dir
        self.video_path = video_path
        self.on_progress = on_progress or _noop_progress

        self.images_dir = job_dir / "images"
        self.sparse_dir = job_dir / "sparse"
        self.dense_dir = job_dir / "dense"
        self.database_path = job_dir / "database.db"
        self.log_path = job_dir / "pipeline.log"

        # File kết quả chính mà frontend sẽ tải về / hiển thị.
        self.point_cloud_path = job_dir / "point_cloud.ply"
        self.dense_point_cloud_path = job_dir / "dense_point_cloud.ply"

    # ------------------------------------------------------------------ utils
    def _log(self, message: str) -> None:
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(message.rstrip() + "\n")

    def _run(self, cmd: list[str], step: str) -> None:
        """Chạy một lệnh ngoài, stream output vào log. Raise nếu thất bại."""
        self._log(f"\n$ {' '.join(cmd)}\n")
        # COLMAP dùng Qt; trên server không có màn hình phải ép chế độ offscreen
        # nếu không một số lệnh sẽ crash vì không mở được display.
        env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
                env=env,
            )
        except FileNotFoundError as exc:
            raise PipelineError(
                f"Không tìm thấy chương trình '{cmd[0]}'. "
                f"Hãy chắc chắn đã cài đặt và nằm trong PATH."
            ) from exc

        if proc.stdout:
            self._log(proc.stdout)
        if proc.returncode != 0:
            tail = "\n".join((proc.stdout or "").splitlines()[-15:])
            raise PipelineError(f"Bước '{step}' thất bại (exit {proc.returncode}).\n{tail}")

    # ------------------------------------------------------------------ steps
    def extract_frames(self) -> int:
        """Tách video -> ảnh JPG, đồng thời resize cạnh dài về max_image_size."""
        self.on_progress("extract_frames", 0.05, "Đang tách frame từ video...")
        self.images_dir.mkdir(parents=True, exist_ok=True)

        # vf: fps + scale (giữ tỉ lệ, chỉ thu nhỏ nếu lớn hơn ngưỡng).
        scale = (
            f"scale='min({settings.max_image_size},iw)':'min({settings.max_image_size},ih)'"
            f":force_original_aspect_ratio=decrease"
        )
        vf = f"fps={settings.frames_per_second},{scale}"
        cmd = [
            settings.ffmpeg_bin,
            "-i", str(self.video_path),
            "-vf", vf,
            "-frames:v", str(settings.max_frames),
            "-qscale:v", "2",
            str(self.images_dir / "frame_%04d.jpg"),
        ]
        self._run(cmd, "extract_frames")

        n = len(list(self.images_dir.glob("*.jpg")))
        self._log(f"Đã tách {n} frame.")
        if n < 5:
            raise PipelineError(
                f"Chỉ tách được {n} frame — quá ít để dựng 3D. "
                f"Hãy quay video dài hơn / di chuyển quanh vật thể nhiều góc hơn."
            )
        self.on_progress("extract_frames", 0.15, f"Đã tách {n} frame.")
        return n

    def feature_extraction(self) -> None:
        self.on_progress("feature_extraction", 0.25, "Đang trích đặc trưng (SIFT)...")
        cmd = [
            settings.colmap_bin, "feature_extractor",
            "--database_path", str(self.database_path),
            "--image_path", str(self.images_dir),
            "--ImageReader.single_camera", "1",
            "--ImageReader.camera_model", "SIMPLE_RADIAL",
            "--SiftExtraction.use_gpu", "1" if settings.use_gpu else "0",
        ]
        self._run(cmd, "feature_extraction")

    def feature_matching(self) -> None:
        # sequential_matcher phù hợp với video (các frame liên tiếp gần nhau).
        self.on_progress("feature_matching", 0.4, "Đang khớp đặc trưng giữa các frame...")
        cmd = [
            settings.colmap_bin, "sequential_matcher",
            "--database_path", str(self.database_path),
            "--SiftMatching.use_gpu", "1" if settings.use_gpu else "0",
        ]
        self._run(cmd, "feature_matching")

    def mapping(self) -> None:
        """SfM: ước lượng pose camera + sparse point cloud."""
        self.on_progress("mapping", 0.55, "Đang dựng cấu trúc (SfM)... bước này lâu nhất.")
        self.sparse_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            settings.colmap_bin, "mapper",
            "--database_path", str(self.database_path),
            "--image_path", str(self.images_dir),
            "--output_path", str(self.sparse_dir),
        ]
        self._run(cmd, "mapping")

        # mapper có thể tạo nhiều model (sparse/0, sparse/1...). Lấy model lớn nhất.
        models = sorted(p for p in self.sparse_dir.iterdir() if p.is_dir())
        if not models:
            raise PipelineError(
                "SfM không tái tạo được model nào. Thường do video thiếu chi tiết, "
                "thiếu chồng lấn giữa các góc, hoặc vật thể quá trơn/đối xứng."
            )
        self._best_model = max(models, key=lambda d: (d / "images.bin").stat().st_size
                               if (d / "images.bin").exists() else 0)
        self._log(f"Chọn model: {self._best_model}")

    def export_sparse(self) -> None:
        self.on_progress("export", 0.7, "Đang xuất point cloud (.ply)...")
        cmd = [
            settings.colmap_bin, "model_converter",
            "--input_path", str(self._best_model),
            "--output_path", str(self.point_cloud_path),
            "--output_type", "PLY",
        ]
        self._run(cmd, "export_sparse")

    def dense_reconstruction(self) -> None:
        """Dense MVS — BẮT BUỘC GPU/CUDA. Sẽ raise rõ ràng nếu không có GPU."""
        self.on_progress("dense", 0.8, "Đang dựng dense point cloud (cần GPU)...")
        self.dense_dir.mkdir(parents=True, exist_ok=True)

        self._run([
            settings.colmap_bin, "image_undistorter",
            "--image_path", str(self.images_dir),
            "--input_path", str(self._best_model),
            "--output_path", str(self.dense_dir),
            "--output_type", "COLMAP",
        ], "image_undistorter")

        self._run([
            settings.colmap_bin, "patch_match_stereo",
            "--workspace_path", str(self.dense_dir),
            "--workspace_format", "COLMAP",
            "--PatchMatchStereo.geom_consistency", "true",
        ], "patch_match_stereo")

        self._run([
            settings.colmap_bin, "stereo_fusion",
            "--workspace_path", str(self.dense_dir),
            "--workspace_format", "COLMAP",
            "--input_type", "geometric",
            "--output_path", str(self.dense_point_cloud_path),
        ], "stereo_fusion")

    # ------------------------------------------------------------------ driver
    def run(self) -> dict:
        """Chạy toàn bộ pipeline. Trả về metadata kết quả."""
        self._log(f"=== Bắt đầu job: {self.job_dir.name} ===")
        n_frames = self.extract_frames()
        self.feature_extraction()
        self.feature_matching()
        self.mapping()
        self.export_sparse()

        result = {
            "frames": n_frames,
            "point_cloud": self.point_cloud_path.name,
            "dense": False,
        }

        if settings.enable_dense:
            try:
                self.dense_reconstruction()
                result["dense"] = True
                result["dense_point_cloud"] = self.dense_point_cloud_path.name
            except PipelineError as exc:
                # Không làm hỏng job nếu dense thất bại (vd thiếu GPU) — vẫn còn sparse.
                self._log(f"[WARN] Dense thất bại, bỏ qua: {exc}")
                result["dense_error"] = str(exc)

        self.on_progress("done", 1.0, "Hoàn tất!")
        self._log("=== Hoàn tất ===")
        return result


def cleanup_intermediate(job_dir: Path) -> None:
    """Xóa file trung gian nặng (database, undistort) sau khi xong, giữ lại .ply."""
    for path in [job_dir / "database.db", job_dir / "dense" / "images",
                 job_dir / "dense" / "stereo"]:
        if path.exists():
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
