"""Application configuration.

Tất cả tham số đều có thể override bằng biến môi trường (xem file .env.example).
"""
from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SCAN3D_", env_file=".env")

    # Thư mục gốc chứa toàn bộ dữ liệu runtime (uploads, frames, kết quả).
    data_dir: Path = Path("data")

    # Đường dẫn tới các binary ngoài. Mặc định lấy theo PATH.
    ffmpeg_bin: str = "ffmpeg"
    colmap_bin: str = "colmap"

    # Số frame tách ra mỗi giây video. Càng cao càng nhiều ảnh -> chậm hơn
    # nhưng có thể khớp tốt hơn. 2 fps là điểm cân bằng hợp lý cho video cầm tay.
    frames_per_second: float = 2.0

    # Giới hạn số frame tối đa để tránh job chạy quá lâu trên CPU.
    max_frames: int = 150

    # Kích thước cạnh dài nhất của ảnh sau khi resize (px). Ảnh nhỏ -> SfM nhanh.
    max_image_size: int = 1600

    # Có chạy dense reconstruction (MVS) hay không.
    # CẢNH BÁO: bước này dùng patch_match_stereo của COLMAP, BẮT BUỘC có GPU/CUDA.
    # Trên server CPU thường để = False (chỉ ra sparse point cloud).
    enable_dense: bool = False

    # Dùng GPU cho SIFT extraction/matching của COLMAP. Trên CPU để = False.
    use_gpu: bool = False

    # Số job xử lý song song. Trên CPU nên để 1 để khỏi tranh tài nguyên.
    max_workers: int = 1

    # Dung lượng video tối đa cho phép upload (bytes). Mặc định 500MB.
    max_upload_bytes: int = 500 * 1024 * 1024

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"


settings = Settings()
