# 🛰️ Scan-3D

Web app dựng **mô hình 3D từ video quay vật thể** — nguyên lý giống máy scan 3D,
dùng kỹ thuật **photogrammetry / Structure-from-Motion (SfM)** với
[COLMAP](https://colmap.github.io/).

Upload video → tách frame → COLMAP khớp ảnh & ước lượng pose camera →
xuất **point cloud (.ply)** → xem trực tiếp 3D ngay trên trình duyệt (Three.js).

---

## Nguyên lý hoạt động

```
 video.mp4
    │  ffmpeg  (tách frame, resize)
    ▼
 nhiều ảnh ──► colmap feature_extractor   (trích đặc trưng SIFT)
                      │
                      ▼
              colmap sequential_matcher   (khớp đặc trưng giữa các frame)
                      │
                      ▼
              colmap mapper               (SfM: pose camera + sparse cloud)
                      │
                      ▼
              colmap model_converter ──►  point_cloud.ply
                      │
            (tùy chọn, CẦN GPU)
                      ▼
        image_undistorter → patch_match_stereo → stereo_fusion
                      ▼
              dense_point_cloud.ply
```

> **Lưu ý quan trọng về CPU vs GPU**
> Bước **dense MVS** (`patch_match_stereo`) của COLMAP **bắt buộc có GPU/CUDA**.
> Trên **server CPU thường**, app chỉ dựng được **sparse point cloud** (vẫn thấy
> được hình dáng vật thể + vị trí camera). Để có mesh dày/đẹp, cần chạy trên máy
> có GPU NVIDIA và bật `SCAN3D_ENABLE_DENSE=true`.

---

## Kiến trúc

| Thành phần | Công nghệ |
|---|---|
| Backend API | FastAPI + Uvicorn |
| Job nền | ThreadPoolExecutor (xếp hàng, theo dõi tiến độ) |
| Engine 3D | COLMAP (CLI) |
| Tách frame | ffmpeg |
| Frontend | HTML + Three.js (PLYLoader + OrbitControls) |

```
app/
├── main.py       # FastAPI routes (upload, status, tải model)
├── config.py     # cấu hình qua biến môi trường SCAN3D_*
├── jobs.py       # quản lý job nền + lưu trạng thái
├── pipeline.py   # pipeline ffmpeg + COLMAP
└── static/
    └── index.html  # giao diện upload + viewer 3D
```

---

## Chạy bằng Docker (khuyến nghị)

Cách dễ nhất vì đã đóng gói sẵn COLMAP + ffmpeg:

```bash
docker compose up --build
# Mở http://localhost:8000
```

Dữ liệu được lưu ở `./data`.

---

## Chạy local (tự cài COLMAP + ffmpeg)

Yêu cầu: Python 3.10+, [COLMAP](https://colmap.github.io/install.html), ffmpeg.

```bash
# macOS:  brew install colmap ffmpeg
# Ubuntu: sudo apt install colmap ffmpeg

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
# Mở http://localhost:8000
```

---

## Cấu hình (biến môi trường `SCAN3D_*`)

Xem [`.env.example`](.env.example). Một số tham số hay dùng:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `SCAN3D_FRAMES_PER_SECOND` | `2` | Số frame tách ra mỗi giây video |
| `SCAN3D_MAX_FRAMES` | `150` | Giới hạn frame để job không quá lâu |
| `SCAN3D_MAX_IMAGE_SIZE` | `1600` | Resize cạnh dài nhất của ảnh (px) |
| `SCAN3D_ENABLE_DENSE` | `false` | Bật dense MVS (**cần GPU**) |
| `SCAN3D_USE_GPU` | `false` | Dùng GPU cho SIFT (**cần CUDA**) |

---

## Mẹo quay video để scan tốt

- Đi vòng quanh vật thể, giữ vật ở giữa khung hình.
- Ánh sáng đều; tránh bề mặt phản chiếu, trong suốt, trơn bóng.
- Quay chậm, các góc chồng lấn nhau ~70%.
- Vật có hoa văn/chi tiết bề mặt sẽ khớp tốt hơn đồ trơn.

---

## API

| Method | Endpoint | Mô tả |
|---|---|---|
| `POST` | `/api/jobs` | Upload video (multipart `video`), trả `job_id` |
| `GET` | `/api/jobs/{id}` | Trạng thái + tiến độ job |
| `GET` | `/api/jobs/{id}/model?kind=sparse\|dense` | Tải file `.ply` |
| `GET` | `/api/jobs` | Danh sách job |
| `GET` | `/api/health` | Tình trạng + chế độ chạy |

---

## Hướng phát triển tiếp

- [ ] Xuất **mesh có texture** (`.glb`/`.obj`) bằng `poisson_mesher` / OpenMVS.
- [ ] Hàng đợi job bền vững (Redis + Celery/RQ) thay cho in-memory.
- [ ] Thử **Gaussian Splatting** cho chất lượng render cao hơn (cần GPU).
- [ ] Crop/lọc nền tự động để bỏ point cloud rác xung quanh vật thể.
