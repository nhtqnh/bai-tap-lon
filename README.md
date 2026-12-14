# Bài tập lớn: Phương pháp toán cho Máy học bằng Python với Vibe Coding

Dự án cài đặt lại các phương pháp toán cốt lõi của Machine Learning bằng Python/NumPy theo quy trình *Vibe Coding* có kiểm soát, kèm kiểm chứng độc lập bằng oracle và nhật ký prompt.

## 1. Công cụ AI sử dụng
- Khai báo chi tiết tên công cụ, model/phiên bản và nhật ký sử dụng tại `PROMPT_LOG.md`.

## 2. Cài đặt môi trường (Python 3.10+)

**Trên macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Trên Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 3. Chạy kiểm thử (1 lệnh)
Đứng ở thư mục gốc của dự án và chạy:
```bash
pytest
```

## 4. Cấu trúc thư mục & Quy ước làm việc
- `flow/`: Tài liệu quy trình Vibe Coding (Phần A). Đọc kỹ `flow/RULES.md` và `flow/checklist.md` trước khi code.
- `mlmath/`: Thư viện hàm toán dùng chung (`ch1.py` – `ch6.py`).
- `chapters/`: Tài liệu đặc tả (`spec.md`), mã nguồn minh họa/bài tự đặt (`src/`), kiểm thử (`tests/`), prompt tiêu biểu (`prompts.md`) và phân tích (`analysis.md`) cho 6 chương (riêng Chương 4 có thêm `selfstudy.md`).
- `integration/`: Mini-pipeline tích hợp các chương (Phần C1).
- `PROMPT_LOG.md`: Nhật ký prompt đầy đủ của cả nhóm (bắt buộc cập nhật sau mỗi bước sinh/sửa mã).

**Quy ước Git:** Commit theo từng hàm nhỏ hoặc từng lần sửa lỗi với thông điệp rõ ràng (ví dụ: `feat(ch1): implement det_gauss`, `test(ch1): add oracle tests`, `fix(ch1): handle zero pivot`).
