# Bài tập lớn: Phương pháp toán cho Máy học bằng Python với Vibe Coding

Dự án cài đặt lại các phương pháp toán cốt lõi của Machine Learning bằng Python/NumPy theo quy trình *Vibe Coding* có kiểm soát, kèm kiểm chứng độc lập bằng oracle và nhật ký prompt.

## 1. Thành viên & Phân công (Nhóm ...)
> Lưu ý: Mọi thành viên điền trùng số nhóm trên Google Sheets nộp bài và ghi rõ tỷ lệ `%` đóng góp.

| Thành viên | Phụ trách Phần A | Phụ trách Phần B | Phụ trách Phần C | Tỷ lệ đóng góp |
| :--- | :--- | :--- | :--- | :--- |
| TV1 | Cấu trúc Repo (`A5`), Pilot (`A7`) | Chương 1, khung `mlmath/` | Mini-pipeline (`C1`), gộp `PROMPT_LOG.md` | ...% |
| TV2 | Sơ đồ flow (`A1`), Checklist (`A4`) | Chương 2, Chương 5 | Thống kê & 5 lỗi AI (`C2`) | ...% |
| TV3 | `RULES.md` (`A2`), Mẫu prompt (`A3`) | Chương 3, Chương 6 | Biên tập báo cáo PDF tổng hợp | ...% |
| TV4 | `risks.md` (`A6`), rà soát Phần A | Chương 4 (tự học + code) | QA chéo `tests/`, `reflection.pdf` (`C2`) | ...% |

## 2. Công cụ AI sử dụng
- Khai báo chi tiết tên công cụ, model/phiên bản và nhật ký sử dụng tại `PROMPT_LOG.md`.

## 3. Cài đặt môi trường (Python 3.10+)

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

## 4. Chạy kiểm thử (1 lệnh)
Đứng ở thư mục gốc của dự án và chạy:
```bash
pytest
```

## 5. Cấu trúc thư mục & Quy ước làm việc
- `flow/`: Tài liệu quy trình Vibe Coding (Phần A). Đọc kỹ `flow/RULES.md` và `flow/checklist.md` trước khi code.
- `mlmath/`: Thư viện hàm toán dùng chung (`ch1.py` – `ch6.py`). *Trạng thái hiện tại: khung giữ chỗ (stub), từng thành viên hoàn thiện theo chương được giao.*
- `chapters/`: Tài liệu đặc tả (`spec.md`), mã nguồn minh họa/bài tự đặt (`src/`), kiểm thử (`tests/`), prompt tiêu biểu (`prompts.md`) và phân tích (`analysis.md`) cho 6 chương (riêng Chương 4 có thêm `selfstudy.md`).
- `integration/`: Mini-pipeline tích hợp các chương (Phần C1).
- `PROMPT_LOG.md`: Nhật ký prompt đầy đủ của cả nhóm (bắt buộc cập nhật sau mỗi bước sinh/sửa mã).

**Quy ước Git:** Commit theo từng hàm nhỏ hoặc từng lần sửa lỗi với thông điệp rõ ràng (ví dụ: `feat(ch1): implement det_gauss`, `test(ch1): add oracle tests`, `fix(ch1): handle zero pivot`).
