# A1. Flow Vibe Coding có kiểm soát (`flow.md`)

> Phiên bản **v1.1** · Sơ đồ: [`flow_overview.png`](flow_overview.png) (tổng quan) và [`flow.png`](flow.png) (chi tiết vòng trong) · Nguồn có thể sửa: `flow_overview.mmd`, `flow.mmd` (Mermaid).
> Render lại: `mmdc -i flow.mmd -o flow.png -s 2 -w 2400`

**Nguyên tắc nền:** AI sinh mã, **con người chịu trách nhiệm** về đặc tả, kiểm chứng và việc hiểu mã. Mọi quyết định thiết kế bên dưới nhằm một mục tiêu: không để một đoạn mã "chạy được nhưng không ai chứng minh được là đúng và không ai giải thích được" lọt vào `mlmath/`.

---

## **1. Tổng quan: hai vòng lặp lồng nhau**

| Vòng | Mức | Làm khi nào | Gồm |
|---|---|---|---|
| **Vòng ngoài** | Chương | 1 lần / chương | C1 đọc đề cương → C2 tự đặt ≥ 2 bài → C3 chia hàm nhỏ → (chạy vòng trong cho từng hàm) → C4 chạy bài tự đặt → C5 `analysis.md`, `prompts.md` → **Cổng 5** → C6 phản tư chương |
| **Vòng trong** | Hàm | 1 lần / hàm nhỏ | Bước 0 → 1 → 2 → **Cổng 1** → 3 → 4 → 5 → **Cổng 2** → 6 → **Cổng 3** → 8 → **Cổng 4** → 9. Bước 7 (gỡ lỗi) và 2′ (sửa oracle) chỉ vào khi cổng không đạt |

Vòng trong là khung 9 bước của đề, được bổ sung bước 0, bước 2′ và 4 cổng. Vòng ngoài được thêm vì đề chấm theo **chương** (2 bài tự đặt, 1 trang phân tích, trích prompt), mà các sản phẩm đó không thuộc về một hàm riêng lẻ.

Sơ đồ rút gọn theo đề: *Đặc tả → Oracle → Prompt → Sinh mã → Hiểu mã → Kiểm chứng → (lỗi ⇒ Gỡ lỗi ⇒ quay lại Prompt/Đặc tả/Oracle) → Hoàn thiện → Phản tư.*

![Tổng quan](flow_overview.png)

Chú giải màu: xanh dương = bước · vàng = cổng chất lượng · đỏ = gỡ lỗi · tím = thoát hiểm · xanh lá = điểm vào/ra.

![Chi tiết vòng trong](flow.png)

---

## **2. Khung tham chiếu của đề → flow của nhóm**

| # | Thay đổi | Lý do |
|---|---|---|
| 1 | **Giữ nguyên thứ tự** Đặc tả → Oracle → Prompt → Sinh mã → Hiểu → Kiểm chứng → Gỡ lỗi → Tái cấu trúc → Phản tư | Thứ tự của đề đã đúng; lý do ở mục 3. Bước 7 là **nhánh** (chỉ vào khi cổng không đạt). |
| 2 | **Thêm bước 0**: đọc RULES, bảng cấm của chương, hàm tái dùng | Lỗi lặp lại nhiều nhất của AI là dùng hàm bị cấm và quên quy ước toán (bố trí đạo hàm, S² vs S′², P(B→S)). Đọc trước khi viết spec thì spec mới nêu đúng ràng buộc; các chương sau còn phải biết có thể tái dùng hàm nào. |
| 3 | **Thêm bước 2′** (sửa/bổ sung oracle, tính tay, không sửa test cho khớp mã) | Khi test fail có 3 khả năng: mã sai, spec sai, **oracle sai**. Nếu flow chỉ có đường "sửa mã" thì người và AI sẽ sửa test cho khớp mã, test mất giá trị (đề trừ 1 điểm/chương với test "cho có"). 2′ là đường hợp lệ duy nhất để đổi oracle, và buộc phải ghi nguồn đúng. |
| 4 | **5 cổng chất lượng** thay vì chỉ "kiểm chứng" ở bước 6 | Mỗi cổng chặn đúng một loại sai ở đúng thời điểm rẻ nhất để sửa (mục 4). |
| 5 | **Kiểm chứng chạy toàn bộ test, kể cả chương trước** (bước 6 và 8) | Đề yêu cầu hàm chương trước được dùng lại ở chương sau (gradient Ch3 → GD Ch5). Sửa một hàm có thể làm vỡ hàm khác; chỉ chạy test của hàm đang làm sẽ không thấy. |
| 6 | **Ghi `PROMPT_LOG.md` ngay tại bước 3** (không đợi bước 7) | Thiếu prompt log bị trừ 30% điểm chương. Ghi muộn thì sẽ quên prompt tốt lẫn prompt lỗi. Cổng 4 kiểm tra việc này. |
| 7 | **Điều kiện thoát hiểm** sau 3 vòng gỡ lỗi | Không có điểm dừng thì vòng "prompt lại" có thể kéo dài vô hạn; AI càng sửa càng lệch. |
| 8 | **Phân loại nguyên nhân gốc** trước khi sửa (nút "Phân loại" sau bước 7) | Quay về đúng bước gây lỗi (mã, hiểu, spec, oracle, hàm chương trước) thay vì luôn quay về prompt. |
| 9 | **Bước 9 có cạnh phản hồi**: lỗi mới ⇒ cập nhật RULES/risks/templates, ghi changelog (mục 10) | Đề phần C2 yêu cầu nêu flow đã thay đổi gì sau thực hành; flow phải tự cải tiến được. |
| 10 | **Không đưa pyright/mypy vào cổng** (chỉ tuỳ chọn) | Đề yêu cầu "chạy test bằng một lệnh". Thêm công cụ kiểm kiểu bắt buộc làm lệch yêu cầu này và `requirements.txt`. Type hint vẫn bắt buộc, kiểm bằng đọc code ở Cổng 2. |

---

## **3. Vì sao thứ tự các bước như vậy**

1. **Đặc tả (1) trước Oracle (2):** không thể quyết định "thế nào là đúng" khi chưa biết đầu vào, đầu ra, ký hiệu và biên. Bước 0 và Mẫu 5 chốt các quy ước dễ nhầm trước.
2. **Oracle (2) trước Prompt/Sinh mã (3–4):** đây là điểm then chốt. Nếu sinh mã trước rồi mới nghĩ đáp án, đáp án sẽ bị "neo" theo đầu ra của AI (kiểu `expected = f(x)`), test luôn pass và không chứng minh gì. Test viết trước, **đang fail**, mới là bằng chứng độc lập.
3. **Sinh mã nhỏ (4) và commit nhỏ:** một hàm một lần, nên lỗi có phạm vi hẹp, dễ định vị; lịch sử commit cũng là bằng chứng quá trình làm việc mà đề yêu cầu.
4. **Hiểu mã (5) trước Kiểm chứng (6):** test pass không chứng minh mình hiểu, và mã chạy được nhưng không giải thích được là vi phạm liêm chính. Quy tắc đi kèm: **viết dự đoán kết quả trước khi chạy test**, nhờ vậy người đọc kiểm tra được hiểu biết của mình bằng chính test.
5. **Kiểm chứng (6) trước Tái cấu trúc (8):** chỉ dọn mã khi đã có lưới an toàn; sau khi dọn phải chạy lại toàn bộ test (Cổng 4).
6. **Phản tư (9) ở cuối cùng nhưng nối ngược về RULES/risks:** để mỗi hàm làm xong, quy trình khôn hơn một chút.

---

## **4. Năm cổng chất lượng**

Cả 5 cổng đều bắt buộc. Trong đó **Cổng 1, 2, 3 là các cổng toán học**, chặn việc sai lọt vào thư viện. **Cổng 4, 5** là cổng hồ sơ, gắn trực tiếp với các mục trừ điểm của đề.

| Cổng | Câu hỏi bắt buộc trả lời "có" | Bằng chứng | Không đạt thì đi đâu | Chặn rủi ro (`risks.md`) |
|---|---|---|---|---|
| **1. Đặc tả + Oracle** (sau bước 2) | `spec.md` đủ vào/ra, ký hiệu, ràng buộc, biên và đã chốt các quy ước mơ hồ? Có **≥ 2 oracle độc lập, trong đó ≥ 1 không dùng thư viện** (tính tay, công thức đóng hoặc tính chất toán)? Test đã viết và đang fail? | `spec.md`; file test; commit "spec + test" **có trước** commit mã | Thiếu oracle → bước 2. Spec mơ hồ → bước 1 | #1, #5, #6, #7 |
| **2. Hiểu mã** (sau bước 5) | Thành viên **tự giải thích được không cần AI**: dòng nào ứng với bước nào của công thức, shape từng biến, vì sao xử lý biên như vậy, độ phức tạp? Đúng RULES (bảng cấm, type hint, không mutate)? | Ghi chú giải thích (`docs/explain/chX.md`); dự đoán kết quả viết trước khi chạy test | Sai công thức/vi phạm RULES → bước 3. Spec sai/thiếu → bước 1 | #2, #4 |
| **3. Kiểm chứng** (sau bước 6) | **Toàn bộ** `pytest` pass? Đã đối chiếu thư viện bằng cách chạy thật? Đã test biên và sai số theo ngưỡng lý thuyết? **Test không bị sửa** so với commit ở Cổng 1 (trừ khi đi qua 2′ có ghi log)? | Kết quả `pytest -v`; `git diff` thư mục `tests/` so với commit Cổng 1; bảng đối chiếu thư viện (`docs/test_report_chX.md`) | Bước 7 | #1, #2, #3, #5, #6, #7 |
| **4. DoD hàm** (sau bước 8) | `checklist.md` đủ? Test **vẫn pass sau tái cấu trúc**? Có mục `PROMPT_LOG.md`, commit rõ ràng? | Checklist đã tích; mục log; lịch sử commit | Thiếu docstring/README/log/commit → bước 8. Thiếu bằng chứng khác hoặc hồi quy fail → bước 7 (phân loại sẽ chuyển về 2′, 5 hoặc 1) | #4, #5 |
| **5. DoD chương** (sau C5) | Đủ các mục ở bảng mục 7? | Bảng mục 7 đã tích; thư mục chương đủ file | Thiếu bài/bằng chứng → C2. Thiếu phân tích/prompt → C5 | toàn bộ |

---

## **5. Vòng gỡ lỗi (bước 7)**

**Quy trình:** (1) thu đầu vào tối thiểu làm test fail, (2) ghi kết quả thực tế và kết quả kỳ vọng từ oracle, (3) dùng Mẫu 3 để xác định **nguyên nhân gốc** trước khi sửa, (4) sửa **một nguyên nhân mỗi lần**, (5) thêm regression test và ghi `PROMPT_LOG.md`.

**Phân loại nguyên nhân gốc và nơi quay về:**

| Loại | Dấu hiệu | Quay về | Ví dụ |
|---|---|---|---|
| Mã sai | Công thức đúng, cài sai (chỉ số, dấu, quên chia `n`, broadcasting) | Bước 3 | Gradient quên chia cho `n` → sai số tương đối 3e-2 |
| Chưa hiểu mã | Không giải thích được vì sao mã cho kết quả đó | Bước 5 | Không rõ vì sao phải đổi dấu det khi hoán vị hàng |
| Spec/hiểu sai toán | Mã đúng theo spec nhưng spec sai quy ước | Bước 1 | Nhầm P(B→S) với P(S→B); nhầm S² với S′² |
| Test/oracle sai | Tính tay cho thấy oracle sai | **Bước 2′** → 6 | Đáp án trong slide mâu thuẫn định nghĩa (báo cáo mâu thuẫn, **không** sửa mã cho khớp slide) |
| Lỗi ở hàm chương trước | Test hàm hiện tại fail do hàm cũ | Mở **vòng trong riêng** cho hàm cũ, xong quay lại bước 6 | `det` Ch1 sai làm Cholesky Ch2 fail |

---

## 6. Sản phẩm theo từng bước

| Bước | Sản phẩm | Nơi lưu |
|---|---|---|
| 0 | (đọc, không sinh file) | `flow/RULES.md` |
| 1 | `spec.md` | `chapters/chX_*/spec.md` |
| 2 | Danh sách oracle + test đang fail | `chapters/chX_*/tests/` |
| 3 | Prompt (Mẫu 1) | `PROMPT_LOG.md`; prompt tiêu biểu chép vào `chapters/chX_*/prompts.md` |
| 4 | Mã nguồn, commit nhỏ | `mlmath/chX.py`, `chapters/chX_*/src/` |
| 5 | Ghi chú giải thích bằng lời của mình | `docs/explain/chX.md` |
| 6 | Báo cáo test (kết quả `pytest -v`, bảng đối chiếu thư viện, sai số) | `docs/test_report_chX.md` |
| 7 | Nhật ký lỗi + regression test | `PROMPT_LOG.md` (theo mẫu 9.1 của đề), `tests/` |
| 8 | Mã cuối, docstring, README, ví dụ chạy | `mlmath/`, `README.md` |
| 9 | Mục phản tư; changelog flow nếu có đổi | `chapters/chX_*/analysis.md`, mục 10 của file này |

---

## 7. DoD chương (Cổng 5)

Một chương chỉ **Hoàn thành** khi đủ tất cả:

- [ ] Mọi hàm trong mục "Cài đặt bắt buộc" của chương đã qua Cổng 4.
- [ ] Có **≥ 2 bài tự đặt** (1 cơ bản, 1 ứng dụng ML), mỗi bài có dữ liệu/đầu vào cụ thể và đáp án đối chiếu được.
- [ ] Các đề mẫu từ bài giảng đã chạy làm điểm xuất phát; nếu đáp án mâu thuẫn với kết quả thì đã báo cáo mâu thuẫn (RULES 5.4).
- [ ] `pytest` từ thư mục gốc pass (gồm cả chương trước); có đối chiếu độc lập, không chỉ kiểm shape.
- [ ] `prompts.md`: **≥ 2 prompt tiêu biểu**, trong đó **≥ 1 prompt AI trả lời sai hoặc chưa tốt**, kèm nguyên nhân và cách phát hiện.
- [ ] `analysis.md` khoảng 1 trang, **trả lời đủ câu hỏi phản biện** của chương.
- [ ] `PROMPT_LOG.md` đã cập nhật đủ mục của chương; công cụ AI và phiên bản đã khai báo.
- [ ] Chương 4: có thêm `selfstudy.md` (1–2 trang, lời của mình) và 3–5 câu hỏi tự đặt kèm trả lời.
- [ ] Mỗi thành viên giải thích được ít nhất một hàm bốc ngẫu nhiên (vấn đáp thử nội bộ).
- [ ] Commit nhỏ, thông điệp rõ; không còn file rác (`__pycache__`, `.pytest_cache`).

---