# Quy trình Vibe Coding (A1)

## 1. Mục tiêu

Quy trình này quy định cách sử dụng AI để hỗ trợ triển khai các hàm toán học trong dự án. AI chỉ đóng vai trò trợ lý; nhóm chịu trách nhiệm về đặc tả, tính đúng đắn toán học, kiểm chứng, đọc hiểu và nghiệm thu mã nguồn.

Flow được thực hiện theo từng hàm hoặc từng bài toán nhỏ. Không chuyển sang bước tiếp theo nếu chưa đáp ứng điều kiện của cổng chất lượng tương ứng.

## 2. Sơ đồ quy trình

```mermaid
flowchart TD
    A(["BẮT ĐẦU: Chọn một hàm / bài toán nhỏ"])
    B["1. Xác định nhiệm vụ và phạm vi<br/>Đọc yêu cầu chương, RULES.md,<br/>kiểm tra hàm đã có thể tái sử dụng"]
    C["2. Xây dựng đặc tả<br/>Công thức, đầu vào, đầu ra, shape,<br/>miền xác định và trường hợp biên"]
    D["3. Thiết kế kiểm chứng trước khi code<br/>Test case, kết quả tính tay, oracle độc lập,<br/>tính chất toán học và dung sai"]
    G1{"CỔNG 1<br/>Đặc tả và Oracle đã đủ rõ,<br/>độc lập và kiểm chứng được?"}
    E["4. Soạn prompt có ngữ cảnh<br/>Đưa spec, RULES, hàm phụ thuộc,<br/>giới hạn thư viện và yêu cầu đầu ra"]
    F["5. AI đề xuất thuật toán và sinh mã<br/>Yêu cầu giải thích công thức,<br/>triển khai từng hàm nhỏ và đề xuất test"]
    G2{"CỔNG 2<br/>Con người đã hiểu mã?<br/>Đúng công thức, đúng shape,<br/>không vi phạm RULES?"}
    H["6. Kiểm chứng<br/>Unit test, oracle độc lập, tính chất toán học,<br/>trường hợp biên và sai số số học"]
    G3{"CỔNG 3<br/>Tất cả kiểm thử và tiêu chí<br/>kiểm chứng đều đạt?"}
    I["7. Phân tích lỗi và gỡ lỗi<br/>Tái hiện lỗi tối thiểu, xác định nguyên nhân,<br/>ghi log, sửa mã và bổ sung regression test"]
    J["8. Refactor và hoàn thiện tài liệu<br/>Type hints, docstring, cấu trúc mã,<br/>README và ví dụ sử dụng"]
    K["Chạy lại toàn bộ test<br/>Test cũ + regression test"]
    L{"Kiểm thử sau refactor<br/>vẫn đạt?"}
    M["9. Đánh giá Definition of Done<br/>Checklist, prompt log, khả năng giải thích,<br/>kết quả test và Git commit"]
    N{"Đạt toàn bộ DoD?"}
    O(["HOÀN THÀNH HÀM / BÀI TẬP"])
    P["Ghi nhận thiếu sót và quay lại<br/>đúng bước cần điều chỉnh"]

    A --> B --> C --> D --> G1
    G1 -- "Không" --> P
    P --> C
    G1 -- "Có" --> E --> F --> G2
    G2 -- "Không hiểu / sai quy tắc" --> E
    G2 -- "Đặc tả sai hoặc thiếu" --> C
    G2 -- "Đạt" --> H --> G3
    G3 -- "Không đạt" --> I --> H
    G3 -- "Đạt" --> J --> K --> L
    L -- "Không" --> I
    L -- "Có" --> M --> N
    N -- "Chưa đạt" --> P
    N -- "Đạt" --> O
```

## 3. Mô tả các bước

| Bước | Công việc thực hiện | Sản phẩm / bằng chứng |
|---|---|---|
| **1. Xác định nhiệm vụ và phạm vi** | Chọn một hàm hoặc bài toán nhỏ trong chương đang làm. Đọc yêu cầu tương ứng trong đề, kiểm tra `RULES.md`, xác định các hàm đã có trong `mlmath/` có thể tái sử dụng và các thư viện được phép dùng. | Nhiệm vụ, phạm vi và các phụ thuộc được xác định. |
| **2. Xây dựng đặc tả** | Mô tả mục đích, công thức toán học, tham số, kiểu dữ liệu, shape đầu vào/đầu ra, miền xác định, trường hợp biên và cách xử lý lỗi. | `spec.md` hoặc mục đặc tả tương ứng. |
| **3. Thiết kế kiểm chứng trước khi code** | Tự xác định kết quả mong đợi bằng tính tay, ví dụ toán học, công thức độc lập, tính chất toán học hoặc thư viện làm oracle. Chuẩn bị dữ liệu thường, dữ liệu biên, dữ liệu không hợp lệ và dung sai phù hợp. Không lấy chính kết quả từ mã AI làm đáp án chuẩn. | Test case có kết quả kỳ vọng và nguồn đối chiếu rõ ràng. |
| **4. Soạn prompt có ngữ cảnh** | Cung cấp cho AI yêu cầu, đặc tả, quy tắc thư viện, hàm phụ thuộc, định dạng đầu ra và giới hạn phạm vi. Yêu cầu AI nêu thuật toán và công thức trước khi viết mã. | Prompt được ghi trong `PROMPT_LOG.md` và/hoặc `prompts.md`. |
| **5. AI đề xuất thuật toán và sinh mã** | Yêu cầu AI triển khai từng hàm nhỏ. Mã cần có type hints, docstring, xử lý đầu vào và giải thích cách thuật toán hiện thực công thức. AI có thể đề xuất test nhưng nhóm phải tự đánh giá test đó. | Mã nguồn ban đầu, giải thích thuật toán và test đề xuất. |
| **6. Kiểm chứng** | Chạy unit test; so sánh với oracle độc lập; kiểm tra tính chất toán học; thử trường hợp biên, đầu vào không hợp lệ và độ ổn định số học. Phân biệt lỗi công thức, lỗi cài đặt, lỗi dữ liệu và sai số số học. | Kết quả chạy test, kết quả đối chiếu và ghi nhận sai lệch. |
| **7. Phân tích lỗi và gỡ lỗi** | Khi có lỗi, tạo đầu vào nhỏ nhất có thể tái hiện lỗi; xác định kết quả thực tế và kết quả mong đợi; tìm nguyên nhân gốc; yêu cầu AI hỗ trợ sửa đúng phạm vi. Bổ sung regression test để lỗi đã sửa không tái xuất hiện. | Bản ghi lỗi, nguyên nhân, thay đổi mã và regression test. |
| **8. Refactor và hoàn thiện tài liệu** | Sau khi thuật toán đã vượt qua kiểm chứng, làm sạch cấu trúc mã, loại bỏ phần lặp, bổ sung type hints, docstring, ví dụ sử dụng và cập nhật tài liệu. Không thay đổi hành vi đã được kiểm chứng nếu không có lý do rõ ràng. | Mã được tổ chức lại và tài liệu cập nhật. |
| **9. Đánh giá Definition of Done** | Chạy lại toàn bộ test sau refactor; đối chiếu checklist; kiểm tra prompt log; xác nhận thành viên có thể giải thích thuật toán và các quyết định triển khai; commit phiên bản đạt yêu cầu. | Checklist hoàn tất, log đầy đủ và Git commit. |

## 4. Các cổng chất lượng (Quality Gates)

### Cổng 1 – Đặc tả và Oracle

**Thời điểm:** Sau bước 3, trước khi yêu cầu AI sinh mã.

Chỉ được đi tiếp khi:

- Công thức và giả định toán học đã được xác định.
- Đầu vào, đầu ra, kiểu dữ liệu và shape được mô tả rõ.
- Có test case và kết quả kỳ vọng được xác định độc lập với mã AI.
- Có trường hợp biên và đầu vào không hợp lệ phù hợp với hàm.
- Oracle và dung sai được lựa chọn hợp lý, không dùng chính hàm đang kiểm thử để tự xác nhận kết quả.

**Nếu không đạt:** Quay lại bước 2 hoặc 3 để bổ sung đặc tả và thiết kế kiểm chứng. Chưa sinh mã.

### Cổng 2 – Hiểu mã và tuân thủ quy tắc

**Thời điểm:** Sau bước 5, trước khi chạy kiểm chứng chính thức.

Chỉ được đi tiếp khi:

- Thành viên có thể giải thích thuật toán và công thức.
- Mã bám sát đặc tả, không nhầm chỉ số, kích thước hoặc quy ước vector/ma trận.
- Không dùng thư viện bị cấm để thay thế phần phải tự cài đặt.
- Không sửa trực tiếp dữ liệu đầu vào trái với quy ước bất biến.
- Các trường hợp lỗi và trường hợp biên đã được xử lý theo đặc tả.

**Nếu không đạt:** Nếu mã khó hiểu hoặc vi phạm quy tắc, điều chỉnh prompt và yêu cầu AI giải thích/sửa lại. Nếu phát hiện đặc tả sai hoặc thiếu, quay lại bước 2.

### Cổng 3 – Kiểm chứng kết quả

**Thời điểm:** Sau bước 6.

Chỉ được đi tiếp khi:

- Unit test đạt.
- Kết quả khớp với oracle độc lập trong dung sai đã xác định.
- Các tính chất toán học liên quan được kiểm tra.
- Trường hợp biên và đầu vào không hợp lệ được xử lý đúng.
- Sai số số học, nếu có, đã được giải thích và nằm trong giới hạn chấp nhận.

**Nếu không đạt:** Chuyển sang bước 7. Sau khi sửa, phải chạy lại các test liên quan và toàn bộ test cần thiết trước khi tiếp tục.

## 5. Quy tắc cho các vòng lặp

| Tình huống | Quay lại bước | Cách xử lý |
|---|---|---|
| Đặc tả chưa rõ hoặc thiếu điều kiện | **Bước 2** | Bổ sung công thức, điều kiện đầu vào, đầu ra và trường hợp biên. |
| Chưa có test hoặc oracle đáng tin cậy | **Bước 3** | Thiết kế lại test và xác định nguồn kết quả kỳ vọng độc lập. |
| AI sinh mã sai, khó hiểu hoặc vi phạm `RULES.md` | **Bước 4–5** | Điều chỉnh prompt, yêu cầu giải thích hoặc sinh lại phần mã liên quan. |
| Test thất bại | **Bước 7** | Tái hiện lỗi, tìm nguyên nhân, sửa mã, bổ sung regression test rồi kiểm chứng lại. |
| Refactor làm thay đổi kết quả hoặc khiến test thất bại | **Bước 7** | Xác định thay đổi gây lỗi, sửa và chạy lại toàn bộ test. |
| Chưa đạt checklist DoD | **Bước tương ứng với tiêu chí còn thiếu** | Bổ sung phần còn thiếu; không đánh dấu hoàn thành khi chưa đạt. |

## 6. Definition of Done – Điều kiện hoàn thành

Một hàm hoặc bài tập chỉ được đánh dấu **Hoàn thành (Done)** khi đáp ứng tất cả điều kiện:

- [ ] Có đặc tả rõ ràng, đúng yêu cầu chương.
- [ ] Có test case và oracle độc lập.
- [ ] Mã tuân thủ `RULES.md` và quy ước dữ liệu.
- [ ] Thành viên đã đọc, hiểu và giải thích được thuật toán.
- [ ] Unit test, kiểm chứng oracle và các tính chất toán học đều đạt.
- [ ] Có kiểm tra trường hợp biên, đầu vào không hợp lệ và sai số số học khi phù hợp.
- [ ] Có type hints, docstring và tài liệu cần thiết.
- [ ] Đã refactor và chạy lại toàn bộ test.
- [ ] Có prompt log ghi nhận quá trình AI hỗ trợ, bao gồm cả kết quả sai hoặc chưa tốt.
- [ ] Đã commit phiên bản hoàn thành lên Git.

## 7. Liên kết với các tài liệu trong thư mục `flow/`

| Tài liệu | Vai trò trong quy trình |
|---|---|
| `RULES.md` | Quy định vai trò AI, thư viện được phép/cấm, quy ước dữ liệu và phong cách mã. |
| `prompt_templates.md` | Cung cấp mẫu prompt cho sinh hàm, giải thích mã, gỡ lỗi và refactor. |
| `checklist.md` | Chi tiết hóa các điều kiện Definition of Done. |
| `risks.md` | Nhận diện rủi ro khi dùng AI và biện pháp phòng ngừa tương ứng. |
| `PROMPT_LOG.md` ở thư mục gốc | Lưu prompt, kết quả AI, kiểm chứng, lỗi, cách sửa và bài học. |

## 8. Nguyên tắc vận hành

1. **Đặc tả trước, sinh mã sau:** Không yêu cầu AI viết mã khi chưa xác định rõ bài toán và cách kiểm chứng.
2. **Oracle độc lập:** Kết quả của mã AI không được dùng làm đáp án chuẩn để tự kiểm tra chính nó.
3. **Con người chịu trách nhiệm:** AI hỗ trợ đề xuất, giải thích và sửa mã; nhóm quyết định chấp nhận hay từ chối kết quả.
4. **Kiểm chứng sau mỗi thay đổi:** Mọi sửa lỗi hoặc refactor có ảnh hưởng đến mã đều phải được kiểm thử lại.
5. **Lưu vết đầy đủ:** Ghi nhận quá trình sử dụng AI và các quyết định quan trọng để có thể tái lập và phản tư.
6. **Hoàn thành theo DoD:** Không đánh dấu Done chỉ vì mã chạy được; phải đáp ứng đầy đủ các tiêu chí về đặc tả, hiểu mã, kiểm chứng và tài liệu.
