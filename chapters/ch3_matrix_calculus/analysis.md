# Phân tích phản biện — Chương 3

## 1. Lỗi đánh máy đạo hàm định thức (slide trang 48–49)
Slide viết `grad det(X) = (X*)^T = det(X) X^{-1}`, hai vế không khớp. Ma trận phần phụ đại số là `det(X) (X^{-1})^T`, nên công thức đúng có dấu chuyển vị. `grad_det` cài theo công thức đúng. Ca kiểm chứng: `X = [[1,2],[3,4]]` cho `[[4,-3],[-2,1]]`, khớp SymPy.

## 2. Chọn delta cho đạo hàm số
Sai số tương đối với `f = sin(x1) exp(0.5 x2)` tại (1.1, 0.7):

| delta | sai phân tiến | sai phân trung tâm |
|---|---|---|
| 1e-2 | 7.2e-03 | 1.2e-05 |
| 1e-4 | 7.2e-05 | 1.2e-09 |
| 1e-6 | 7.2e-07 | 6.1e-11 |
| 1e-8 | 1.6e-08 | 8.4e-09 |
| 1e-12 | 2.9e-04 | 5.3e-05 |

Delta lớn thì sai số cắt cụt chiếm ưu thế, delta quá nhỏ thì sai số làm tròn chiếm ưu thế.

## 3. Hạn chế: delta cố định khi |x| lớn
`numerical_hessian` dùng delta tuyệt đối. Với `f = ||x||^2 + x1 x2` tại |x| cỡ 7e3: delta=1e-4 (mặc định) sai 0.51; delta=1e-2 sai 1.2e-4; delta=1 sai 0 (vì f là bậc hai). Người gọi cần chọn delta theo thang của x. Chưa đổi mặc định vì công thức trong spec dùng delta tuyệt đối, và bước tỉ lệ theo |x| cũng sai với hàm dao động.

## 4. Vì sao cần hai oracle?
Đạo hàm số tự cài có thể sai cùng chiều với công thức giải tích, ví dụ cùng nhầm bố trí. SymPy là oracle độc lập, nên bảng đạo hàm được kiểm bằng cả hai.

## 5. Bố trí mẫu số
Jacobian ở đây là `(m, n)` với m là số biến vào, tức chuyển vị của Jacobian trong SymPy hay JAX. Vì vậy quy tắc chuỗi là `grad f @ grad g`, đảo thứ tự so với bố trí tử số.

## 6. Bậc hội tụ Taylor
Khi giảm ||dx|| 10 lần, sai số bậc 1 giảm khoảng 100 lần, bậc 2 giảm khoảng 1000 lần. Test kiểm tra hai độ dốc 2 và 3. Kết luận này cần hàm đủ trơn, và không quan sát được khi sai số đã chạm mức làm tròn.

## 7. det(X) gần suy biến
`grad_det` tính qua `det(X) (X^{-1})^T` nên ném `ValueError` khi X suy biến, dù đạo hàm của định thức vẫn tồn tại (bằng ma trận phần phụ đại số). Đây là hạn chế của cách cài đặt.
