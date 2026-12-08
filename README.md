# Hỏi đáp trực quan trên ảnh viễn thám đa phương thức (VQA)

Thực nghiệm mô phỏng **Mini-RSVQA-Sim** cho tiểu luận "Học máy và ứng dụng: VQA trên ảnh viễn thám đa phương thức".

- Sinh viên: Nguyễn Vũ Kiều Kha, MSSV 4651130057
- Học phần: Nhập môn học máy

## Nội dung

Mỗi cảnh mô phỏng có ba phương thức ảnh (VHR, MS, SAR) và 6 câu hỏi. Mô hình trả lời câu hỏi bằng cách mã hóa ảnh (CNN), mã hóa câu hỏi (embedding + GRU), hợp nhất bằng nhân từng phần tử rồi phân loại 18 đáp án. Thực nghiệm so sánh 6 cấu hình đầu vào trên ảnh sạch và ảnh có mây.

## Cấu trúc thư mục

| Đường dẫn | Mô tả |
|---|---|
| `rsvqa_sim.py` | Sinh dữ liệu mô phỏng (cảnh, ba phương thức ảnh, mây, câu hỏi và đáp án) |
| `train_eval.py` | Xây dựng mô hình, huấn luyện và đánh giá 6 cấu hình với 3 hạt giống |
| `ket_qua_vqa.json` | Kết quả của các lượt chạy (độ chính xác, theo loại câu hỏi, số tham số, thời gian) |
| `hinh_anh/` | Các hình kết quả: cảnh mẫu, phân bố đáp án, so sánh mô hình, theo loại câu hỏi, đường cong huấn luyện |
| `requirements.txt` | Thư viện cần cài |

Thư mục `data/` không đưa lên GitHub vì khá nặng (khoảng 65 MB). Code tự sinh lại dữ liệu vào `data/` ở lần chạy đầu tiên.

## Cách chạy

Cài thư viện:

```
pip install -r requirements.txt
```

Chạy toàn bộ 6 cấu hình, 3 hạt giống (CPU, khoảng 31 phút):

```
python train_eval.py
```

Chạy thử nhanh một cấu hình:

```
MODELS=vhr SEEDS=0 EPOCHS=2 OUT=thu.json python train_eval.py
```

Các biến môi trường (có mặc định): `N_TRAIN=4000`, `N_VAL=500`, `N_TEST=1000`, `SEEDS=0,1,2`, `EPOCHS=12`, `MODELS=blind,vhr,vhr_ms,vhr_sar,ms_sar,full`. Nếu `ket_qua_vqa.json` đã có, code bỏ qua các lượt đã chạy xong. Muốn chạy lại từ đầu thì xóa hoặc đổi tên file này.

Trên Google Colab: tải `rsvqa_sim.py` và `train_eval.py` lên rồi chạy `!python train_eval.py` (đã có sẵn TensorFlow, NumPy, SciPy).

## Kết quả

Độ chính xác tổng thể (%), trung bình ± độ lệch chuẩn qua 3 hạt giống:

| Cấu hình | Ảnh sạch | Ảnh có mây |
|---|---|---|
| Chỉ câu hỏi | 46,7 ± 0,2 | 47,8 ± 0,3 |
| VHR | 79,5 ± 0,3 | 73,2 ± 0,5 |
| VHR+MS | 80,4 ± 0,9 | 73,4 ± 0,4 |
| VHR+SAR | 80,8 ± 0,3 | 77,8 ± 0,8 |
| MS+SAR | 80,1 ± 0,2 | 77,9 ± 0,9 |
| VHR+MS+SAR | 81,3 ± 0,6 | 77,7 ± 1,4 |

Khi có mây, các cấu hình có SAR giữ độ chính xác tốt hơn VHR khoảng 4,5 đến 4,7 điểm.

## Tài liệu tham khảo

Boussaid et al., *Visual Question Answering on Multiple Remote Sensing Image Modalities*, CVPR Workshops (EarthVision) 2025, arXiv:2505.15401.
