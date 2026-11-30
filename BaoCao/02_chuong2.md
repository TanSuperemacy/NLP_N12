# CHƯƠNG 2: PHÂN TÍCH VÀ KHÁM PHÁ DỮ LIỆU (UIT-VSMEC)

*(Gợi ý: Chương này được viết theo dạng văn xuôi liền mạch, không dùng gạch đầu dòng để bạn copy thẳng vào Word. Các khung **`[CHÈN ẢNH ...]`** đánh dấu vị trí chụp ảnh kết quả chạy từ Colab.)*

---

## 2.1. Nguồn dữ liệu và Cấu trúc tập tin

Bộ dữ liệu sử dụng trong đề tài là **UIT-VSMEC** (*Vietnamese Social Media Emotion Corpus*), được tải trực tiếp từ kho lưu trữ công khai `clapAI/UIT-VSMEC` trên Hugging Face thông qua script tự động trong `UIT_VSMEC_Nhom12.ipynb` và lưu cục bộ tại thư mục `data/1_clapAI_UIT-VSMEC_csv/`. Dữ liệu được tổ chức thành ba tập tin định dạng CSV tách biệt gồm `train.csv` phục vụ huấn luyện, `val.csv` dùng cho kiểm tra chéo ngoài và mở rộng dữ liệu ở giai đoạn sau, cùng `test.csv` đóng vai trò tập kiểm thử độc lập cuối cùng.

Mỗi tập tin gồm hai trường dữ liệu chính là `text` chứa nguyên văn câu bình luận tiếng Việt thu thập từ Facebook và `label` chứa nhãn cảm xúc chuẩn hóa dưới dạng chuỗi ký tự thuộc 7 lớp: *Enjoyment, Disgust, Other, Sadness, Anger, Fear* và *Surprise*. Tổng cộng toàn bộ ngữ liệu có **6,927 mẫu** bình luận ngắn. Khi khảo sát trực tiếp bằng `train_df.head()`, các câu bình luận giữ nguyên đặc thù ngôn ngữ mạng xã hội như từ viết tắt, lỗi gõ dấu rời rạc, chuỗi ký tự kéo dài và biểu tượng cảm xúc đi kèm cuối câu.

> **[CHÈN ẢNH 2.1]**
> - **Nội dung ảnh:** Ảnh chụp kết quả chạy Cell 8 trong `UIT_VSMEC_Nhom12.ipynb` (hiển thị số dòng Train/Val/Test, kiểm tra Null/Duplicates, bảng `strat_df` và 5 dòng đầu `train_df.head()`).
> - **Chú thích gợi ý dưới ảnh:** *Hình 2.1: Kết quả nạp dữ liệu, kiểm tra chất lượng và xem trước 5 mẫu đầu tiên của tập Train.*

---

## 2.2. Kiểm tra chất lượng dữ liệu và Ghi chú khoa học

Trước khi đưa văn bản vào khâu tiền xử lý, nhóm tiến hành kiểm tra tính toàn vẹn của cả ba tập dữ liệu bằng hàm `isnull().sum()` và `duplicated().sum()` trong thư viện `pandas`. Kết quả thống kê cho thấy cả ba tập `train.csv`, `val.csv` và `test.csv` đều **không có giá trị thiếu (`Null/NaN = 0`)**, tức mọi mẫu bình luận đều có đủ cả nội dung văn bản lẫn nhãn phân loại hợp lệ.

Đối với kiểm tra trùng lặp hoàn toàn trên cặp `(text, label)`, tập Train ghi nhận **3 dòng trùng lặp**, tập Test có **1 dòng trùng lặp** và tập Validation không có dòng trùng lặp nào (`Val = 0`). Tỷ lệ trùng lặp này chỉ chiếm khoảng 0.05% tổng dữ liệu nên gần như không tạo ra sai lệch thống kê đáng kể. Để giữ nguyên kích thước 5,548 – 686 – 693 mẫu nhằm đối sánh sòng phẳng với các kết quả công bố trước đó, nhóm giữ nguyên số lượng mẫu gốc của bộ dữ liệu thay vì xóa bỏ 4 dòng trùng lặp này.

Trong quá trình đối chiếu số liệu với bài báo gốc của Ho et al. (2020), nhóm ghi nhận một sai khác nhỏ về số lượng mẫu ở phân bố chi tiết. Cụ thể, Bảng 7 trong bài báo gốc liệt kê tập Train có 1,573 mẫu thuộc nhãn *Enjoyment*, trong khi phiên bản công khai tải từ `clapAI/UIT-VSMEC` có 1,558 mẫu *Enjoyment* trên tổng 5,548 mẫu Train. Sự chênh lệch nhẹ này nhiều khả năng xuất phát từ việc nhóm tác giả lọc lại hoặc chuẩn hóa nhẹ dữ liệu trước khi phát hành công khai. Do đó, mọi phép so sánh với bài báo trong Chương 4 đều đặt trên cơ sở tham chiếu học thuật khách quan theo đúng bản phân phối công khai này.

---

## 2.3. Phân chia dữ liệu phân tầng (Stratified Split 80-10-10)

Bộ dữ liệu UIT-VSMEC được chia sẵn theo tỷ lệ xấp xỉ **80% – 10% – 10%**, tương ứng với **5,548 mẫu** cho tập Train (`80.1%`), **686 mẫu** cho tập Validation (`9.9%`) và **693 mẫu** cho tập Test (`10.0%`). Việc giữ nguyên ranh giới phân chia này ngay từ đầu bảo đảm tập Test hoàn toàn độc lập, không bị tác động trong suốt quá trình thiết kế từ điển chuẩn hóa teencode hay dò tìm siêu tham số `C`.

Quan trọng hơn, cả ba tập dữ liệu đều tuân theo nguyên tắc **phân chia phân tầng (*Stratified Split*)**, tức tỷ lệ phần trăm của từng nhãn cảm xúc trong Train, Validation và Test được giữ tương đồng nhau. Cách chia này tránh tình trạng một nhãn hiếm như *Surprise* chỉ rơi vào tập huấn luyện mà vắng mặt hoặc thiếu hụt quá mức ở tập kiểm thử. Bảng 2.1 bên dưới tổng hợp số lượng mẫu và tỷ lệ phần trăm chi tiết của từng nhãn trên cả ba tập dữ liệu.

**Bảng 2.1: Phân bố số lượng mẫu và tỷ lệ phần trăm 7 nhãn trên Train, Validation và Test**

| Nhãn cảm xúc | Train (mẫu) | Train (%) | Validation (mẫu) | Validation (%) | Test (mẫu) | Test (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Enjoyment | 1,558 | 28.08% | 214 | 31.20% | 193 | 27.85% |
| Disgust | 1,071 | 19.30% | 135 | 19.68% | 132 | 19.05% |
| Other | 1,021 | 18.40% | 141 | 20.55% | 129 | 18.61% |
| Sadness | 947 | 17.07% | 86 | 12.54% | 116 | 16.74% |
| Anger | 391 | 7.05% | 49 | 7.14% | 40 | 5.77% |
| Fear | 318 | 5.73% | 31 | 4.52% | 46 | 6.64% |
| Surprise | 242 | 4.36% | 30 | 4.37% | 37 | 5.34% |
| **Tổng cộng** | **5,548** | **100.00%** | **686** | **100.00%** | **693** | **100.00%** |

---

## 2.4. Phân tích mất cân bằng nhãn (Class Imbalance)

Quan sát số liệu ở Bảng 2.1 và biểu đồ phân bố tập Train cho thấy bộ dữ liệu UIT-VSMEC bị **mất cân bằng lớp khá nghiêm trọng**. Bốn nhãn phổ biến nhất gồm *Enjoyment* (1,558 mẫu), *Disgust* (1,071 mẫu), *Other* (1,021 mẫu) và *Sadness* (947 mẫu) chiếm tới **4,597 mẫu**, tương đương **82.85%** toàn bộ tập huấn luyện. Ngược lại, ba nhãn thiểu số là *Anger* (391 mẫu), *Fear* (318 mẫu) và *Surprise* (242 mẫu) chỉ chiếm **17.15%** dữ liệu. Đáng chú ý, lớp nhiều nhất (*Enjoyment*) có số lượng mẫu gấp **6.44 lần** lớp ít nhất (*Surprise*).

> **[CHÈN ẢNH 2.2]**
> - **Nội dung ảnh:** Ảnh chụp biểu đồ cột phân bố 7 nhãn cảm xúc trên tập Train (kết quả chạy Cell 9 dùng `sns.countplot` trong `UIT_VSMEC_Nhom12.ipynb`).
> - **Chú thích gợi ý dưới ảnh:** *Hình 2.2: Biểu đồ phân bố số lượng mẫu của 7 nhãn cảm xúc trên tập Train UIT-VSMEC.*

Sự chênh lệch tỷ lệ mẫu này tác động trực tiếp đến cách thiết kế mô hình ở Chương 3. Nếu huấn luyện `LinearSVC` với trọng số mặc định và chọn siêu tham số theo `accuracy`, siêu phẳng phân tách có xu hướng ưu tiên đúng các lớp chiếm đa số và dễ bỏ sót các lớp thiểu số như *Surprise* hay *Anger*. Vì vậy, nhóm sử dụng đồng thời hai biện pháp kỹ thuật: bật tham số `class_weight='balanced'` để tăng mức phạt khi mô hình dự đoán sai ở các lớp ít mẫu, và đặt `scoring='f1_macro'` trong `GridSearchCV` để ép quá trình tìm kiếm tham số `C` tối ưu cân bằng trên cả 7 nhãn thay vì chỉ tối ưu theo độ chính xác tổng thể.
