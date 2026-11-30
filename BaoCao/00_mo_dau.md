# PHẦN MỞ ĐẦU

*(Gợi ý: Bạn có thể copy trực tiếp từng mục bên dưới dán vào file Word. Các chỗ có dấu `[...]` là thông tin nhóm tự điền/điều chỉnh cho khớp thực tế phân công.)*

---

## LỜI CẢM ƠN

Lời đầu tiên, nhóm 12 xin gửi lời cảm ơn chân thành đến cô Trần Thị Dung — giảng viên hướng dẫn môn Nhập môn Xử lý Ngôn ngữ Tự nhiên tại Trường Đại học Giao thông Vận tải Phân hiệu tại TP. Hồ Chí Minh. Trong suốt quá trình thực hiện đề tài *"Nhận diện cảm xúc văn bản mạng xã hội tiếng Việt (UIT-VSMEC)"*, những góp ý trực tiếp của cô về quy trình khám phá dữ liệu, cách xử lý mất cân bằng nhãn và thiết kế pipeline thực nghiệm đã giúp nhóm định hình đúng hướng tiếp cận và hoàn thiện mô hình.

Nhóm cũng xin cảm ơn quý thầy cô Bộ môn Công nghệ Thông tin đã tạo điều kiện về học liệu và môi trường học tập để nhóm hoàn thành bài tập lớn này. Dù đã cố gắng kiểm tra kỹ lưỡng mã nguồn và số liệu thực nghiệm, báo cáo khó tránh khỏi những thiếu sót nhất định. Nhóm rất mong nhận được ý kiến đóng góp của cô để tiếp tục hoàn thiện hơn.

---

## BẢNG PHÂN CHIA CÔNG VIỆC NHÓM 12

*(Lưu ý: Nhóm kiểm tra và chỉnh sửa lại cột "Nhiệm vụ chính" và "Mức độ đóng góp" cho đúng thực tế trước khi nộp.)*

| STT | Họ và tên | Mã sinh viên | Nhiệm vụ chính | Mức độ hoàn thành |
| :-: | :--- | :--- | :--- | :-: |
| 1 | Lê Anh Pha | `[Điền MSSV]` | `[Ví dụ: Khám phá dữ liệu, tổng hợp lý thuyết & viết báo cáo Chương 1-2]` | `[100%]` |
| 2 | Lê Nguyễn Huy Phát | `[Điền MSSV]` | `[Ví dụ: Tối ưu tiền xử lý, FeatureUnion, Pipeline chống Data Leakage & Ablation Study]` | `[100%]` |
| 3 | Nguyễn Ngọc Quý | `[Điền MSSV]` | `[Ví dụ: Thử nghiệm GridSearchCV, phân tích lỗi & viết báo cáo Chương 4]` | `[100%]` |
| 4 | Âu Dương Tấn | `[Điền MSSV]` | `[Ví dụ: Xây dựng pipeline chuẩn, tạo Notebook, đồng bộ sơ đồ A4 & viết báo cáo]` | `[100%]` |
| 5 | Trần Minh Tấn | `[Điền MSSV]` | `[Ví dụ: Chuẩn hóa từ điển teencode, kiểm thử dữ liệu & hoàn thiện tài liệu]` | `[100%]` |

---

## MỞ ĐẦU

### 1. Lý do chọn đề tài

Bình luận tiếng Việt trên mạng xã hội chứa nhiều tín hiệu cảm xúc nhưng lại không tuân theo quy chuẩn văn bản thông thường. Người dùng thường viết tắt theo thói quen cá nhân, gõ kéo dài ký tự để nhấn mạnh, dùng xen kẽ emoticon hoặc emoji và nhiều khi bỏ qua dấu câu. Các bộ tách từ hay công cụ làm sạch văn bản mặc định thường xóa mất ký tự đặc biệt hoặc hiểu sai các biến thể viết tắt này, khiến mô hình học máy bỏ sót tín hiệu phân loại quan trọng.

Bài toán nhận diện cảm xúc (Emotion Recognition) trên bộ dữ liệu UIT-VSMEC đòi hỏi phân biệt 7 trạng thái cảm xúc rời rạc gồm *Enjoyment, Disgust, Other, Sadness, Anger, Fear* và *Surprise*, thay vì chỉ chia hai cực tích cực – tiêu cực. Bên cạnh độ nhiễu văn bản, bộ dữ liệu này còn mất cân bằng số lượng mẫu khá rõ giữa nhóm nhãn phổ biến và nhóm nhãn hiếm. Việc xây dựng một pipeline xử lý tiếng Việt chuyên biệt kết hợp với mô hình tuyến tính TF-IDF + Linear SVM là hướng đi phù hợp để kiểm chứng khả năng khai thác đặc trưng bề mặt trước khi mở rộng sang các kiến trúc học sâu tốn nhiều tài nguyên.

### 2. Mục tiêu đề tài

Đề tài hướng đến việc xây dựng và đánh giá hệ thống phân loại tự động bình luận tiếng Việt trên Facebook vào 7 nhãn cảm xúc của UIT-VSMEC. Hệ thống cần giải quyết triệt để lỗi chuẩn hóa văn bản mạng xã hội, đảm bảo không xảy ra rò rỉ dữ liệu (Data Leakage) trong quá trình trích xuất đặc trưng và tinh chỉnh mô hình.

Về mặt thực nghiệm, nhóm đặt mục tiêu tìm ra giá trị siêu tham số điều chuẩn `C` tối ưu cho `LinearSVC` theo tiêu chí `f1_macro` để cải thiện khả năng nhận diện ở các nhãn ít mẫu. Kết quả của mô hình được đối chiếu sòng phẳng trên cùng tập Train gốc với mô hình chuẩn `SVM + BoW` và `CNN + word2Vec` trong bài báo công bố bộ dữ liệu UIT-VSMEC (Ho et al., 2020), đồng thời kiểm chứng đóng góp của từng thành phần thông qua nghiên cứu bóc tách (Ablation Study).

### 3. Đối tượng và phạm vi nghiên cứu

Đối tượng nghiên cứu chính là tập 6,927 bình luận tiếng Việt đã được gán nhãn trong bộ dữ liệu UIT-VSMEC (tải từ nguồn `clapAI/UIT-VSMEC`), chia sẵn thành tập Train (5,548 mẫu), Validation (686 mẫu) và Test (693 mẫu).

Phạm vi kỹ thuật giới hạn ở các phương pháp học máy cổ điển và xử lý ngôn ngữ tự nhiên dựa trên đặc trưng thống kê, không sử dụng mô hình ngôn ngữ lớn hay mạng nơ-ron sâu. Cụ thể, pipeline sử dụng chuẩn hóa Unicode NFC, ánh xạ emoji/emoticon và dấu câu biểu cảm, từ điển chuẩn hóa teencode khách quan, tách từ bằng thư viện `pyvi`, trích xuất đặc trưng kép `FeatureUnion` (Word n-gram `(1, 2)` kết hợp `char_wb` n-gram `(2, 5)`) với `sublinear_tf=True` và bộ phân loại `LinearSVC(class_weight='balanced')` trong thư viện `scikit-learn`.

### 4. Sản phẩm bàn giao và Bố cục báo cáo

Sau quá trình thực nghiệm, nhóm bàn giao đầy đủ mã nguồn và kết quả gồm:
- Mã nguồn hoàn chỉnh trên Google Colab và kịch bản Python độc lập: `UIT_VSMEC_Nhom12.ipynb`, `run_pipeline.py`.
- Sơ đồ tổng quan quy trình xử lý trong 1 trang A4: `pipeline.pdf`.
- Tập kết quả dự đoán trên 693 mẫu kiểm thử: `predictions.csv` (gồm 4 cột `id`, `text`, `ground_truth`, `predicted_label`).
- Bảng đối sánh siêu tham số `C` qua 5-Fold Cross-Validation (`c_comparison_results.csv`) và biểu đồ ma trận nhầm lẫn (`confusion_matrix.png`).

Phần nội dung chính của báo cáo được tổ chức thành 5 chương:
- **Chương 1 — Tổng quan đề tài và Cơ sở lý thuyết:** Trình bày bối cảnh bài toán, kết quả tham chiếu từ bài báo gốc UIT-VSMEC và nền tảng lý thuyết của TF-IDF, `FeatureUnion`, `LinearSVC`, cùng các thang đo đánh giá.
- **Chương 2 — Phân tích và Khám phá dữ liệu UIT-VSMEC:** Mô tả cấu trúc dữ liệu, kết quả kiểm tra giá trị thiếu, trùng lặp, phân chia phân tầng 80-10-10 và mức độ mất cân bằng giữa 7 nhãn cảm xúc.
- **Chương 3 — Thiết kế Pipeline và Cài đặt mô hình:** Giải thích chi tiết 11 bước tiền xử lý văn bản, cấu hình trích xuất đặc trưng kép, thiết kế `Pipeline` chống rò rỉ dữ liệu và hai giao thức huấn luyện (*Train-Only* và *Train + Val*).
- **Chương 4 — Thực nghiệm, Đánh giá kết quả và Phân tích lỗi:** Báo cáo bảng chọn `C`, kết quả trên Validation và Test, đối sánh với bài báo gốc, bảng Ablation Study và phân tích các cặp nhãn hay nhầm lẫn qua ma trận nhầm lẫn.
- **Chương 5 — Kết luận và Hướng phát triển:** Tóm tắt kết quả đạt được, chỉ ra các hạn chế kỹ thuật của mô hình tuyến tính và đề xuất hướng cải thiện tiếp theo.
