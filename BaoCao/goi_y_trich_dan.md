# GỢI Ý VỊ TRÍ CHÈN TRÍCH DẪN TÀI LIỆU THAM KHẢO `[1]`–`[5]` TRONG `BaoCaoNLP.docx`

Danh sách tài liệu tham khảo hiện có ở cuối `BaoCaoNLP.docx`:
- **`[1]`** V. A. Ho et al. (2020) — Bài báo gốc UIT-VSMEC (*Emotion Recognition for Vietnamese Social Media Text*)
- **`[2]`** `clapAI/UIT-VSMEC` — Nguồn bộ dữ liệu trên Hugging Face
- **`[3]`** F. Pedregosa et al. — Thư viện `scikit-learn` (`TfidfVectorizer`, `FeatureUnion`, `Pipeline`, `LinearSVC`, `GridSearchCV`)
- **`[4]`** T. V. Trung — Thư viện `PyVi` (`ViTokenizer`)
- **`[5]`** D. Q. Nguyen & A. T. Nguyen (2020) — Mô hình ngôn ngữ `PhoBERT`

---

## 1. Các vị trí nên chèn trích dẫn (theo thứ tự từ đầu đến cuối báo cáo)

### Phần MỞ ĐẦU
1. **Mục `Mục tiêu đề tài` (đoạn 2):**
   - *Chỗ hiện tại:* `...trong bài báo công bố bộ dữ liệu UIT-VSMEC (Ho et al., 2020).`
   - *Sửa thành:* `...trong bài báo công bố bộ dữ liệu UIT-VSMEC (Ho et al., 2020) [1].`
2. **Mục `Đối tượng và phạm vi nghiên cứu` (đoạn 1):**
   - *Chỗ hiện tại:* `...(tải từ nguồn clapAI/UIT-VSMEC).`
   - *Sửa thành:* `...(tải từ nguồn clapAI/UIT-VSMEC) [2].`
3. **Mục `Đối tượng và phạm vi nghiên cứu` (đoạn 2):**
   - *Chỗ hiện tại:* `...tách từ bằng thư viện pyvi.` và `...của thư viện scikit-learn.`
   - *Sửa thành:* `...tách từ bằng thư viện pyvi [4].` và `...của thư viện scikit-learn [3].`

---

### CHƯƠNG 1: TỔNG QUAN ĐỀ TÀI VÀ CƠ SỞ LÝ THUYẾT
4. **Mục `1.2 Nghiên cứu liên quan và bài báo tham chiếu UIT-VSMEC` (đoạn 1 & chú thích Hình 1.1):**
   - *Chỗ hiện tại:* `...(Ho et al., 2020) tại hội nghị PACLING 2019 / Springer.`
   - *Sửa thành:* `...(Ho et al., 2020) [1] tại hội nghị PACLING 2019 / Springer.`
   - *Chỗ hiện tại (đoạn 2):* `...Bảng 8 trong bài báo của Ho et al. (2020) ghi kết quả trên tập kiểm thử (Test) như sau:`
   - *Sửa thành:* `...Bảng 8 trong bài báo của Ho et al. (2020) [1] ghi kết quả trên tập kiểm thử (Test) như sau:`
   - *Chú thích Hình 1.1:* `Hình 1.1. Kết quả thực nghiệm các mô hình chuẩn trên bộ dữ liệu UIT-VSMEC (Ho et al., 2020) [1].`
5. **Mục `1.3.1 Chuẩn hóa Unicode NFC và tách từ tiếng Việt (pyvi)` (đoạn 2):**
   - *Chỗ hiện tại:* `...văn bản được tách từ bằng ViTokenizer.tokenize của thư viện pyvi.`
   - *Sửa thành:* `...văn bản được tách từ bằng ViTokenizer.tokenize của thư viện pyvi [4].`
6. **Mục `1.3.2 Biểu diễn văn bản TF-IDF, sublinear_tf và FeatureUnion` (đoạn 3):**
   - *Chỗ hiện tại:* `...ghép song song hai không gian đặc trưng bằng sklearn.pipeline.FeatureUnion.`
   - *Sửa thành:* `...ghép song song hai không gian đặc trưng bằng sklearn.pipeline.FeatureUnion [3].`
7. **Mục `1.3.3 Thuật toán Linear SVM (LinearSVC) và Xử lý mất cân bằng lớp` (đoạn 1):**
   - *Chỗ hiện tại:* `Linear SVM (sklearn.svm.LinearSVC) tìm siêu phẳng phân tách...`
   - *Sửa thành:* `Linear SVM (sklearn.svm.LinearSVC) [3] tìm siêu phẳng phân tách...`
8. **Mục `1.3.4 Kiểm chứng chéo (StratifiedKFold, GridSearchCV) và Thang đo đánh giá` (đoạn 1):**
   - *Chỗ hiện tại:* `...được đóng gói trong sklearn.pipeline.Pipeline rồi đưa vào GridSearchCV với 5-Fold StratifiedKFold.`
   - *Sửa thành:* `...được đóng gói trong sklearn.pipeline.Pipeline rồi đưa vào GridSearchCV với 5-Fold StratifiedKFold [3].`

---

### CHƯƠNG 2: PHÂN TÍCH VÀ KHÁM PHÁ DỮ LIỆU UIT-VSMEC
9. **Mục `2.1 Nguồn dữ liệu và cấu trúc tập tin` (đoạn 1):**
   - *Chỗ hiện tại:* `Nhóm tải nó từ kho công khai clapAI/UIT-VSMEC trên Hugging Face...`
   - *Sửa thành:* `Nhóm tải nó từ kho công khai clapAI/UIT-VSMEC trên Hugging Face [2]...`
10. **Mục `2.2 Kiểm tra chất lượng dữ liệu và ghi chú khoa học` (đoạn 3):**
    - *Chỗ hiện tại:* `Khi đối chiếu số liệu với bài báo gốc của Ho et al. (2020), nhóm thấy một chênh lệch nhỏ...`
    - *Sửa thành:* `Khi đối chiếu số liệu với bài báo gốc của Ho et al. (2020) [1], nhóm thấy một chênh lệch nhỏ...`

---

### CHƯƠNG 3: THIẾT KẾ PIPELINE VÀ CÀI ĐẶT MÔ HÌNH
11. **Mục `3.2 Pipeline tiền xử lý văn bản (preprocess_text)` (đoạn 4):**
    - *Chỗ hiện tại:* `Cuối cùng, chuỗi văn bản sạch đi qua ViTokenizer.tokenize của pyvi...`
    - *Sửa thành:* `Cuối cùng, chuỗi văn bản sạch đi qua ViTokenizer.tokenize của pyvi [4]...`
12. **Mục `3.3 Trích xuất đặc trưng kép (FeatureUnion)` (đoạn 2):**
    - *Chỗ hiện tại:* `...tương tự phương pháp SVM + BoW (Word + Char n-grams) ở Mục 5.2 của bài báo gốc UIT (Ho et al., 2020), nhưng thêm kỹ thuật...`
    - *Sửa thành:* `...tương tự phương pháp SVM + BoW (Word + Char n-grams) ở Mục 5.2 của bài báo gốc UIT (Ho et al., 2020) [1], nhưng thêm kỹ thuật...`

---

### CHƯƠNG 4: THỰC NGHIỆM, ĐÁNH GIÁ KẾT QUẢ VÀ PHÂN TÍCH LỖI
13. **Mục `4.3 Đối sánh với bài báo gốc UIT (Ho et al., 2020)` (đoạn 1 & chú thích Bảng 4.2, Hình 4.2):**
    - *Chỗ hiện tại:* `...trong Bảng 8 của bài báo gốc UIT-VSMEC (Ho et al., 2020).`
    - *Sửa thành:* `...trong Bảng 8 của bài báo gốc UIT-VSMEC (Ho et al., 2020) [1].`
    - *Chú thích Bảng 4.2:* `Bảng 4.2. Đối sánh hiệu năng trên tập Test với các mô hình của Ho et al. (2020) [1]`
    - *Chú thích Hình 4.2:* `Hình 4.2. Biểu đồ đối sánh Accuracy và Weighted F1 giữa hai giao thức của Nhóm 12 với mô hình SVM Baseline và CNN của bài báo gốc UIT [1].`

---

### CHƯƠNG 5: KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN
14. **Mục `5.1 Kết luận` (đoạn 3):**
    - *Chỗ hiện tại:* `Con số này vượt SVM + BoW của tác giả UIT (56.87% Weighted F1) 4.05%, và vượt cả CNN + word2Vec (59.74%), mô hình học sâu tốt nhất trong bài báo, 1.18%.`
    - *Sửa thành:* `Con số này vượt SVM + BoW của tác giả UIT [1] (56.87% Weighted F1) 4.05%, và vượt cả CNN + word2Vec (59.74%), mô hình học sâu tốt nhất trong bài báo, 1.18%.`
15. **Mục `5.3 Hướng phát triển` (đoạn 1):**
    - *Chỗ hiện tại:* `...các mô hình ngôn ngữ tiền huấn luyện cho tiếng Việt và văn bản mạng xã hội như PhoBERT hoặc ViSoBERT.`
    - *Sửa thành:* `...các mô hình ngôn ngữ tiền huấn luyện cho tiếng Việt và văn bản mạng xã hội như PhoBERT [5] hoặc ViSoBERT.`

---

## 2. Lưu ý vài lỗi nhỏ phát hiện khi đọc lướt `BaoCaoNLP.docx` (nên sửa luôn cho sạch)

1. **Dán lặp 2 đoạn ở Chương 3:**
   - Đoạn ngay dưới `Hình 3.1` bị lặp lại y hệt đoạn đầu của mục `3.1`.
   - Đoạn ngay dưới `Hình 3.2` bị lặp lại y hệt đoạn 3 của mục `3.2`.
2. **Mất 2 công thức toán ở Mục `1.3.4`:**
   - Hai chỗ *"Macro F1-Score là trung bình cộng đơn giản của F1 trên cả 7 nhãn: ."* và *"Weighted F1-Score là trung bình có trọng số theo số mẫu thực tế Nⱼ của từng nhãn: ."* đang bị trống sau dấu hai chấm vì khi copy từ Markdown sang Word phần công thức LaTeX không tự chuyển. Bạn chèn lại công thức Word Equation (hoặc gõ `Macro F1 = (1/7) * Σ F1_j` và `Weighted F1 = Σ (N_j / N) * F1_j`) vào sau dấu `:`.
3. **Cập nhật lại Mục lục tự động:**
   - Mục lục ở đầu file hiện vẫn đang giữ các mục của bài mẫu cũ (*Kiểm thử, Postman, POS...*). Khi chỉnh xong hết nội dung, bạn chuột phải vào Mục lục trong Word $\rightarrow$ **Update Field** $\rightarrow$ **Update entire table** để Word tự kéo lại toàn bộ Chương 1–5 mới nhé.
4. **Đánh số `[1]`–`[5]` ở cuối trang Tài liệu tham khảo:**
   - Hiện tại các đoạn cuối trang Tài liệu tham khảo đang dùng style `[List Paragraph]` (Word tự đánh số hoặc bullet). Bạn nhớ kiểm tra lại khi in/xuất PDF xem nó đã hiện đúng dạng `[1]`, `[2]`, `[3]`, `[4]`, `[5]` chưa nhé.
