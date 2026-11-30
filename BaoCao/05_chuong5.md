# CHƯƠNG 5: KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

*(Gợi ý: Chương này được viết theo dạng văn xuôi liền mạch để bạn copy thẳng vào cuối báo cáo Word, kèm sẵn mục Tài liệu tham khảo chuẩn ở cuối.)*

---

## 5.1. Kết luận

Qua quá trình nghiên cứu và thực nghiệm trên bộ ngữ liệu bình luận mạng xã hội tiếng Việt UIT-VSMEC (6,927 mẫu, chia theo tỷ lệ phân tầng 80-10-10 gồm 5,548 mẫu Train, 686 mẫu Validation và 693 mẫu Test), nhóm 12 đã xây dựng hoàn chỉnh hệ thống nhận diện 7 trạng thái cảm xúc dựa trên kiến trúc **TF-IDF (`FeatureUnion`) kết hợp `LinearSVC`**. Toàn bộ quy trình xử lý từ bước kiểm tra chất lượng dữ liệu, tiền xử lý văn bản, trích xuất đặc trưng, tinh chỉnh siêu tham số `C` qua 5-Fold `StratifiedKFold` cho đến xuất kết quả dự đoán đều được đóng gói nhất quán trong `UIT_VSMEC_Nhom12.ipynb` và `run_pipeline.py`, đồng thời tóm lược trực quan trên một trang A4 qua `pipeline.pdf`.

Kết quả thực nghiệm chứng minh hiệu quả rõ rệt của việc đầu tư vào khâu tiền xử lý đặc thù tiếng Việt mạng xã hội và kết hợp đặc trưng kép. Cụ thể, hàm `preprocess_text` đã giải quyết được các vấn đề dễ gây sai lệch ngữ nghĩa như tách dấu thanh Unicode (chuẩn hóa NFC), bắt chuỗi tiếng cười `kkk` trước khi rút gọn ký tự lặp để tránh biến đổi nhầm thành `không`, bảo tồn dấu câu biểu cảm (`token_than`, `token_hoi`), tách dấu câu trước khi tra từ điển chuẩn hóa teencode khách quan và giữ lại các token emoji/emoticon. Khi đặt `FeatureUnion` (`word (1, 2)` kết hợp `char_wb (2, 5)`, `sublinear_tf=True`) cùng `LinearSVC(class_weight='balanced')` vào `sklearn.pipeline.Pipeline`, quá trình `GridSearchCV` tìm ra giá trị tối ưu `C = 0.30` (đạt 53.91% Mean Macro F1 trên 5-Fold CV) mà không xảy ra rò rỉ dữ liệu.

Trên tập Test độc lập gồm 693 mẫu, mô hình chuẩn huấn luyện chỉ trên 5,548 mẫu Train (**Giao thức 1**) đạt **60.89%** Accuracy, **57.75%** Macro F1 và **60.92%** Weighted F1, vượt mô hình `SVM + BoW` của tác giả UIT (56.87% Weighted F1) **+4.05%** và vượt cả mô hình học sâu tốt nhất bài báo là `CNN + word2Vec` (59.74%) **+1.18%**. Khi huấn luyện lại trên tập mở rộng `Train + Val` (6,234 mẫu, **Giao thức 2**), hiệu năng tiếp tục tăng lên **61.04%** Accuracy, **58.24%** Macro F1 và **61.16%** Weighted F1, trong khi toàn bộ thời gian huấn luyện chỉ gói gọn dưới 2 giây trên CPU. Nhóm cũng đã hoàn thành đầy đủ các sản phẩm bàn giao gồm `predictions.csv` (693 dòng dự đoán), `c_comparison_results.csv`, `confusion_matrix.png`, `pipeline.pdf` và mã nguồn hoàn chỉnh.

---

## 5.2. Hạn chế kỹ thuật hiện tại

Bên cạnh những kết quả khả quan về tốc độ và độ chính xác tổng thể, mô hình hiện tại vẫn tồn tại ba hạn chế kỹ thuật rõ rệt xuất phát từ bản chất của phương pháp biểu diễn túi từ tuyến tính. Thứ nhất, TF-IDF với `ngram_range=(1, 2)` chỉ quan sát được từ đơn và cụm hai từ liền kề nên chưa nắm bắt được quan hệ phụ thuộc ngữ nghĩa ở khoảng cách xa hoặc cấu trúc câu phức tạp. Với những bình luận mang tính mỉa mai, châm biếm hoặc ẩn dụ (như ví dụ `id=0` trong `predictions.csv` mang nhãn *Sadness* nhưng dùng cụm *"nhìn vui thật"*), bộ phân loại tuyến tính gần như chắc chắn dự đoán sai theo nghĩa đen của từ khóa.

Thứ hai, hiệu năng trên nhãn *Anger* còn khá thấp (**35.29%** F1 trên tập Test), trong đó 15 trên 40 mẫu *Anger* bị phân loại nhầm sang *Disgust* và 14 mẫu *Disgust* cũng bị đẩy ngược lại sang *Anger*. Nguyên nhân một phần do tập Train chỉ có 391 mẫu *Anger* (7.05%), phần khác vì hai trạng thái cảm xúc này chia sẻ nhiều từ ngữ chỉ trích gay gắt và đôi khi dùng chung emoji tức giận trong bình luận Facebook. Thứ ba, quy mô từ điển `TEENCODE_DICT` hiện tại được xây dựng thủ công theo các mẫu phổ biến nên vẫn có thể bỏ sót các từ lóng mới phát sinh theo xu hướng mạng xã hội, đòi hỏi phải dựa vào nhánh `char_wb` để bù đắp phần nào.

---

## 5.3. Hướng phát triển

Để khắc phục các giới hạn của mô hình tuyến tính và tiếp tục nâng cao điểm Macro F1, hướng phát triển tự nhiên tiếp theo là chuyển sang tinh chỉnh (*fine-tuning*) các mô hình ngôn ngữ tiền huấn luyện chuyên biệt cho tiếng Việt và văn bản mạng xã hội như **PhoBERT** hoặc **ViSoBERT**. Cơ chế tự chú ý (*self-attention*) nhiều tầng của kiến trúc Transformer cho phép biểu diễn ngữ nghĩa phụ thuộc ngữ cảnh toàn câu, từ đó xử lý tốt hơn các câu châm biếm, phủ định lồng ghép cũng như tách bạch ranh giới tinh tế giữa *Anger*, *Disgust* và *Other*.

Song song với việc nâng cấp kiến trúc mô hình, nhóm có thể áp dụng các kỹ thuật xử lý mất cân bằng dữ liệu ở mức sâu hơn như hàm mất mát *Focal Loss* hoặc tăng cường dữ liệu có kiểm soát (*Data Augmentation*) cho ba nhãn thiểu số là *Surprise* (242 mẫu Train), *Fear* (318 mẫu) và *Anger* (391 mẫu). Ngoài ra, với ưu thế kích thước nhỏ gọn và tốc độ suy luận tức thời trên CPU, mô hình `Pipeline` (`FeatureUnion` + `LinearSVC`) hiện tại hoàn toàn có thể giữ lại làm bộ phân loại nhẹ tầng đầu hoặc kết hợp (*ensemble*) cùng mô hình học sâu khi triển khai thực tế thành dịch vụ Web API.

---

## TÀI LIỆU THAM KHẢO

[1] V. A. Ho, D. H.-C. Nguyen, D. H. Nguyen, L. T.-V. Pham, D.-V. Nguyen, K. V. Nguyen, and N. L.-T. Nguyen, "Emotion Recognition for Vietnamese Social Media Text," PACLING 2019 / Springer, [Online]. Available: https://arxiv.org/abs/1911.09339. [Accessed 30 11 2026].

[2] "clapAI/UIT-VSMEC (Vietnamese Social Media Emotion Corpus)," Hugging Face, [Online]. Available: https://huggingface.co/datasets/clapAI/UIT-VSMEC. [Accessed 30 11 2026].

[3] F. Pedregosa, G. Varoquaux, A. Gramfort, V. Michel, B. Thirion, O. Grisel, et al., "Scikit-learn: Machine Learning in Python (TfidfVectorizer, FeatureUnion, Pipeline, LinearSVC, GridSearchCV)," [Online]. Available: https://scikit-learn.org/stable/. [Accessed 30 11 2026].

[4] T. V. Trung, "PyVi — Python Vietnamese Toolkit (ViTokenizer)," GitHub, [Online]. Available: https://github.com/trungtv/pyvi. [Accessed 30 11 2026].

[5] D. Q. Nguyen and A. T. Nguyen, "PhoBERT: Pre-trained language models for Vietnamese," Findings of EMNLP 2020, [Online]. Available: https://github.com/VinAIResearch/PhoBERT. [Accessed 30 11 2026].
