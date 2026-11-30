# CHƯƠNG 1: TỔNG QUAN ĐỀ TÀI VÀ CƠ SỞ LÝ THUYẾT

*(Gợi ý: Copy từng mục dán vào Word. Các khung **`[CHÈN ẢNH ...]`** là vị trí cần chèn hình minh họa kèm tên chú thích gợi ý bên dưới.)*

---

## 1.1. Bài toán Nhận diện cảm xúc văn bản mạng xã hội tiếng Việt

Nhận diện cảm xúc văn bản (*Emotion Recognition in Text*) phân loại một đoạn văn bản đầu vào vào tập các trạng thái cảm xúc rời rạc. Khác với bài toán phân tích quan điểm (*Sentiment Analysis*) vốn chỉ chia thành 2 hoặc 3 cực (*Tích cực, Tiêu cực, Trung tính*), nhận diện cảm xúc trên bộ dữ liệu UIT-VSMEC phân tách chi tiết thành **7 lớp**: *Enjoyment* (Thích thú), *Disgust* (Ghét bỏ/Kinh tởm), *Other* (Khác/Trung tính), *Sadness* (Buồn bã), *Anger* (Tức giận), *Fear* (Sợ hãi) và *Surprise* (Bất ngờ). Ranh giới giữa các cảm xúc tiêu cực như *Anger* và *Disgust* thường giao thoa ngay cả với người đọc, nên độ khó phân loại cao hơn đáng kể so với bài toán nhị phân.

Dữ liệu bình luận Facebook tiếng Việt còn mang nhiều đặc thù gây nhiễu cho các bộ phân tích ngôn ngữ truyền thống:

- **Biến thể chính tả và từ viết tắt (Teencode):** Người dùng thay thế từ chuẩn bằng dạng rút gọn như `ko`, `k`, `hok` (*không*), `dc`, `đc` (*được*), `cx` (*cũng*) hoặc gõ kéo dài ký tự để nhấn mạnh ngữ khí (`quáaaaa`, `đẹpppp`).
- **Trùng lặp ký tự nhập nhằng ngữ nghĩa:** Chuỗi `kkk` biểu thị tiếng cười (*Enjoyment*), nhưng nếu rút gọn ký tự lặp đơn thuần thành `k` rồi tra từ điển viết tắt, hệ thống sẽ biến đổi nhầm thành từ phủ định *không*.
- **Tín hiệu phi từ vựng:** Phần lớn sắc thái cảm xúc nằm ở emoticon (`:))`, `:(`, `T_T`), emoji (`😭`, `😡`, `😂`) và chuỗi dấu câu (`!!!`, `???`). Các biểu thức chính quy lọc ký tự đặc biệt thông thường sẽ xóa sạch nhóm tín hiệu này.
- **Sai khác bảng mã Unicode và ranh giới từ:** Văn bản mạng xã hội thường lẫn giữa Unicode dựng sẵn (NFC) và tổ hợp (NFD), khiến cùng một từ `thích` có thể bị tách dấu thanh rời rạc. Ngoài ra, tiếng Việt là ngôn ngữ đơn lập nên khoảng trắng chỉ ngăn cách âm tiết chứ không ngăn cách từ ghép (`nước mắt` mang nghĩa khác với `nước` và `mắt` đứng riêng).

---

## 1.2. Nghiên cứu liên quan và Bài báo tham chiếu UIT-VSMEC

Bộ ngữ liệu chuẩn cho đề tài là **UIT-VSMEC** (*Vietnamese Social Media Emotion Corpus*), được xây dựng và công bố bởi nhóm nghiên cứu Trường Đại học Công nghệ Thông tin – ĐHQG TP.HCM (Ho et al., 2020) tại hội nghị PACLING 2019 / Springer. Nhóm tác giả thu thập các bình luận công khai trên Facebook, tiến hành gán nhãn thủ công theo quy trình kiểm soát độ đồng thuận giữa các người gán nhãn và thực nghiệm đánh giá nhiều mô hình học máy lẫn học sâu.

Trên tập dữ liệu gốc (gồm cả nhãn *Other*), **Bảng 8** trong bài báo của Ho et al. (2020) ghi nhận kết quả đối chứng trên tập kiểm thử (Test) như sau:

| Mô hình (Ho et al., 2020) | Biểu diễn đặc trưng | Accuracy (%) | Weighted F1-Score (%) |
| :--- | :--- | :---: | :---: |
| Random Forest | Bag-of-Words (BoW) | 50.64 | 40.11 |
| **SVM (Baseline chuẩn)** | **Word + Char n-grams (BoW)** | **58.00** | **56.87** |
| LSTM | word2Vec | 53.39 | 53.30 |
| LSTM | fastText | 54.25 | 53.77 |
| **CNN (Tốt nhất bài báo)** | **word2Vec** | **59.74** | **59.74** |
| CNN | fastText | 56.85 | 56.79 |

Số liệu thực nghiệm của UIT cho thấy một điểm đáng chú ý: với cỡ mẫu khoảng 5,500 câu huấn luyện và câu bình luận ngắn, mạng hồi quy **LSTM** đạt kết quả thấp hơn đáng kể so với mô hình tuyến tính **SVM**. Chỉ có kiến trúc **CNN + word2Vec** (59.74%) vượt lên trên **SVM + BoW** (56.87% Weighted F1). Kết quả này là cơ sở để nhóm 12 tập trung cải tiến khâu tiền xử lý bảo tồn tín hiệu cảm xúc và kỹ thuật trích xuất đặc trưng trên nền tảng **TF-IDF + Linear SVM**, thay vì chạy theo các kiến trúc học sâu phức tạp dễ bị quá khớp (*overfitting*) trên tập dữ liệu cỡ trung bình.

> **[CHÈN ẢNH 1.1]**
> - **Nội dung ảnh:** Ảnh chụp màn hình **Table 8: Experimental results of the UIT-VSMEC corpus** cắt từ file bài báo gốc `1911.09339v2.pdf` (hoặc ảnh chụp bạn đã có).
> - **Chú thích gợi ý dưới ảnh:** *Hình 1.1: Kết quả thực nghiệm các mô hình chuẩn trên bộ dữ liệu UIT-VSMEC (Ho et al., 2020).*

---

## 1.3. Cơ sở lý thuyết các kỹ thuật áp dụng

### 1.3.1. Chuẩn hóa Unicode NFC và Tách từ tiếng Việt (`pyvi`)

Để tránh tình trạng cùng một từ vựng bị tách thành nhiều mục từ khác nhau trong từ điển đặc trưng do khác biệt mã hóa dấu thanh, toàn bộ chuỗi đầu vào được đưa qua hàm `unicodedata.normalize('NFC', text)` của thư viện chuẩn Python. Chuẩn NFC gom ký tự gốc và dấu thanh tổ hợp về một điểm mã duy nhất.

Sau bước làm sạch và chuẩn hóa viết tắt, văn bản được tách từ bằng hàm `ViTokenizer.tokenize` thuộc thư viện `pyvi`. Hàm này sử dụng mô hình xác suất để nối các âm tiết tạo thành từ ghép có nghĩa bằng dấu gạch dưới (ví dụ: `thời buổi` $\rightarrow$ `thời_buổi`, `không thể` $\rightarrow$ `không_thể`). Nhờ vậy, bộ trích xuất đặc trưng tiếp nhận đúng đơn vị từ vựng thay vì các âm tiết rời rạc dễ gây nhập nhằng ngữ nghĩa.

### 1.3.2. Biểu diễn văn bản TF-IDF, `sublinear_tf` và `FeatureUnion`

Thuật toán học máy làm việc trên không gian vector số học thay vì chuỗi ký tự thô. Phương pháp **TF-IDF** (*Term Frequency – Inverse Document Frequency*) gán trọng số cho từng đặc trưng $t$ trong văn bản $d$ thuộc tập ngữ liệu $D$ dựa trên tích của hai thành phần:

- **Tần suất từ (TF):** Đo mức độ xuất hiện của $t$ trong văn bản $d$. Khi bật tham số `sublinear_tf=True` trong `TfidfVectorizer`, tần suất tuyến tính $\text{tf}(t, d)$ được thay bằng hàm nén logarit:

$$\text{tf}_{\text{sublinear}}(t, d) = 1 + \log(\text{tf}(t, d)) \quad (\text{với } \text{tf}(t, d) > 0)$$

Cách nén này ngăn tình trạng một từ lặp lại quá nhiều lần trong một bình luận làm sai lệch hướng của vector đặc trưng và lấn át các từ biểu cảm khác trong câu.

- **Nghịch đảo tần suất văn bản (IDF):** Giảm trọng số của các từ xuất hiện phổ biến ở hầu hết mọi bình luận (như *thì, là, mà*) và ưu tiên các từ mang tính phân biệt cao giữa 7 lớp cảm xúc:

$$\text{idf}(t, D) = \log\left(\frac{1 + |D|}{1 + \text{df}(t, D)}\right) + 1$$

Thay vì chỉ dùng một tầng từ đơn, hệ thống sử dụng `sklearn.pipeline.FeatureUnion` để ghép nối song song hai không gian đặc trưng:

1. **Word TF-IDF (`ngram_range=(1, 2)`):** Trích xuất cả từ đơn (*unigram*) và cụm 2 từ liên tiếp (*bigram*), giúp nắm bắt các cụm phủ định hoặc tăng tiến như `không_thích`, `quá_buồn`, `rất_vui`. Kết hợp `min_df=2` và `max_df=0.9` để loại bỏ các từ nhiễu chỉ xuất hiện 1 lần cũng như các từ xuất hiện quá dày đặc.
2. **Character n-gram trong ranh giới từ (`analyzer='char_wb'`, `ngram_range=(2, 5)`):** Cắt từng từ thành các chuỗi con dài 2 đến 5 ký tự (có đệm khoảng trắng ở hai đầu từ). Kỹ thuật này giúp mô hình nhận diện được hình thái gốc của các biến thể gõ sai chính tả hoặc teencode chưa có trong từ điển chuẩn hóa.

> **[CHÈN ẢNH 1.2]**
> - **Nội dung ảnh:** Sơ đồ khối minh họa kiến trúc `FeatureUnion` ghép hai nhánh `Word TF-IDF (1, 2)` và `Char_wb TF-IDF (2, 5)` trước khi đưa vào `LinearSVC` (bạn có thể vẽ nhanh bằng draw.io hoặc lấy khối Bước 3–4 từ sơ đồ pipeline).
> - **Chú thích gợi ý dưới ảnh:** *Hình 1.2: Cơ chế kết hợp đặc trưng kép Word n-gram và Character n-gram bằng FeatureUnion.*

### 1.3.3. Thuật toán Linear SVM (`LinearSVC`) và Xử lý mất cân bằng lớp

Sau bước TF-IDF kép, mỗi câu bình luận được ánh xạ vào không gian vector thưa có số chiều lớn (hàng chục nghìn chiều). Trong không gian nhiều chiều, dữ liệu văn bản thường có khả năng phân tách tuyến tính cao. Sử dụng **Linear SVM** (`sklearn.svm.LinearSVC`) cho phép tìm siêu phẳng phân tách với lề (*margin*) cực đại thông qua bài toán tối ưu lồi, rút ngắn thời gian huấn luyện xuống vài giây trên CPU và giảm nguy cơ *overfitting* so với các nhân phi tuyến như RBF.

Hàm mục tiêu của `LinearSVC` cân bằng giữa việc mở rộng lề phân tách ($\frac{1}{2}\|w\|^2$) và tổng phạt các mẫu vi phạm lề ($\xi_i$) thông qua siêu tham số điều chuẩn **`C`**:

$$\min_{w, b} \frac{1}{2}\|w\|^2 + C \sum_{i=1}^{N} \max\left(0, 1 - y_i(w^T x_i + b)\right)$$

- Khi **`C` nhỏ**, mô hình chấp nhận một số điểm nằm sai phía ranh giới để ưu tiên đường biên phẳng và rộng hơn; nếu quá nhỏ sẽ dẫn đến *underfitting*.
- Khi **`C` lớn**, mô hình phạt nặng mọi lỗi phân loại trên tập huấn luyện, dễ uốn cong ranh giới theo các điểm nhiễu và gây *overfitting*.

Với bài toán đa lớp (7 nhãn), `LinearSVC` áp dụng chiến lược *One-vs-Rest* (huấn luyện 7 bộ phân loại nhị phân, mỗi bộ tách 1 nhãn với 6 nhãn còn lại). Do UIT-VSMEC bị mất cân bằng số lượng mẫu giữa các nhãn, nhóm kích hoạt tham số `class_weight='balanced'`. Cơ chế này tự động tính trọng số phạt $w_j$ tỷ lệ nghịch với tần suất xuất hiện của lớp $j$:

$$w_j = \frac{N}{K \cdot N_j}$$

trong đó $N$ là tổng số mẫu huấn luyện, $K = 7$ là số lớp và $N_j$ là số mẫu thuộc lớp $j$. Nhờ đó, lỗi dự đoán sai trên các nhãn hiếm như *Surprise* hay *Fear* bị phạt nặng hơn, buộc siêu phẳng dịch chuyển để bảo vệ vùng nhận diện của nhóm nhãn thiểu số.

Về mặt đánh đổi (*trade-off*), `LinearSVC` trên nền TF-IDF không mô hình hóa được thứ tự từ ở khoảng cách xa quá 2 từ và không tự giải mã được các câu châm biếm trái nghĩa hoàn toàn với từ vựng bề mặt. Đổi lại, mô hình có tính ổn định cao, dễ giải thích trọng số đặc trưng và phù hợp với kích thước dữ liệu thực tế của UIT-VSMEC.

> **[CHÈN ẢNH 1.3]**
> - **Nội dung ảnh:** Hình minh họa siêu phẳng phân tách và lề (*margin*) của Linear SVM (có thể dùng hình minh họa chuẩn trong slide bài giảng NLP hoặc tài liệu scikit-learn).
> - **Chú thích gợi ý dưới ảnh:** *Hình 1.3: Minh họa siêu phẳng phân tách và khoảng lề cực đại trong thuật toán Linear SVM.*

### 1.3.4. Kiểm chứng chéo (`StratifiedKFold`, `GridSearchCV`) và Thang đo đánh giá

Để tìm giá trị `C` tối ưu mà không làm rò rỉ thông tin từ tập Validation hay Test, toàn bộ `FeatureUnion` và `LinearSVC` được đóng gói bên trong `sklearn.pipeline.Pipeline` và đưa vào `GridSearchCV` với **5-Fold `StratifiedKFold`**. Ở mỗi lượt chia 5 phần, giữ nguyên tỷ lệ phân bố 7 nhãn như tập gốc; 4 phần dùng để *fit* từ điển TF-IDF và huấn luyện SVM, phần còn lại chỉ dùng để *transform* và chấm điểm. Cách đóng gói này loại bỏ hoàn toàn hiện tượng rò rỉ dữ liệu (*Data Leakage*) trong quá trình chọn siêu tham số.

Do dữ liệu mất cân bằng nhãn, chỉ số **Accuracy** (tỷ lệ dự đoán đúng trên tổng số mẫu) không phản ánh đầy đủ chất lượng mô hình trên các nhãn ít mẫu. Vì vậy, hệ thống đánh giá đồng thời 4 chỉ số từ `sklearn.metrics`:

- **Precision, Recall và F1-Score từng lớp (Per-class F1):**

$$\text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}, \quad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

- **Macro F1-Score:** Trung bình cộng đơn giản của $F_1$ trên cả 7 nhãn ($\frac{1}{7}\sum_{j=1}^{7} F_{1,j}$). Mọi nhãn dù nhiều mẫu (*Enjoyment*) hay ít mẫu (*Surprise*) đều có trọng số ngang nhau. Đây là độ đo được chọn làm `scoring='f1_macro'` trong `GridSearchCV`.
- **Weighted F1-Score:** Trung bình có trọng số theo số lượng mẫu thực tế ($N_j$) của từng nhãn ($\sum_{j=1}^{7} \frac{N_j}{N} F_{1,j}$), dùng để đối sánh trực tiếp với Bảng 8 của bài báo gốc UIT-VSMEC.
- **Ma trận nhầm lẫn (Confusion Matrix):** Bảng đối chiếu kích thước $7 \times 7$ giữa nhãn thực tế và nhãn dự đoán, giúp xác định chính xác những cặp cảm xúc mà mô hình thường xuyên phân loại nhầm lẫn.
