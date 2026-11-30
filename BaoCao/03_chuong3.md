# CHƯƠNG 3: THIẾT KẾ PIPELINE VÀ CÀI ĐẶT MÔ HÌNH

*(Gợi ý: Chương này được viết theo dạng đoạn văn xuôi liền mạch, không dùng gạch đầu dòng để bạn copy thẳng vào Word. Các khung **`[CHÈN ẢNH ...]`** đánh dấu vị trí chèn sơ đồ hoặc ảnh chụp từ Colab.)*

---

## 3.1. Kiến trúc tổng thể Pipeline 5 bước

Hệ thống phân loại cảm xúc UIT-VSMEC của nhóm được tổ chức thành một quy trình khép kín gồm năm giai đoạn liên tiếp, cài đặt đồng nhất trong `UIT_VSMEC_Nhom12.ipynb` và `run_pipeline.py`. Ở giai đoạn đầu, dữ liệu từ ba tập tin `train.csv`, `val.csv` và `test.csv` được nạp vào để kiểm tra giá trị thiếu, thống kê trùng lặp và xác nhận tỷ lệ phân tầng 80-10-10 trên cả 7 nhãn cảm xúc. Giai đoạn thứ hai đưa toàn bộ văn bản thô qua hàm tiền xử lý `preprocess_text` nhằm chuẩn hóa bảng mã, bảo tồn biểu tượng cảm xúc, giữ lại dấu câu biểu cảm, rút gọn ký tự kéo dài, chuẩn hóa teencode và tách từ tiếng Việt.

Từ văn bản đã làm sạch, giai đoạn thứ ba sử dụng khối `FeatureUnion` để trích xuất đồng thời hai không gian đặc trưng TF-IDF ở mức từ (*word n-gram*) và mức ký tự trong từ (*character n-gram*). Ở giai đoạn thứ tư, khối trích xuất đặc trưng và bộ phân loại `LinearSVC` có bật cân bằng trọng số lớp được đóng gói chung vào một `Pipeline` của thư viện `scikit-learn`, sau đó đưa vào `GridSearchCV` với 5-Fold `StratifiedKFold` để dò tìm giá trị điều chuẩn `C` tối ưu theo `f1_macro`. Cuối cùng, giai đoạn thứ năm thực hiện đánh giá mô hình trên hai giao thức độc lập (*Train-Only* và *Train + Val*), đối sánh với bài báo gốc UIT, thực hiện nghiên cứu bóc tách thành phần (*Ablation Study*), vẽ ma trận nhầm lẫn và xuất tập dự đoán `predictions.csv`.

> **[CHÈN ẢNH 3.1]**
> - **Nội dung ảnh:** Ảnh chụp sơ đồ Pipeline 5 bước từ file `pipeline.pdf` (hoặc ảnh sơ đồ xuất từ mã Mermaid `pipeline.txt`).
> - **Chú thích gợi ý dưới ảnh:** *Hình 3.1: Sơ đồ kiến trúc tổng thể Pipeline 5 bước nhận diện cảm xúc tiếng Việt trên UIT-VSMEC.*

---

## 3.2. Pipeline Tiền xử lý văn bản chuyên sâu (`preprocess_text`)

Hàm `preprocess_text` thực thi tuần tự 11 bước biến đổi chuỗi nhằm giữ lại tối đa tín hiệu cảm xúc của bình luận mạng xã hội nhưng vẫn giữ tính khách quan cho từ vựng đầu vào. Trước tiên, toàn bộ văn bản được chuẩn hóa về dạng dựng sẵn NFC thông qua `unicodedata.normalize('NFC', text)` để khắc phục lỗi phân mảnh dấu thanh tổ hợp, đồng thời loại bỏ các đường dẫn URL (`http\S+|www\.\S+`) vốn không mang giá trị phân loại cảm xúc. Ngay sau đó, hệ thống dùng biểu thức chính quy để ánh xạ các emoticon phổ biến (`:)`, `:D`, `^^`, `:(`, `T_T`, `:O`, `<3`...) và các emoji Unicode (`😭`, `😂`, `😡`, `🤢`, `😱`, `🤯`...) thành các token ngữ nghĩa riêng biệt như `icon_vui`, `icon_buon`, `icon_ngac_nhien`, `icon_yeu`, `emoji_buon`, `emoji_vui`, `emoji_tuc_gian`, `emoji_kinh_tom`, `emoji_so_hai` và `emoji_ngac_nhien`.

Một điểm thiết kế quan trọng trong `preprocess_text` là xử lý các chuỗi biểu đạt tiếng cười và tiếng khóc đặc thù **trước** khi chạy bước rút gọn ký tự lặp. Cụ thể, các cụm `k{3,}` / `kkk+`, `(ha){2,}`, `(hi){2,}`, `(he){2,}`, `h{3,}` được ánh xạ trước thành `icon_vui` hoặc `emoji_vui`, còn `(hu){2,}` và `huhu` được chuyển thành `emoji_buon`. Thứ tự này giải quyết triệt để lỗi logic thường gặp: nếu rút gọn ký tự lặp trước, chuỗi tiếng cười `kkk` sẽ bị nén thành `k`, rồi bước tra từ điển teencode ngay sau đó sẽ biến `k` thành `không`, làm đảo ngược hoàn toàn một câu mang nhãn *Enjoyment* sang nghĩa phủ định.

Tiếp theo, hai loại dấu câu giàu sắc thái cảm xúc là dấu chấm than (`!+`) và dấu chấm hỏi (`\?+`) được chuyển thành `token_than` và `token_hoi` để mô hình giữ được tín hiệu ngữ khí đặc trưng cho hai nhãn thiểu số khó nhất là *Surprise* và *Anger*. Toàn bộ dấu câu và ký tự đặc biệt còn lại khớp mẫu `[^\w\s_]` được thay thế bằng khoảng trắng **trước** khi chuyển chữ thường, rút gọn ký tự kéo dài (`([a-zA-Zà-ỹÀ-Ỹ])\1{2,}` $\rightarrow$ `\1`) và tra từ điển `TEENCODE_DICT`. Nhờ tách dấu câu trước khi tách từ theo khoảng trắng (`text.split()`), các từ viết tắt dính liền dấu câu như `"ko,"` hay `"dc."` được tách thành `"ko "` và `"dc "` để khớp đúng với từ điển chuẩn hóa.

Trong bảng từ điển `TEENCODE_DICT`, nhóm áp dụng nguyên tắc chuẩn hóa chính tả khách quan: chỉ đưa các từ viết tắt hoặc biến thể mạng xã hội về đúng từ gốc tiếng Việt (`ko` $\rightarrow$ `không`, `dc` $\rightarrow$ `được`, `wa` $\rightarrow$ `quá`, `bik` $\rightarrow$ `biết`, `vl` $\rightarrow$ `vãi`...), tuyệt đối không tự ý gán nhãn cảm xúc chủ quan vào từ thay thế và loại bỏ các chữ cái đơn lẻ như `m, t, b` để tránh thay nhầm các cụm thông thường. Cuối cùng, chuỗi văn bản sạch được đưa qua hàm `ViTokenizer.tokenize` của thư viện `pyvi` để nối các âm tiết thành từ ghép tiếng Việt hoàn chỉnh như `nháy_mắt`, `không_thể`, `quá_đáng`. Bảng 3.1 minh họa kết quả biến đổi thực tế trên bốn mẫu kiểm thử được cài đặt trực tiếp trong notebook.

**Bảng 3.1: Kết quả kiểm thử hàm `preprocess_text` trên các trường hợp đặc thù mạng xã hội**

| Câu gốc đầu vào | Kết quả sau `preprocess_text` | Vấn đề được xử lý |
| :--- | :--- | :--- |
| `Nháy mắt thôi cũng đáng yêu, kkk` | `nháy_mắt thôi cũng đáng yêu icon_vui` | Bắt `kkk` thành `icon_vui`, không bị đổi nhầm thành `không` |
| `Phim này vui vl, xem sướng ghê!` | `phim này vui vãi xem sướng ghê_token_than` | Chuẩn hóa `vl` $\rightarrow$ `vãi` khách quan, giữ tín hiệu `!` |
| `Hôm nay ko, mai cũng ko. Đi dc ko?` | `hôm_nay không mai cũng không đi được không token_hoi` | Tách dấu phẩy/chấm trước khi tra từ điển `ko,`, `dc.` |
| `Thật không thể tin nổi??? Quá đáng!!!` | `thật không_thể tin nổi token_hoi quá_đáng token_than` | Bảo tồn cường độ dấu hỏi và dấu chấm than |

> **[CHÈN ẢNH 3.2]**
> - **Nội dung ảnh:** Ảnh chụp kết quả chạy Cell 11 kiểm thử 4 test case của `preprocess_text` trên Google Colab.
> - **Chú thích gợi ý dưới ảnh:** *Hình 3.2: Kết quả chạy kiểm thử pipeline tiền xử lý văn bản mới trên 4 mẫu câu đặc thù.*

---

## 3.3. Kiến trúc Trích xuất Đặc trưng Kép (`FeatureUnion`)

Thay vì chỉ biểu diễn văn bản bằng một ma trận túi từ đơn lẻ, hệ thống sử dụng `sklearn.pipeline.FeatureUnion` để ghép nối song song hai nhánh `TfidfVectorizer`. Nhánh thứ nhất (`'word'`) hoạt động ở cấp độ từ với `ngram_range=(1, 2)`, `sublinear_tf=True`, `min_df=2`, `max_df=0.9` và `lowercase=True`. Cấu hình này cho phép mô hình nắm bắt cả từ đơn lẫn các cụm hai từ liền kề mang tính đảo chiều hoặc nhấn mạnh cảm xúc như `không_thích`, `quá_buồn`, đồng thời loại bỏ các từ quá hiếm chỉ xuất hiện 1 lần (`min_df=2`) và các từ xuất hiện ở trên 90% số câu (`max_df=0.9`).

Nhánh thứ hai (`'char'`) hoạt động ở cấp độ ký tự bên trong ranh giới từ với `analyzer='char_wb'`, `ngram_range=(2, 5)`, `sublinear_tf=True` và `min_df=2`. Cơ chế `char_wb` cắt từng từ thành các chuỗi con liên tiếp dài từ 2 đến 5 ký tự có đệm khoảng trắng hai đầu từ, giúp mô hình nhận diện được các biến thể gõ sai chính tả hoặc teencode chưa nằm trong `TEENCODE_DICT`. Hướng kết hợp cả đặc trưng mức từ và mức ký tự này tương đồng với phương pháp `SVM + BoW (Word + Char n-grams)` trong Mục 5.2 của bài báo gốc UIT (Ho et al., 2020), nhưng được bổ sung kỹ thuật nén tần số logarit `sublinear_tf=True` trên cả hai nhánh.

---

## 3.4. Đóng gói `Pipeline` chống Data Leakage và Tinh chỉnh siêu tham số `C`

Toàn bộ khối `FeatureUnion` và bộ phân loại `LinearSVC(random_state=42, max_iter=5000, class_weight='balanced')` được đặt nối tiếp trong một đối tượng `sklearn.pipeline.Pipeline`. Việc đóng gói này giải quyết triệt để nguy cơ rò rỉ dữ liệu (*Data Leakage*) trong quá trình kiểm chứng chéo: ở mỗi lượt chia của `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, từ điển và trọng số IDF của `FeatureUnion` chỉ được học (`fit_transform`) trên 4 fold huấn luyện, còn fold kiểm định chỉ thực hiện phép biến đổi (`transform`) dựa trên không gian đặc trưng đã học.

Quá trình dò tìm siêu tham số điều chuẩn `svm__C` được thực hiện qua `GridSearchCV` trên dải giá trị `[0.05, 0.1, 0.2, 0.3, 0.5, 1.0]` với hàm chấm điểm `scoring='f1_macro'` và `n_jobs=-1`. Việc tối ưu theo `f1_macro` kết hợp với `class_weight='balanced'` trong `LinearSVC` bảo đảm giá trị `C` được chọn không thiên vị cho các nhãn nhiều mẫu như *Enjoyment* hay *Disgust*, mà giữ cân bằng hiệu năng trên cả những nhãn ít mẫu như *Surprise*, *Fear* và *Anger*.

---

## 3.5. Hai giao thức huấn luyện và đánh giá minh bạch

Để bảo đảm tính sòng phẳng học thuật khi đối chiếu với công bố của Ho et al. (2020) và đồng thời khai thác tối đa dữ liệu có nhãn cho mô hình cuối, nhóm tách bạch kết quả thực nghiệm thành hai giao thức rõ ràng. Trong **Giao thức 1 (Train-Only)**, mô hình tốt nhất `grid.best_estimator_` chỉ được huấn luyện trên đúng **5,548 mẫu** của tập Train gốc, sau đó đánh giá độc lập trên tập Validation (686 mẫu) và tập Test (693 mẫu). Con số thu được từ giao thức này dùng làm chuẩn so sánh trực tiếp 1-1 với các mô hình `SVM + BoW` và `CNN + word2Vec` trong bài báo gốc.

Trong **Giao thức 2 (Train + Val)**, sau khi siêu tham số tối ưu `C = 0.3` đã được khóa cố định một cách độc lập qua 5-Fold Cross-Validation trên tập Train, nhóm nhân bản cấu hình pipeline bằng `sklearn.base.clone(best_model_train_only)` và huấn luyện lại trên tập hợp nhất gồm `Train + Val` (**6,234 mẫu**, tăng thêm 12.36% lượng dữ liệu có nhãn) trước khi đánh giá trên tập Test (693 mẫu). Tập Test vẫn được giữ cách ly hoàn toàn cho tới bước dự đoán cuối cùng, nên việc tận dụng thêm tập Validation giúp mô hình mở rộng vốn từ vựng cho các nhãn thiểu số mà không làm sai lệch tính độc lập của phép kiểm thử.
