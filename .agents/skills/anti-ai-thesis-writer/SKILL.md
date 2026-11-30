---
name: anti-ai-thesis-writer
description: >-
  Viết và biên tập báo cáo đồ án kỹ thuật, báo cáo kiểm thử phần mềm bằng tiếng Việt tự nhiên,
  bám sát source code và số liệu thực tế trong dự án, loại bỏ hoàn toàn văn mẫu AI.
  Kích hoạt khi người dùng yêu cầu viết, soạn thảo, chỉnh sửa hoặc rà soát các chương báo cáo đồ án.
---

# Quy trình viết và khử dấu vết AI cho báo cáo kỹ thuật

Khi được yêu cầu viết hoặc sửa báo cáo đồ án từ codebase hiện tại, tuân thủ nghiêm ngặt 3 bước sau:

## Bước 1: Trích xuất sự thật từ Codebase (Chống viết chung chung)

- Đọc trực tiếp cấu trúc thư mục, schema database, API endpoints, kết quả test thực tế và các file xử lý logic chính trước khi viết.
- Mọi mô tả kiến trúc hoặc luồng xử lý phải dẫn chứng bằng tên bảng, tên class, tên hàm, thư viện hoặc thông số cấu hình thực tế có trong dự án. Tuyệt đối không viết lý thuyết suông kiểu sách giáo khoa.
- Tự động sinh sơ đồ kiến trúc, luồng dữ liệu hoặc sequence bằng cú pháp Mermaid chuẩn xác dựa trên luồng gọi hàm thật trong code (khi người dùng cần sơ đồ).

## Bước 2: Quy tắc văn phong tiếng Việt tự nhiên (Anti-AI Rules)

1. **Cấm tuyệt đối các cụm từ sáo rỗng đặc trưng của AI:** Không dùng *"trong bối cảnh hiện nay"*, *"đóng vai trò then chốt"*, *"không thể phủ nhận"*, *"tối ưu hóa trải nghiệm người dùng"*, *"giải pháp toàn diện"*, *"một cách hiệu quả"*, *"nhằm mục đích"*, *"từ đó giúp"*.
2. **Thay đổi nhịp độ câu (Burstiness):** Xen kẽ câu ngắn (8–12 từ) khẳng định trực diện với câu giải thích kỹ thuật dài hơn. Không viết 3 câu liên tiếp có cùng cấu trúc ngữ pháp.
3. **Hạn chế lạm dụng gạch đầu dòng:** Chỉ dùng danh sách khi liệt kê thông số, yêu cầu chức năng hoặc các bước tuần tự. Các phần phân tích, đánh giá và giải thích luồng hoạt động phải viết thành đoạn văn xuôi liên kết mạch lạc.
4. **Giữ nguyên thuật ngữ chuyên ngành:** Giữ nguyên tiếng Anh cho các thuật ngữ kỹ thuật phổ biến (ví dụ: *middleware, token, schema, endpoint, query, cache, commit*), không dịch gượng ép sang tiếng Việt.
5. **Giọng văn khách quan, kỹ thuật:** Viết theo góc nhìn của người trực tiếp xây dựng hệ thống; nêu rõ cả hạn chế kỹ thuật hoặc đánh đổi (trade-off) thay vì chỉ khen ngợi hệ thống.

## Bước 3: Tự kiểm tra (Self-Critique Pass)

Sau khi viết xong bản nháp, tự rà soát lại toàn bộ văn bản một lượt:

- Gạch bỏ mọi câu mở đầu mang tính dẫn dắt thừa thãi ở đầu mỗi mục.
- Thay thế các tính từ cảm tính (*"mạnh mẽ"*, *"vượt trội"*, *"linh hoạt"*, *"liền mạch"*) bằng cơ chế hoạt động hoặc con số cụ thể.
