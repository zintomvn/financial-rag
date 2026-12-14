# Recorded talk — scientific presentation

Recording link: **TO BE ADDED AFTER RECORDING**.

The English deck contains eight slides in this order: Introduction, Research question, Pipeline, Datasets, Results, Analysis, Conclusion, Thanks. The Vietnamese script follows the same order. Target duration: 7:20; maximum recording duration: eight minutes. Rehearse at the actual speaking pace and replace planned timestamps with the final recording timestamps.

| Presenter                    | Slides | Planned time |
| ---------------------------- | ------ | ------------ |
| Nguyễn Hoàng Đăng — 23127166 | 1–3    | 00:00–02:35  |
| Tô Minh Thắng — 23127260     | 4–5    | 02:35–04:45  |
| Lê Minh Đức — 23127351       | 6–8    | 04:45–07:20  |

## 1. Introduction · 00:00–00:35

**Nguyễn Hoàng Đăng**

Chào thầy và các bạn. Nhóm chúng em trình bày nghiên cứu về xếp hạng lại kết quả truy xuất tin tức tài chính.

Trong một hệ thống RAG, dense retrieval dùng độ tương đồng vector để tìm các đoạn văn liên quan. Một bước reranking có thể thay đổi thứ tự các kết quả này, nhưng làm tăng thời gian xử lý. Nghiên cứu của nhóm đánh giá đồng thời hai mặt: chất lượng truy xuất tài liệu và độ trễ của hệ thống triển khai. Nhóm khảo sát BGE và Qwen, mỗi phương pháp có một baseline dense retrieval trong cùng phiên đo.

## 2. Research question · 00:35–01:20

Câu hỏi nghiên cứu chính xác trên slide là:

> Does adding BGE or Qwen reranking to dense financial-news retrieval improve document-level Recall@5 and MRR@10, and how many milliseconds does it add to p95 retrieval latency?

Cụ thể, chúng em muốn biết thêm BGE hoặc Qwen reranking có cải thiện Recall ở năm kết quả đầu và MRR ở mười kết quả đầu hay không, đồng thời p95 latency tăng bao nhiêu mili giây.

Recall phản ánh tỷ lệ tài liệu đúng lấy được; MRR phản ánh vị trí của tài liệu đúng đầu tiên. Chi phí được đo từ phía client. Đây là đánh giá truy xuất tài liệu, chưa đánh giá chất lượng câu trả lời do mô hình ngôn ngữ sinh ra.

## 3. Pipeline · 01:20–02:35

Sơ đồ gồm hai giai đoạn. Giai đoạn offline chia tài liệu thành các cửa sổ dài 1.024 token, chồng lấp 200 token. Qwen3-Embedding-0.6B mã hóa các cửa sổ thành vector chuẩn hóa 1.024 chiều. Qdrant lưu vector để tìm kiếm; SQLite lưu văn bản và metadata.

Giai đoạn online bắt đầu từ câu hỏi đã thêm chỉ dẫn truy xuất. Hệ thống tạo query embedding và tìm chính xác 300 chunk có độ tương đồng cosine cao nhất. Sau đó, phép gom MaxP lấy chunk có điểm cao nhất của mỗi tài liệu và giữ 30 tài liệu ứng viên.

Từ đây có ba nhánh thay thế. E0 giữ thứ tự dense score. E1 dùng BGE chấm lại các chunk đại diện. E2 dùng Qwen chấm lại chính các chunk đó. Mỗi nhánh trả mười tài liệu đầu.

Điểm kiểm soát quan trọng là reranker không được truy xuất thêm tài liệu. Trong từng cặp baseline và treatment, mã chạy kiểm tra fingerprint để bảo đảm danh sách ứng viên giống nhau. Dữ liệu, embedding, chunking và chính sách request được giữ cố định. Vì vậy, so sánh tập trung vào thay đổi thứ tự xếp hạng, thay vì đồng thời thay cả bước tìm ứng viên.

## 4. Datasets · 02:35–03:25

**Tô Minh Thắng**

Nhóm sử dụng FinTMMBench và giới hạn phạm vi ở dữ liệu tin tức. Corpus gồm 3.143 tài liệu, sau chia cửa sổ tạo thành 12.582 chunk được lập chỉ mục.

Từ 5.676 câu hỏi ban đầu, chúng em giữ 1.574 câu có toàn bộ tài liệu tham chiếu thuộc phần tin tức và đối chiếu được với corpus. Các câu trùng nội dung được gom trước khi chia dữ liệu để tránh xuất hiện ở cả tập phát triển và kiểm thử.

Kết quả chia là 314 câu phát triển và 1.260 câu kiểm thử. Trong tập kiểm thử, nhóm chọn cố định 200 mã câu hỏi bằng quy tắc xác định. Cùng 200 câu này được dùng cho cả hai thí nghiệm và mọi lần lặp. Do đó, năm lần chạy không được hiểu là một nghìn câu hỏi độc lập.

## 5. Results · 03:25–04:45

Biểu đồ phía trên thể hiện chất lượng truy xuất. Baseline có Recall ở năm kết quả đầu khoảng 0,327. BGE đạt khoảng 0,374; Qwen đạt khoảng 0,450. So với baseline tương ứng, mức tăng là 4,708 và 12,292 điểm phần trăm.

MRR cũng tăng, từ khoảng 0,239 lên 0,289 với BGE và 0,356 với Qwen. Như vậy, kết quả cho thấy cả việc lấy thêm tài liệu đúng trong top năm và đưa tài liệu đúng đầu tiên lên vị trí cao hơn.

Bảng phía dưới ghi median và IQR của năm lần chạy. Mỗi run đo 200 câu hỏi cho mỗi nhánh. IQR là hiệu giữa phân vị 75 và 25, dùng để thể hiện mức phân tán thay vì chỉ chọn một lần chạy tốt nhất.

Biểu đồ và bảng gộp thành ba phương pháp: Baseline, BGE và Qwen. Hai phiên có kết quả chất lượng baseline giống nhau nên dùng chung một hàng. Độ trễ baseline giữa hai phiên khác nhau; vì vậy bảng trình bày chi phí p95 tăng thêm so với baseline của từng phiên, không gộp thành một giá trị p95 tuyệt đối.

Đổi lại, p95 latency tăng đáng kể. Median của chênh lệch p95 là khoảng 10.292 mili giây với BGE và 3.367 mili giây với Qwen. Chênh lệch được tính giữa treatment và baseline trong từng run, rồi mới tổng hợp median và IQR. Vì vậy, không nên thay phép tính đó bằng cách trừ hai median độc lập.

Các kết quả trong bảng có thể tính lại bằng lệnh `python reproduce.py` từ raw response và log đã lưu. Replay xác minh kết quả cũ, không đo lại độ trễ của server tại thời điểm quay video.

## 6. Analysis · 04:45–05:50

**Lê Minh Đức**

Biểu đồ tradeoff đặt chi phí p95 tăng thêm trên trục ngang và mức cải thiện Recall trên trục dọc. Vị trí cao hơn và về bên trái biểu thị đánh đổi thuận lợi hơn. Các đoạn ngang thể hiện IQR của chi phí p95 qua năm run.

Trong hai triển khai đã đo, Qwen vừa cho mức cải thiện Recall lớn hơn, vừa có chi phí p95 tăng thêm nhỏ hơn BGE. Đây là căn cứ để ưu tiên Qwen cho một thử nghiệm triển khai tiếp theo trên workload này.

Tuy nhiên, hai model không chạy trong một phiên đồng thời. BGE đi qua ba giai đoạn host, còn Qwen qua một giai đoạn. Thời gian đo gồm embedding, tìm kiếm, lấy metadata, reranking và cả truyền mạng; không phải chỉ thời gian tính toán GPU. Vì thế, biểu đồ không chứng minh kiến trúc Qwen vốn nhanh hơn BGE trong mọi điều kiện.

Mỗi thí nghiệm có năm run, concurrency bằng một và warmup bằng 20 câu phát triển cho mỗi nhánh. Kiểm soát này hỗ trợ so sánh trong từng cặp, nhưng không loại bỏ hoàn toàn biến động của môi trường triển khai.

## 7. Conclusion · 05:50–07:05

Kết luận trong phạm vi nghiên cứu là Qwen reranking có đánh đổi quan sát được tốt nhất giữa ba phương pháp: Recall tăng 12,292 điểm phần trăm, MRR tăng khoảng 0,118, với chi phí p95 tăng thêm khoảng 3,367 giây so với baseline cùng phiên.

Nếu ưu tiên chất lượng truy xuất và chấp nhận thêm vài giây chờ, Qwen là phương án nên thử tiếp. Nếu ưu tiên độ trễ, dense retrieval vẫn phù hợp hơn trong các cấu hình đã đo, vì không có thêm bước reranking. Với yêu cầu phản hồi dưới một giây, cấu hình Qwen ở đây chưa đáp ứng được.

Kết luận có bốn giới hạn chính. Thứ nhất, mẫu chỉ gồm 200 câu hỏi tin tức cố định. Thứ hai, đường truyền, tải nền và các lần khởi động lại host có thể làm thay đổi latency. Thứ ba, reranker không thể lấy lại tài liệu nằm ngoài 30 ứng viên; dùng một chunk đại diện còn có thể bỏ lỡ bằng chứng ở phần khác. Thứ tư, nhóm chưa đo độ đúng của câu trả lời sinh ra.

Do đó, kết quả là bằng chứng cho workload và môi trường đã khảo sát. Khi đổi GPU, số lượng ứng viên hoặc cách kết nối, cần chạy một phiên đo mới với baseline riêng trước khi quyết định triển khai.

## 8. Thanks · 07:05–07:20

Nhóm xin cảm ơn thầy và các bạn. Repository có mã nguồn, dữ liệu kết quả thô, hướng dẫn pipeline và lệnh tái lập. Nhóm sẵn sàng trao đổi về phương pháp đo, giới hạn của thí nghiệm và hướng cải tiến tiếp theo.
