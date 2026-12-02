# Báo cáo Day18 Track3 — Memory Systems for AI Agent

## Môi trường và cách tái hiện

- Họ tên và MSSV suy ra từ tên thư mục checkout là **Trịnh Hưng Thịnh**, **2A202603907**. Xác nhận cách viết họ tên trước khi nộp.
- Môi trường kiểm chứng là Windows, PowerShell, Python 3.11.0 và pytest 8.4.2. Commit gốc là fab9df1. Số liệu đến từ bản sửa trong working tree. Link repo và mã commit bài nộp cần cập nhật sau khi tạo commit cá nhân.

```powershell
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py
New-Item -ItemType Directory -Force state | Out-Null
python lab/tools/test_lab.py -q --basetemp "state/p-$([guid]::NewGuid().ToString('N').Substring(0,8))"
python lab/src/benchmark.py
```

Thư mục tạm trong workspace khắc phục lỗi quyền truy cập thư mục pytest mặc định trên máy kiểm chứng.

## Thiết kế CP1–CP3

- **Baseline** giữ lịch sử và bộ đếm trong RAM theo cặp user/thread. Agent đọc các phát biểu trước đó trong thread để trả lời câu hỏi về hồ sơ. Thread mới bắt đầu với lịch sử rỗng.
- **Advanced** giữ recent messages và đọc hồ sơ User.md theo user ở từng lượt. Hồ sơ là Markdown UTF-8, mỗi trường một dòng. Giá trị mới ghi đè cùng trường. Instance mới đọc lại hồ sơ từ đĩa. Tên thư mục mã hóa chữ hoa để phân biệt ID trên Windows. ID sai định dạng và đường dẫn thoát khỏi thư mục gốc bị từ chối.
- **CompactMemoryManager** đo tổng token ước lượng của summary và messages. Khi vượt ngưỡng và có lịch sử cũ, manager tóm tắt phần cũ, kế thừa các trường đã nhận diện cùng tối đa sáu đoạn trích ngắn và giữ nguyên các tin nhắn recent. Hồ sơ ưu tiên giá trị mới khi lịch sử còn giữ thông tin cũ.
- **Đính chính.** Một yêu cầu hồi tưởng ban đầu từng bị đọc thành dữ kiện khiến giá trị “gì” ghi đè đồ uống. Bộ lọc hiện bỏ qua câu hỏi và yêu cầu hồi tưởng. Các mẫu trích xuất còn lọc cụm chỉ giả định, đùa hoặc đi họp. Mẫu chuyển chỗ ở yêu cầu dấu hiệu nơi đến hoặc sinh sống để tránh lấy chức danh từ câu sửa nghề làm địa chỉ.

## Kết quả benchmark CP4

### Standard

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 2376 | 10853 | 0.0000 | 0.0000 | 0 | 0 |
| Advanced | 2482 | 17786 | 1.0000 | 5.0000 | 328 | 0 |

### Long-Context Stress

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 2550 | 21199 | 0.0000 | 0.0000 | 0 | 0 |
| Advanced | 2621 | 10365 | 1.0000 | 5.0000 | 257 | 9 |

Mỗi suite chạy với state tạm sạch. Mỗi hội thoại có training thread riêng và chạy recall ngay sau khi nạp xong. Mỗi câu recall dùng một thread mới. Hai lần chạy cho kết quả giống nhau. [Log benchmark](../../lab/results/benchmark.txt)

Estimator lấy số ký tự sau khi bỏ khoảng trắng hai đầu, chia bốn và làm tròn lên. Agent tokens cộng user và assistant của từng lượt một lần. Prompt tokens cộng ngữ cảnh trước khi trả lời và tin nhắn hiện tại. Baseline tính toàn bộ lịch sử. Advanced tính hồ sơ, summary và recent. Các lượt recall được tính vào tổng token, prompt và compaction. Memory growth là chênh lệch tổng kích thước hồ sơ sau và trước suite.

Recall so khớp chuỗi theo NFC và casefold. Mỗi câu được 1 nếu khớp đủ, 0,5 nếu khớp một phần, 0 nếu không khớp hoặc danh sách kỳ vọng rỗng. Quality mỗi câu bằng **5 × tỷ lệ chuỗi kỳ vọng xuất hiện** và bằng 0 nếu danh sách rỗng. Hai chỉ số trong bảng là trung bình theo câu recall. Phép so khớp có thể bỏ sót cách diễn đạt tương đương hoặc cho điểm câu chứa cả dữ kiện đúng lẫn sai.

## Phân tích và kiểm thử CP5

- **Standard.** Advanced khớp đủ 14/14 câu và lưu thêm 328 byte. Advanced xử lý nhiều token prompt hơn khoảng 64% vì đọc lại hồ sơ ở mỗi lượt. Các thread nằm dưới ngưỡng compact mặc định.
- **Stress.** Advanced khớp đủ 3/3 câu, compact 9 lần và giảm prompt từ 21.199 xuống 10.365 token ước lượng, tương đương khoảng 51%. Câu trả lời recall dài hơn làm tổng agent tokens tăng.
- Bốn test cá nhân kiểm tra CRUD và tách ID khác kiểu chữ, giữ dữ kiện cũ qua nhiều lần compact, recall qua instance mới và giảm prompt với thread dài. Ca Jeju → Busan kiểm tra loại địa danh cũ, bỏ nhiễu đi họp và tách người dùng có cùng thread ID. [Log core](../../lab/results/pytest-core.txt) · [Log student](../../lab/results/pytest-student.txt)
- Các quy tắc tiếng Việt có thể bỏ sót lời nói gián tiếp hoặc câu nhiều mệnh đề. Summary có thể mất chi tiết của đoạn cũ. Phép đếm ký tự phục vụ so sánh nội bộ. Lượng token thực tế phụ thuộc tokenizer. Việc đọc rồi ghi hồ sơ giả định các lượt của cùng một user được xử lý tuần tự.

## Bonus, tự đánh giá và hỗ trợ AI

**B1 — Ngưỡng tin cậy.** Phát biểu trực tiếp được chấm 1,0. Phát biểu có dấu hiệu dè dặt như “có lẽ” được chấm 0,4. Đây là điểm do quy tắc đặt. Advanced chỉ ghi dữ kiện đạt `PROFILE_CONFIDENCE_THRESHOLD` vào hồ sơ. Đối chứng bắt đầu với Huế rồi nhận câu “Có lẽ tôi sống ở Busan”. Sau khi tạo instance mới, ngưỡng mặc định 0,7 giữ Huế, còn ngưỡng 0,4 nhớ Busan. Ngưỡng thấp dễ ghi nhầm giả định thành dữ kiện.

**B2 — Memory decay.** Đặt `PROFILE_TTL_SECONDS` thành số giây dương để bật TTL cho các dữ kiện được ghi hoặc xác nhận lại. Mặc định 0 tắt TTL. Hồ sơ lưu thời điểm xác nhận trong comment Markdown và bỏ dòng hết hạn khỏi hồ sơ khi xử lý lượt tiếp theo. Dữ kiện cũ chưa có timestamp chỉ bắt đầu tính TTL sau khi được xác nhận lại. Decay áp dụng cho hồ sơ bền vững. Trong thread cũ, dữ kiện vẫn có thể còn trong lịch sử hoặc summary. Đối chứng dùng đồng hồ cố định. Với TTL 10 giây, tên ghi lúc 100 hết hạn lúc 110, còn nơi ở xác nhận lại lúc 105 hết hạn lúc 115. Với TTL tắt, cả hai dữ kiện vẫn được giữ. TTL ngắn có thể làm quên một thông tin vẫn còn đúng.

**B3 — Live mode.** Hai agent dùng provider từ cấu hình lab. Baseline gửi lịch sử của thread. Advanced gửi thêm hồ sơ và summary. Demo dùng dữ liệu tổng hợp và state tạm. Bảng in số token prompt ước lượng cạnh token do provider trả về, nếu có. Chi phí phụ thuộc số lượt, lượng token và giá của provider. Hồ sơ được gửi trong prompt Advanced, vì vậy demo chỉ chứa dữ liệu tổng hợp. Test tích hợp với provider giả lập kiểm tra việc tạo model, dữ kiện qua phiên mới, summary, bộ đếm và `force_offline`. Token 34/8 trong log do provider giả lập trả về. Workspace thiếu cấu hình provider thật nên chưa có phép đo live thật. [Log bonus](../../lab/results/pytest-bonus.txt)

Chạy demo bằng PowerShell. Chọn provider đã cấu hình, đặt model và credential theo `lab/config/env.example`, giữ `.env` ngoài Git. Trong `.env`, đặt `LAB_FORCE_OFFLINE=0` cho phiên demo.

```powershell
python -m pip install -r lab/config/requirements-live.txt
python lab/src/benchmark.py --live-demo
```

**Tự đánh giá kỹ thuật phần bonus.** B1 và B2 có đối chứng cho 6 điểm bonus trên thang 10. B3 có mã và kiểm thử tích hợp, phần 4 điểm cần kết quả chạy với provider thật. C1–C9 có bằng chứng kỹ thuật từ kiểm thử và benchmark. C10 có báo cáo và log. Điểm tự đánh giá cá nhân và thông tin commit bài nộp cần xác nhận sau khi người học tự kiểm chứng.

Codex đã hỗ trợ triển khai mã, viết kiểm thử, chạy lệnh và soạn báo cáo cho phần bắt buộc và bonus. Nguồn sử dụng gồm helper vi_text.py, model_provider.py, dữ liệu đi kèm và hợp đồng của lab. Người học cần tự chạy lại, kiểm tra quy định dùng AI của lớp và giải thích được cách lọc dữ kiện, tách user/thread và tính từng chỉ số. [Hợp đồng của lab](../../docs/contracts.md)
