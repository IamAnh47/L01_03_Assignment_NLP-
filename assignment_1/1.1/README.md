📝 Clause Segmentation Tool
Ứng dụng phân đoạn điều khoản hợp đồng tự động, hỗ trợ xử lý các văn bản pháp lý thô thành các thành phần riêng biệt để phục vụ cho các tác vụ phân tích dữ liệu chuyên sâu.

📁 Cấu trúc thư mục
Plaintext
clause_segmentation/
├── clause_segmenter.py       # Module xử lý chính
├── test_clause_segmenter.py  # Bộ 26 unit tests kiểm tra tính ổn định
├── setup_models.py           # Script tải và thiết lập model lần đầu
├── input/
│   └── raw_contracts.txt     # File hợp đồng đầu vào (mẫu)
└── output/               
    └── clauses.txt           # Kết quả phân đoạn đầu ra

⚙️ Yêu cầu hệ thống
[!IMPORTANT]

Phiên bản Python: Dự án sử dụng các thư viện đặc thù chưa tương thích với Python 3.12+. Vui lòng sử dụng Python 3.11.8 để đảm bảo hệ thống hoạt động ổn định.

⚙️ Khởi tạo môi trường ảo (Virtual Environment)
Sử dụng các lệnh sau để tạo và kích hoạt môi trường ảo:

'''Bash'''
# Tạo môi trường ảo với Python 3.11
py -3.11 -m venv venv 

# Kích hoạt trên Windows
venv\Scripts\activate

# Kích hoạt trên macOS/Linux
source venv/bin/activate

🚀 Hướng dẫn sử dụng
Bước 1: Cài đặt Model
Bạn chỉ cần thực hiện thao tác này duy nhất một lần trong lần đầu thiết lập.

'''Bash'''
python setup_models.py

Bước 2: Chạy chương trình chính
Cung cấp file đầu vào (hợp đồng thô) và chỉ định file đầu ra cho kết quả.

'''Bash'''
python clause_segmenter.py --input input/raw_contracts.txt --output output/clauses.txt

Bước 3: Chạy Unit Tests
Để đảm bảo mọi thứ vận hành chính xác sau khi cài đặt, hãy chạy bộ kiểm thử:

'''Bash'''
python test_clause_segmenter.py
