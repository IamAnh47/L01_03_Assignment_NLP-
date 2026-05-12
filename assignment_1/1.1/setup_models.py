"""
setup.py / install helper cho Task 1.1 - Tách mệnh đề
Chạy file này một lần để tải toàn bộ model cần thiết.
"""

import subprocess
import sys


def run(cmd: str):
    print(f"\n▶ {cmd}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"❌ Lỗi khi chạy: {cmd}")
        sys.exit(1)
    print("✔ Xong")


if __name__ == "__main__":
    print("=" * 60)
    print("CÀI ĐẶT THƯ VIỆN VÀ TẢI MODEL")
    print("=" * 60)

    # 1. Thư viện Python
    run("pip install spacy benepar torch nltk")

    # 2. spaCy English model (medium - có word vectors)
    run("python -m spacy download en_core_web_md")

    # 3. benepar model
    run('python -c "import benepar; benepar.download(\'benepar_en3\')"')

    # 4. NLTK punkt tokenizer (benepar dùng để tokenize)
    run('python -c "import nltk; nltk.download(\'punkt\')"')

    # 5. Thư viện transformers phiên bản cũ hơn để tích hợp với benepar
    run("pip install transformers==4.28.1")

    # 6. Thư viện protobuf phiên bản cũ hơn để tích hợp với benepar
    run("pip install protobuf==3.20.1")
    

    print("\n" + "=" * 60)
    print("✅ CÀI ĐẶT HOÀN TẤT")
    print("=" * 60)
