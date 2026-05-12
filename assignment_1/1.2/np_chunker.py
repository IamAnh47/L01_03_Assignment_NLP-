"""
Assignment 1 - Task 1.2: Noun Phrase Chunking (Phân cụm danh từ)

Approach: spaCy noun_chunks (built-in NP detector)
    - Tái sử dụng spaCy 'en_core_web_md' từ Task 1.1 (không cần thêm thư viện)
    - doc.noun_chunks → span các NP được phát hiện tự động
    - Post-processing:
        (1) Trim dấu câu ở đầu/cuối NP boundary
        (2) Detect enum marker dạng 3-token ( x ) và loại khỏi NP
        (3) Tách NP tại dấu nháy kép nằm giữa NP
    - Convert span → IOB labels (B-NP / I-NP / O)

Input : output/clauses.txt   (output của Task 1.1, mỗi dòng = 1 mệnh đề)
Output: output/chunks.txt    (token TAB IOB_label, dòng trống giữa mệnh đề)

IOB Format:
    B-NP  → token đầu tiên của một NP
    I-NP  → token bên trong NP (không phải đầu tiên)
    O     → token ngoài NP

Chạy:
    python np_chunker.py
    python np_chunker.py --input output/clauses.txt --output output/chunks.txt
    python np_chunker.py --preview 10 --verbose
"""

import re
import logging
import sys
from pathlib import Path
from typing import List, Tuple, Dict

# ─────────────────────────────────────────────
# Logging (nhất quán với Task 1.1)
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Lazy-load spaCy (nhất quán với Task 1.1)
# ─────────────────────────────────────────────
_nlp = None


def _get_nlp():
    """
    Khởi tạo spaCy pipeline en_core_web_md.
    Tải model lần đầu, cache cho các lần gọi sau.
    Không cần benepar — noun_chunks là built-in của spaCy.
    """
    global _nlp
    if _nlp is not None:
        return _nlp

    try:
        import spacy
    except ImportError:
        logger.error(
            "Thiếu thư viện spaCy.\n"
            "Chạy: pip install spacy\n"
            "      python -m spacy download en_core_web_md"
        )
        raise

    logger.info("Đang tải spaCy model 'en_core_web_md' ...")
    _nlp = spacy.load("en_core_web_md")
    logger.info("Pipeline sẵn sàng: %s", _nlp.pipe_names)
    return _nlp


# ─────────────────────────────────────────────
# Hằng số
# ─────────────────────────────────────────────

# Dấu câu không được đứng ở đầu hoặc cuối NP
_BOUNDARY_PUNCT = set('.,;:!?`()[]{}')

# Dấu nháy kép — không được đứng ở boundary, và không được nằm giữa NP
_QUOTE_CHARS = set('"\'')

# Tất cả ký tự cần trim ở boundary
_TRIM_CHARS = _BOUNDARY_PUNCT | _QUOTE_CHARS

# Regex nhận diện letter/number của enum marker: a, b, i, ii, iii, 1, 2, ...
_ENUM_LETTER = re.compile(r"^(?:[a-z]{1,3}|[ivxlc]+|\d+)$", re.IGNORECASE)


# ─────────────────────────────────────────────
# Helpers: phát hiện enum marker
# ─────────────────────────────────────────────

def _is_enum_triplet(tokens: List[str], idx: int) -> bool:
    """
    Kiểm tra xem tokens[idx : idx+3] có phải enum marker dạng ( x ) không.
    Ví dụ: ('(', 'a', ')'), ('(', 'ii', ')'), ('(', '1', ')')

    spaCy tokenize '(a)' thành 3 token riêng biệt nên cần detect ở level sequence,
    không thể dùng single-token regex như _ENUM_MARKER cũ.

    Args:
        tokens: danh sách text của toàn bộ token trong chunk
        idx   : vị trí bắt đầu kiểm tra

    Returns:
        True nếu đây là enum marker 3-token
    """
    if idx + 2 >= len(tokens):
        return False
    return (
        tokens[idx] == "("
        and _ENUM_LETTER.match(tokens[idx + 1])
        and tokens[idx + 2] == ")"
    )


def _count_enum_prefix(tokens: List[str]) -> int:
    """
    Đếm số token cần skip ở đầu NP do enum marker.
    Xử lý cả enum đơn: ( a ) → 3 token
    và enum kép (hiếm): ( a ) ( b ) → 6 token

    Returns:
        Số token cần bỏ qua ở đầu
    """
    skip = 0
    while _is_enum_triplet(tokens, skip):
        skip += 3
    return skip


# ─────────────────────────────────────────────
# Core post-processing: làm sạch NP span
# ─────────────────────────────────────────────

def _trim_np_span(tokens: List[str]) -> List[Tuple[int, int]]:
    """
    Nhận danh sách token của một NP chunk từ spaCy, trả về danh sách
    các sub-span (start, end) hợp lệ sau khi:

      (1) Bỏ enum marker 3-token ( x ) ở đầu span
      (2) Trim dấu câu và nháy kép ở đầu/cuối
      (3) Tách span tại dấu nháy kép nằm GIỮA NP
          Ví dụ: ['the', '"', 'Agreement', '"']
          → sub-span ['the'] và ['Agreement'] (bỏ quote ở giữa)

    Returns:
        List of (start, end) — thường là 1 item, đôi khi 2 nếu có quote giữa.
        Trả về [] nếu span rỗng sau khi xử lý.

    Ví dụ:
        ['(', 'a', ')', '"', 'CONTENT']
            enum_prefix=3, sau trim: start=4, end=5 → [(4,5)]

        ['the', '"', 'Agreement', '"']
            no enum, trim cuối bỏ '"': start=0, end=3
            detect '"' ở offset 1 → split → [(0,1), (2,3)]

        ['(', 'a', ')']
            enum_prefix=3, end=3 → rỗng → []
    """
    n = len(tokens)
    if n == 0:
        return []

    # ── Bước 1: Skip enum marker ( x ) ở đầu ─────────────────────
    start = _count_enum_prefix(tokens)

    # ── Bước 2: Trim boundary punct/quote ở đầu ───────────────────
    while start < n and tokens[start] in _TRIM_CHARS:
        start += 1

    # ── Bước 3: Trim boundary punct/quote ở cuối ──────────────────
    end = n
    while end > start and tokens[end - 1] in _TRIM_CHARS:
        end -= 1

    if start >= end:
        return []  # span rỗng sau trim

    # ── Bước 4: Tách tại dấu nháy kép nằm GIỮA span ──────────────
    # Ví dụ: the " Agreement → tokens[1] = '"' ở giữa
    # Chiến lược: thu thập các sub-segment bị ngắt bởi quote
    segments: List[Tuple[int, int]] = []
    seg_start = start

    for i in range(start, end):
        if tokens[i] in _QUOTE_CHARS:
            # Flush segment trước quote (nếu có)
            if seg_start < i:
                # Trim thêm boundary của segment này
                s, e = seg_start, i
                while s < e and tokens[s] in _BOUNDARY_PUNCT:
                    s += 1
                while e > s and tokens[e - 1] in _BOUNDARY_PUNCT:
                    e -= 1
                if s < e:
                    segments.append((s, e))
            seg_start = i + 1  # bắt đầu segment mới sau quote

    # Flush segment cuối cùng
    if seg_start < end:
        s, e = seg_start, end
        while s < e and tokens[s] in _BOUNDARY_PUNCT:
            s += 1
        while e > s and tokens[e - 1] in _BOUNDARY_PUNCT:
            e -= 1
        if s < e:
            segments.append((s, e))

    return segments


# ─────────────────────────────────────────────
# Core logic: clause → IOB token list
# ─────────────────────────────────────────────

def clause_to_iob(clause: str) -> List[Tuple[str, str]]:
    """
    Chuyển một mệnh đề thành danh sách (token, IOB_label).

    Quy trình:
      1. spaCy tokenize + detect noun_chunks
      2. Với mỗi chunk: _trim_np_span → danh sách sub-span hợp lệ
      3. Gán B-NP / I-NP / O vào iob_map theo token index
      4. Xuất (token.text, label) cho toàn bộ token

    Args:
        clause: một mệnh đề văn bản (có thể là fragment từ Task 1.1)

    Returns:
        List of (token_text, label) với label thuộc {B-NP, I-NP, O}
    """
    nlp = _get_nlp()
    clause = clause.strip()

    if not clause:
        return []

    doc = nlp(clause)

    # ── Xây dựng IOB map từ noun_chunks ───────────────────────────
    iob_map: Dict[int, str] = {}

    for chunk in doc.noun_chunks:
        chunk_tokens = [doc[i].text for i in range(chunk.start, chunk.end)]
        sub_spans = _trim_np_span(chunk_tokens)

        for sub_start, sub_end in sub_spans:
            for offset in range(sub_start, sub_end):
                token_idx = chunk.start + offset
                label = "B-NP" if offset == sub_start else "I-NP"
                iob_map[token_idx] = label

    # ── Gán nhãn cho toàn bộ token ────────────────────────────────
    result: List[Tuple[str, str]] = []
    for token in doc:
        label = iob_map.get(token.i, "O")
        result.append((token.text, label))

    return result


# ─────────────────────────────────────────────
# I/O
# ─────────────────────────────────────────────

def read_clauses(input_path: Path) -> List[str]:
    """Đọc clauses.txt, bỏ qua dòng trống."""
    if not input_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file input: {input_path}")

    clauses = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                clauses.append(stripped)

    logger.info("Đọc được %d mệnh đề từ %s", len(clauses), input_path)
    return clauses


def write_chunks(
    output_path: Path,
    all_tokens: List[List[Tuple[str, str]]],
) -> None:
    """
    Ghi kết quả IOB ra file (CoNLL convention).
    Mỗi dòng: token TAB label
    Dòng trống phân cách giữa các mệnh đề.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for tokens in all_tokens:
            for token_text, label in tokens:
                f.write(f"{token_text}\t{label}\n")
            f.write("\n")

    logger.info("Đã ghi %d mệnh đề ra %s", len(all_tokens), output_path)


# ─────────────────────────────────────────────
# Validation
# ─────────────────────────────────────────────

def preview(all_tokens: List[List[Tuple[str, str]]], n: int = 5) -> None:
    """
    In n mệnh đề để kiểm tra bằng mắt.
    NP được highlight trong [ngoặc vuông].
    """
    print("\n" + "=" * 65)
    print(f"PREVIEW — {n} mệnh đề đầu tiên")
    print("=" * 65)

    for i, tokens in enumerate(all_tokens[:n]):
        parts = []
        j = 0
        while j < len(tokens):
            text, label = tokens[j]
            if label == "B-NP":
                np_tokens = [text]
                j += 1
                while j < len(tokens) and tokens[j][1] == "I-NP":
                    np_tokens.append(tokens[j][0])
                    j += 1
                parts.append(f"[{' '.join(np_tokens)}]")
            else:
                parts.append(text)
                j += 1

        print(f"\n[{i + 1}] {' '.join(parts)}")
        print(f"\n  {'TOKEN':<30} {'LABEL'}")
        print(f"  {'-' * 40}")
        for token_text, label in tokens:
            print(f"  {token_text:<30} {label}")

    print("=" * 65 + "\n")


def print_stats(all_tokens: List[List[Tuple[str, str]]]) -> None:
    """Thống kê cơ bản về kết quả chunking."""
    total_tokens    = sum(len(t) for t in all_tokens)
    total_np        = sum(1 for t in all_tokens for _, lbl in t if lbl == "B-NP")
    total_np_tokens = sum(1 for t in all_tokens for _, lbl in t if lbl in ("B-NP", "I-NP"))
    empty_clauses   = sum(1 for t in all_tokens if all(lbl == "O" for _, lbl in t))

    print("\n" + "=" * 45)
    print("THỐNG KÊ")
    print("=" * 45)
    print(f"  Tổng mệnh đề          : {len(all_tokens)}")
    print(f"  Tổng token            : {total_tokens}")
    print(f"  Tổng NP phát hiện     : {total_np}")
    if total_tokens > 0:
        print(f"  Token thuộc NP        : {total_np_tokens} ({100 * total_np_tokens / total_tokens:.1f}%)")
    print(f"  Mệnh đề không có NP   : {empty_clauses}")
    if len(all_tokens) > 0:
        print(f"  NP trung bình/mệnh đề : {total_np / len(all_tokens):.1f}")
    print("=" * 45 + "\n")


# ─────────────────────────────────────────────
# Pipeline chính
# ─────────────────────────────────────────────

def chunk_clauses(
    input_path: str,
    output_path: str,
    preview_n: int = 5,
) -> List[List[Tuple[str, str]]]:
    """
    Pipeline chính Task 1.2:
      1. Đọc output/clauses.txt (từ Task 1.1)
      2. Mỗi mệnh đề → clause_to_iob()
      3. Ghi output/chunks.txt
    """
    in_path  = Path(input_path)
    out_path = Path(output_path)

    logger.info("=== Task 1.2: NP Chunking bắt đầu ===")

    clauses = read_clauses(in_path)

    all_tokens: List[List[Tuple[str, str]]] = []
    for idx, clause in enumerate(clauses):
        logger.debug("[%d/%d] %s", idx + 1, len(clauses), clause[:80])
        try:
            tokens = clause_to_iob(clause)
            all_tokens.append(tokens)
        except Exception as e:
            logger.warning("Lỗi mệnh đề %d: %s — bỏ qua.", idx + 1, e)
            continue

        if (idx + 1) % 50 == 0:
            logger.info("Đã xử lý %d / %d mệnh đề ...", idx + 1, len(clauses))

    logger.info("Hoàn thành chunking %d mệnh đề.", len(all_tokens))

    write_chunks(out_path, all_tokens)

    if preview_n > 0:
        preview(all_tokens, n=preview_n)
    print_stats(all_tokens)

    logger.info("=== Task 1.2 hoàn tất. Output: %s ===", out_path)
    return all_tokens


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Task 1.2 - Phân cụm danh từ (NP Chunking) với IOB tagging"
    )
    parser.add_argument(
        "--input",
        default="output/clauses.txt",
        help="Đường dẫn file input (default: output/clauses.txt)",
    )
    parser.add_argument(
        "--output",
        default="output/chunks.txt",
        help="Đường dẫn file output (default: output/chunks.txt)",
    )
    parser.add_argument(
        "--preview",
        type=int,
        default=5,
        metavar="N",
        help="Số mệnh đề in preview (default: 5, 0 = tắt)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="In chi tiết từng bước xử lý",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    chunk_clauses(
        input_path=args.input,
        output_path=args.output,
        preview_n=args.preview,
    )