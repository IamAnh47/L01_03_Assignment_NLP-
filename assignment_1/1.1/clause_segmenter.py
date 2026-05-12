"""
Assignment 1 - Task 1.1: Clause Segmentation (Tách mệnh đề)

Approach: spaCy + benepar (Berkeley Neural Parser)
    - Constituency parsing → cây cú pháp phân cấp (S, SBAR, VP, NP, ...)
    - Nhận dạng chính xác các mệnh đề phụ điều kiện (if, unless, provided that, ...)
    - Post-processing rule-based để xử lý liệt kê kiểu (a), (b), (c)

Input : input/raw_contracts.txt
Output: output/clauses.txt  (mỗi dòng = 1 mệnh đề độc lập)
"""

import re
import logging
import sys
from pathlib import Path
from typing import List, Tuple

# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Lazy-load spaCy + benepar (tránh import chậm khi không cần)
# ─────────────────────────────────────────────
_nlp = None


def _get_nlp():
    """
    Khởi tạo pipeline spaCy + benepar.
    Tải model lần đầu, cache cho các lần gọi sau.
    """
    global _nlp
    if _nlp is not None:
        return _nlp

    try:
        import spacy
        import benepar
    except ImportError as e:
        logger.error(
            "Thiếu thư viện. Chạy: pip install spacy benepar torch\n"
            "Sau đó: python -m spacy download en_core_web_md\n"
            "         python -m benepar.download benepar_en3"
        )
        raise ImportError(str(e)) from e

    logger.info("Đang tải spaCy model 'en_core_web_md' ...")
    nlp = spacy.load("en_core_web_md")

    logger.info("Đang thêm BeneparComponent vào pipeline ...")
    if "benepar" not in nlp.pipe_names:
        nlp.add_pipe("benepar", config={"model": "benepar_en3"})

    _nlp = nlp
    logger.info("Pipeline sẵn sàng: %s", nlp.pipe_names)
    return _nlp


# ─────────────────────────────────────────────
# Hằng số – các từ nối mệnh đề điều kiện / phụ
# ─────────────────────────────────────────────
# Subordinating conjunctions phổ biến trong hợp đồng pháp lý
SUBORDINATING_CONJ = {
    "if", "unless", "until", "when", "whenever", "while", "whereas",
    "although", "though", "even if", "even though", "provided that",
    "providing that", "in the event that", "in case", "subject to",
    "notwithstanding", "except that", "except where", "as long as",
    "so long as", "once", "after", "before", "since", "because",
    "so that", "in order that", "whether or not",
}

# Coordinating conjunctions nối mệnh đề độc lập
COORDINATING_CONJ = {"and", "but", "or", "nor", "yet", "for", "so"}

# Regex: liệt kê dạng (a), (b), (c) hoặc (i), (ii), (iii) trong hợp đồng
ENUM_PATTERN = re.compile(
    r"(?<!\w)"                        # không đứng sau ký tự
    r"\(\s*(?:[a-z]{1,3}|[ivxlc]+|\d+)\s*\)"  # (a), (ii), (1), ...
    r"(?=\s)",
    re.IGNORECASE,
)

# Regex: liệt kê dạng "1.   Text" hoặc "2. Text" (số + chấm + >=1 space)
# Phổ biến trong Exhibit / phụ lục hợp đồng.
# Phân biệt với tiêu đề ALL CAPS nhờ lookbehind: phần text sau là chữ thường.
NUMBERED_LIST_PATTERN = re.compile(
    r"(?m)^(\d+)\.\s{1,}(?=[a-z]|[A-Z][a-z])",  # số + chấm + space + chữ (không ALL CAPS)
)

# Regex: tiêu đề điều khoản trong hợp đồng. Nhận diện các dạng:
#   - Có từ khoá  : "Article 1.", "Section 2.3", "Clause 4"
#   - Số + ALL CAPS: "1. DEFINITIONS.", "2.1 OVERVIEW.", "12.3 PUBLICITY."
#   - Chỉ số thuần : "1.", "2." (tiêu đề cụt trên dòng riêng)
#
# Tiêu chí phân biệt "tiêu đề" với "câu nội dung bắt đầu bằng số":
#   - Tiêu đề ALL CAPS: toàn bộ phần chữ là hoa (DEFINITIONS, OVERVIEW, ...)
#   - Tiêu đề cụt    : chỉ có số + dấu chấm (không có chữ nào khác)
#   - Câu liệt kê    : "1. Start a transaction..." — chữ thường → KHÔNG phải tiêu đề
SECTION_HEADER = re.compile(
    r"^\s*(?:"
    # Dạng 1: Article / Section / Clause + số
    r"(?:Article|Section|Clause)\s+[\d\.]+"
    r"|"
    # Dạng 2: số thập phân + khoảng trắng + ALL CAPS (tiêu đề sub-section)
    # Ví dụ: "2.1 OVERVIEW.", "12.3 PUBLICITY.", "8.2 TERMINATION FOR BREACH."
    r"[\d]+(?:\.[\d]+)*\.?\s+[A-Z][A-Z\s\(\)\/\-,]{2,}\.?"
    r"|"
    # Dạng 3: số + dấu chấm đơn thuần (tiêu đề cụt, ví dụ "1." hay "2.")
    # Chỉ match khi KHÔNG có chữ thường theo sau (tránh nhầm câu liệt kê)
    r"[\d]+(?:\.[\d]+)*\.\s*$"
    r")",
    re.MULTILINE,
)


# ─────────────────────────────────────────────
# Pre-processing
# ─────────────────────────────────────────────

def preprocess_text(raw: str) -> List[str]:
    """
    Tách raw text thành danh sách các câu/đoạn thô.

    Bước 1: Chuẩn hoá whitespace
    Bước 2: Tách theo dòng trắng (paragraph-level)
    Bước 3: Giữ lại các đoạn không rỗng, không phải tiêu đề section
    """
    # Chuẩn hoá CRLF → LF; tab → space
    text = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")

    # Loại ký tự không in được (trừ newline)
    text = re.sub(r"[^\S\n]+", " ", text)

    # Tách đoạn
    paragraphs = re.split(r"\n{2,}", text.strip())

    sentences = []
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        # Xử lý tiêu đề section: chỉ strip phần tiêu đề ở đầu đoạn,
        # KHÔNG drop toàn bộ — phần nội dung theo sau vẫn cần được xử lý.
        #
        # Ví dụ:  "2.1 OVERVIEW.  As set forth herein, ..."
        #   → bỏ "2.1 OVERVIEW."  → giữ "As set forth herein, ..."
        #
        # Trường hợp đoạn CHỈ có tiêu đề (không có nội dung):  "1. DEFINITIONS."
        #   → sau khi strip thì còn rỗng → bỏ qua
        m = SECTION_HEADER.match(para)
        if m:
            logger.debug("Strip tiêu đề: %s", m.group(0)[:60])
            para = para[m.end():].strip()
            if not para:
                continue  # đoạn chỉ có tiêu đề, không có nội dung

        # Tách câu đơn giản bằng dấu câu nếu đoạn quá dài
        sub_sentences = _split_paragraph_to_sentences(para)
        sentences.extend(sub_sentences)

    logger.info("Pre-processing: %d đoạn → %d câu thô", len(paragraphs), len(sentences))
    return sentences


def _split_paragraph_to_sentences(para: str) -> List[str]:
    """
    Tách 1 đoạn văn thành câu dựa trên dấu chấm/chấm than/hỏi.
    Giữ nguyên:
      - Viết tắt phổ biến (e.g., etc., i.e., No., Art.)
      - Số thứ tự sub-section (2.1, 12.3, 8.2, ...) để tránh tách
        "2.1 OVERVIEW. Text..." thành "2.1 OVERVIEW." + "Text..."
      - Liệt kê số có khoảng trắng (1.  , 2.   , ...) kiểu Exhibit A
    """
    # Bảo vệ số thập phân dạng sub-section (2.1, 12.3, 8.2, ...)
    # phải làm TRƯỚC khi bảo vệ viết tắt để tránh xung đột
    protected = re.sub(
        r"\b(\d+\.\d+)\b",
        lambda m: m.group(0).replace(".", "<NUMDOT>"),
        para,
    )

    # Bảo vệ numbered list kiểu "1.   Text" hoặc "1. Text" ở đầu dòng
    # Dùng \s+ (>=1 space/newline) để bắt cả trường hợp single space
    # Mẫu này xuất hiện trong Exhibit A và các phụ lục hợp đồng
    protected = re.sub(
        r"(?m)^(\d+)\.\s+",
        lambda m: m.group(0).replace(".", "<NUMDOT>"),
        protected,
    )

    # Bảo vệ viết tắt phổ biến
    protected = re.sub(
        r"\b(etc|i\.e|e\.g|vs|no|art|sec|vol|fig|jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)\.",
        r"\1<DOT>",
        protected,
        flags=re.IGNORECASE,
    )

    # Tách câu: chỉ tách khi sau dấu câu là chữ hoa / ngoặc / nháy
    raw_sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z\"\(\[])", protected)

    result = []
    for s in raw_sentences:
        s = s.replace("<NUMDOT>", ".").replace("<DOT>", ".").strip()
        if s:
            result.append(s)

    return result if result else [para]


# ─────────────────────────────────────────────
# Constituency Parsing → Clause Extraction
# ─────────────────────────────────────────────

def extract_clauses_from_sentence(sentence: str, nlp) -> List[str]:
    """
    Phân tích 1 câu bằng benepar constituency parser.
    Trả về danh sách các mệnh đề độc lập về ngữ nghĩa.

    Thuật toán:
      1. Parse câu → cây constituency (Penn Treebank labels)
      2. Tìm các node S / SBAR ở độ sâu phù hợp
      3. Trích xuất text của từng node đó
      4. Post-process: xử lý liệt kê (a)/(b)/(c)
    """
    sentence = sentence.strip()
    if not sentence:
        return []

    doc = nlp(sentence)

    clauses = []
    for sent in doc.sents:
        try:
            tree = sent._.parse_string
            if not tree:
                clauses.append(sentence)
                continue
        except Exception:
            clauses.append(sentence)
            continue

        # Duyệt cây constituency để tìm mệnh đề
        extracted = _traverse_tree(sent)

        if extracted:
            clauses.extend(extracted)
        else:
            clauses.append(sentence)

    # Dedup và clean
    clauses = _clean_clauses(clauses)
    return clauses


def _traverse_tree(sent) -> List[str]:
    """
    Duyệt constituency tree của spaCy-benepar.
    Trích xuất text của các mệnh đề tại mức S và SBAR.

    spaCy-benepar expose tree qua:
      - sent._.parse_string  : chuỗi dạng "(S (NP ...) (VP ...))"
      - token._.labels       : tuple các nhãn constituency của token
    """
    try:
        import nltk
        from nltk import Tree
    except ImportError:
        return [sent.text]

    try:
        tree = Tree.fromstring(sent._.parse_string)
    except Exception:
        return [sent.text]

    clauses = []
    _collect_clauses_from_tree(tree, clauses, depth=0, max_depth=8)

    # Nếu không tìm thấy gì, trả về câu gốc
    if not clauses:
        return [sent.text]

    return clauses


def _has_clause_node_anywhere(tree) -> bool:
    """
    Tìm kiếm đệ quy (DFS) xem cây có chứa bất kỳ node
    S / SBAR / SINV nào ở BẤT KỲ độ sâu nào không.

    Khác với kiểm tra children trực tiếp, hàm này phát hiện
    được trường hợp SBAR nằm sâu bên trong.

    Returns:
        True nếu tìm thấy ít nhất một node clause con.
    """
    from nltk import Tree

    for subtree in tree:
        if not isinstance(subtree, Tree):
            continue
        if subtree.label() in ("S", "SBAR", "SINV"):
            return True
        if _has_clause_node_anywhere(subtree):
            return True
    return False


def _collect_leaves_no_sbar(tree) -> List[str]:
    """
    Thu thập tất cả leaves của tree, đệ quy bỏ qua toàn bộ SBAR.
    Hàm helper cho _extract_main_clause_excluding_sbar.
    """
    from nltk import Tree

    leaves = []
    for subtree in tree:
        if not isinstance(subtree, Tree):
            leaves.append(subtree)
        elif subtree.label() == "SBAR":
            continue  # bỏ toàn bộ nhánh SBAR
        else:
            leaves.extend(_collect_leaves_no_sbar(subtree))
    return leaves


def _extract_main_clause_excluding_sbar(tree) -> str:
    """
    Trích xuất mệnh đề CHÍNH bằng cách bỏ đi tất cả node SBAR
    ở mọi độ sâu trong cây.
    """
    return _decode_ptb_tokens(_collect_leaves_no_sbar(tree))


def _has_direct_s_children(tree) -> bool:
    """
    Kiểm tra root S có chứa S / SINV là **child trực tiếp** không.
    Đây là dấu hiệu của cấu trúc phối hợp: (S (S₁ ...) (CC and) (S₂ ...))
 
    Phân biệt với _has_clause_node_anywhere: hàm đó tìm ở mọi độ sâu,
    còn hàm này chỉ nhìn một cấp để phát hiện đúng pattern S CC S.
    """
    from nltk import Tree
    return any(
        isinstance(child, Tree) and child.label() in ("S", "SINV")
        for child in tree
    )
 
 
def _has_sbar_anywhere(tree) -> bool:
    """
    Tìm kiếm đệ quy xem cây có chứa SBAR ở bất kỳ độ sâu nào không.
    Khác với _has_clause_node_anywhere: chỉ tìm SBAR, không tìm S.
    Dùng để phân biệt "câu phức có mệnh đề điều kiện" với "câu đơn".
    """
    from nltk import Tree
    for subtree in tree:
        if not isinstance(subtree, Tree):
            continue
        if subtree.label() == "SBAR":
            return True
        if _has_sbar_anywhere(subtree):
            return True
    return False
 
 
def _collect_clauses_from_tree(
    tree,
    clauses: List[str],
    depth: int,
    max_depth: int,
) -> None:
    """
    Đệ quy duyệt Penn Treebank constituency tree.
 
    ─────────────────────────────────────────────────────────────
    Root S (depth=0): phân biệt 3 trường hợp:
 
      [A] Câu đơn - không có S/SBAR con ở bất kỳ đâu:
              (S (NP ...) (VP ...))
          → append toàn câu.
 
      [B] Câu phối hợp - có S con TRỰC TIẾP (pattern S CC S):
              (S (S₁ ...) (CC and) (S₂ ...))
          → KHÔNG append full sentence (tránh trùng).
          → Chỉ đệ quy vào children để thu S₁ và S₂ riêng.
          Lý do: S₁ và S₂ là hai mệnh đề độc lập hoàn toàn,
          đây chính xác là điều đề bài muốn tách.
 
      [C] Câu phức - SBAR nằm sâu trong VP (không có S trực tiếp):
              (S (NP ...) (VP ... (SBAR (IN if) (S ...))))
          → Trích mệnh đề chính (bỏ SBAR) + đệ quy để thu SBAR.
          Lý do: cần giữ mệnh đề chính có nghĩa, rồi tách riêng
          phần điều kiện.
 
      [D] Hỗn hợp - vừa có S trực tiếp vừa có SBAR sâu:
          Ưu tiên [B]: recurse vào S con, mỗi S con tự xử lý SBAR của nó.
 
    SBAR (depth >= 1):
      → Giữ NGUYÊN toàn bộ SBAR làm một mệnh đề duy nhất.
      → KHÔNG parse sâu hơn vào bên trong SBAR.
      Lý do đối chiếu đề bài: "giữ nguyên tính toàn vẹn về mặt ngữ nghĩa".
      Ví dụ "if S₁ and S₂" là một điều kiện hoàn chỉnh; tách S₁, S₂ ra
      riêng phá vỡ ý nghĩa rằng CẢ HAI điều kiện phải cùng đúng.
 
    S / SINV (depth >= 1):
      → Nếu có SBAR bên trong: trích main + recurse.
      → Nếu không: append toàn bộ (mệnh đề đơn trong chuỗi phối hợp).
 
    Tham chiếu nhãn Penn Treebank:
      S    = Simple declarative clause
      SBAR = Clause introduced by a subordinating conjunction
      SINV = Inverted declarative sentence
      CC   = Coordinating conjunction (and, but, or, ...)
    """
    from nltk import Tree
 
    if depth > max_depth:
        return
 
    label = tree.label() if isinstance(tree, Tree) else None
 
    # ── Root S ──────────────────────────────────────────────────
    if depth == 0 and label == "S":
 
        has_direct_s = _has_direct_s_children(tree)   # pattern S CC S
        has_sbar     = _has_sbar_anywhere(tree)        # SBAR sâu trong VP
 
        # [A] Câu đơn thực sự
        if not has_direct_s and not has_sbar:
            clauses.append(_decode_ptb_tokens(tree.leaves()))
            return
 
        # [B] / [D] Có S con trực tiếp → recurse, không thêm full sentence
        if has_direct_s:
            for child in tree:
                _collect_clauses_from_tree(child, clauses, depth + 1, max_depth)
            return
 
        # [C] Chỉ có SBAR sâu (không có S trực tiếp)
        # → Trích mệnh đề chính (loại SBAR) + recurse để lấy SBAR
        main_text = _clean_clause_text(_extract_main_clause_excluding_sbar(tree))
        if main_text:
            clauses.append(main_text)
        for child in tree:
            _collect_clauses_from_tree(child, clauses, depth + 1, max_depth)
        return
 
    # ── SBAR ở mức con ──────────────────────────────────────────
    if label == "SBAR" and depth >= 1:
        # Giữ nguyên toàn bộ SBAR — không parse tiếp bên trong
        # Lý do: "if S₁ and S₂" là một điều kiện nguyên khối,
        # tách S₁/S₂ ra riêng phá vỡ tính toàn vẹn ngữ nghĩa (yêu cầu đề bài)
        text = _clean_clause_text(_decode_ptb_tokens(tree.leaves()))
        if text:
            clauses.append(text)
        return
 
    # ── S / SINV ở mức con (nằm trong chuỗi phối hợp) ──────────
    if label in ("S", "SINV") and depth >= 1:
        if _has_sbar_anywhere(tree):
            # S con chứa SBAR → tách mệnh đề chính + SBAR
            main_text = _clean_clause_text(_extract_main_clause_excluding_sbar(tree))
            if main_text:
                clauses.append(main_text)
            for child in tree:
                _collect_clauses_from_tree(child, clauses, depth + 1, max_depth)
        else:
            # S con đơn giản trong chuỗi phối hợp
            text = _clean_clause_text(_decode_ptb_tokens(tree.leaves()))
            if text:
                clauses.append(text)
        return
 
    # ── CC node: bỏ qua (chỉ là liên từ, không phải mệnh đề) ────
    if label == "CC":
        return
 
    # ── Các node khác (VP, NP, PP, ADVP, ...) ───────────────────
    if isinstance(tree, Tree):
        for child in tree:
            _collect_clauses_from_tree(child, clauses, depth + 1, max_depth)


def _decode_ptb_tokens(tokens: List[str]) -> str:
    """
    Ghép danh sách Penn Treebank tokens thành text đọc được.

    Benepar/NLTK trả về các token đã được PTB-encode khi gọi .leaves():
      -LRB-  →  (      (Left Round Bracket)
      -RRB-  →  )      (Right Round Bracket)
      -LSB-  →  [      (Left Square Bracket)
      -RSB-  →  ]      (Right Square Bracket)
      -LCB-  →  {      (Left Curly Bracket)
      -RCB-  →  }      (Right Curly Bracket)
      ``     →  "      (open double quote)
      ''     →  "      (close double quote)

    Nếu không decode, output sẽ chứa chuỗi như "-LRB- a -RRB-"
    thay vì "(a)" — điều này xảy ra với mọi ngoặc trong hợp đồng.
    """
    _PTB_MAP = {
        "-LRB-": "(", "-RRB-": ")",
        "-LSB-": "[", "-RSB-": "]",
        "-LCB-": "{", "-RCB-": "}",
        "``": '"',  "''": '"',
    }
    return " ".join(_PTB_MAP.get(t, t) for t in tokens)


def _clean_clause_text(text: str) -> str:
    """Làm sạch text của một mệnh đề."""
    # Xoá khoảng trắng thừa
    text = re.sub(r"\s+", " ", text).strip()
    # Xoá dấu phẩy/chấm phẩy đầu dòng
    text = re.sub(r"^[,;:\s]+", "", text)
    # Đảm bảo kết thúc bằng dấu câu
    if text and text[-1] not in ".!?":
        text = text + "."
    # Viết hoa chữ đầu
    if text:
        text = text[0].upper() + text[1:]
    return text


# ─────────────────────────────────────────────
# Post-processing: xử lý liệt kê (a), (b), (c)
# ─────────────────────────────────────────────

def postprocess_enumeration(clauses: List[str]) -> List[str]:
    """
    Tách các mệnh đề chứa liệt kê dạng (a) text; (b) text; (c) text
    thành các mệnh đề riêng biệt.
    """
    result = []
    for clause in clauses:
        if ENUM_PATTERN.search(clause):
            sub = _split_enumeration(clause)
            result.extend(sub)
        else:
            result.append(clause)
    return result


def postprocess_numbered_list(clauses: List[str]) -> List[str]:
    """
    Xử lý các câu dạng liệt kê số:
      "1.   Start a transaction..."
      "2.   The other party receives..."

    Chiến lược: nếu nhiều item số trong cùng 1 clause (hiếm, do paragraph-split),
    nhân bản preamble. Nếu mỗi item đứng riêng (phổ biến hơn), chỉ strip prefix số.

    Lưu ý: KHÔNG gộp các item riêng lẻ thành một block để tìm preamble —
    preamble (nếu có) phải nằm trong cùng chuỗi ký tự với item đầu tiên
    do quá trình paragraph-split đã tách riêng từng dòng.
    """
    result = []
    for clause in clauses:
        markers = list(NUMBERED_LIST_PATTERN.finditer(clause))
        if len(markers) < 2:
            # Câu đơn có prefix số → chỉ strip prefix, giữ nguyên nội dung
            stripped = NUMBERED_LIST_PATTERN.sub("", clause).strip()
            result.append(stripped if stripped else clause)
        else:
            # Nhiều item số trong cùng 1 clause → tách với preamble
            preamble = clause[: markers[0].start()].strip().rstrip(":")
            for i, m in enumerate(markers):
                start = m.end()  # bỏ "N.   " prefix
                end = markers[i + 1].start() if i + 1 < len(markers) else len(clause)
                segment = clause[start:end].strip().rstrip(";,")
                if preamble:
                    segment = preamble + " " + segment
                segment = _clean_clause_text(segment)
                if segment:
                    result.append(segment)
    return result


def _split_enumeration(clause: str) -> List[str]:
    """
    Tách 1 câu có liệt kê thành các phần riêng.
    Preamble được nhân bản và ghép vào ĐẦU MỖI item để đảm bảo
    từng mệnh đề tách ra vẫn độc lập về mặt ngữ nghĩa.

    Ví dụ:
        Input : "Party B must: (a) submit reports; (b) maintain records."
        Output: ["Party B must (a) submit reports.",
                 "Party B must (b) maintain records."]
    """
    # Tìm vị trí các marker (a), (b), ...
    markers = list(ENUM_PATTERN.finditer(clause))
    if len(markers) < 2:
        return [clause]

    parts = []
    # Preamble: phần trước marker đầu tiên (bỏ dấu ":" cuối nếu có)
    preamble = clause[: markers[0].start()].strip().rstrip(":")

    for i, m in enumerate(markers):
        start = m.start()
        end = markers[i + 1].start() if i + 1 < len(markers) else len(clause)
        segment = clause[start:end].strip().rstrip(";,")

        # Nhân bản preamble vào ĐẦU MỖI item (không chỉ item đầu tiên)
        # → mỗi mệnh đề đều có đủ ngữ cảnh để đứng độc lập
        if preamble:
            segment = preamble + " " + segment

        segment = _clean_clause_text(segment)
        if segment:
            parts.append(segment)

    return parts if parts else [clause]


# ─────────────────────────────────────────────
# Pipeline tổng thể
# ─────────────────────────────────────────────

def _clean_clauses(clauses: List[str]) -> List[str]:
    """Lọc và chuẩn hoá danh sách mệnh đề cuối cùng."""
    seen = set()
    result = []
    for c in clauses:
        c = _clean_clause_text(c)
        if len(c) < 5:  # quá ngắn, bỏ qua
            continue
        if c in seen:
            continue
        seen.add(c)
        result.append(c)
    return result


def segment_clauses(input_path: str, output_path: str) -> List[str]:
    """
    Pipeline chính:
      1. Đọc raw_contracts.txt
      2. Pre-process → danh sách câu thô
      3. Với mỗi câu: constituency parse → trích xuất mệnh đề
      4. Post-process liệt kê (a)/(b)/(c)
      5. Ghi output/clauses.txt

    Args:
        input_path:  đường dẫn tới input/raw_contracts.txt
        output_path: đường dẫn tới output/clauses.txt

    Returns:
        Danh sách tất cả các mệnh đề đã tách
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    # ── 1. Đọc input ──
    if not input_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {input_path}")

    logger.info("Đọc file: %s", input_path)
    raw_text = input_path.read_text(encoding="utf-8")

    if not raw_text.strip():
        raise ValueError("File input rỗng.")

    # ── 2. Pre-process ──
    sentences = preprocess_text(raw_text)
    logger.info("Tổng số câu cần xử lý: %d", len(sentences))

    # ── 3. Load NLP pipeline ──
    nlp = _get_nlp()

    # ── 4. Constituency parse + trích xuất mệnh đề ──
    all_clauses: List[str] = []
    for i, sentence in enumerate(sentences, 1):
        logger.debug("[%d/%d] Xử lý: %s", i, len(sentences), sentence[:80])
        try:
            clauses = extract_clauses_from_sentence(sentence, nlp)
            all_clauses.extend(clauses)
        except Exception as e:
            logger.warning("Lỗi khi xử lý câu %d: %s — giữ nguyên.", i, e)
            all_clauses.append(sentence.strip())

    logger.info("Sau constituency parsing: %d mệnh đề", len(all_clauses))

    # ── 5. Post-process liệt kê ──
    all_clauses = postprocess_enumeration(all_clauses)
    logger.info("Sau xử lý liệt kê (a)/(b)/(c): %d mệnh đề", len(all_clauses))

    all_clauses = postprocess_numbered_list(all_clauses)
    logger.info("Sau xử lý liệt kê số (1./2./...): %d mệnh đề", len(all_clauses))

    # ── 6. Lọc lần cuối ──
    all_clauses = _clean_clauses(all_clauses)
    logger.info("Sau lọc trùng: %d mệnh đề độc lập", len(all_clauses))

    # ── 7. Ghi output ──
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for clause in all_clauses:
            f.write(clause + "\n")

    logger.info("✅ Đã ghi %d mệnh đề vào: %s", len(all_clauses), output_path)
    return all_clauses


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Task 1.1 - Tách mệnh đề hợp đồng pháp lý (spaCy + benepar)"
    )
    parser.add_argument(
        "--input",
        default="input/raw_contracts.txt",
        help="Đường dẫn file input (default: input/raw_contracts.txt)",
    )
    parser.add_argument(
        "--output",
        default="output/clauses.txt",
        help="Đường dẫn file output (default: output/clauses.txt)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="In chi tiết từng bước xử lý",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    clauses = segment_clauses(args.input, args.output)

    print(f"\n{'='*60}")
    print(f"TỔNG KẾT: {len(clauses)} mệnh đề độc lập")
    print(f"{'='*60}")
    for idx, c in enumerate(clauses, 1):
        print(f"[{idx:03d}] {c}")