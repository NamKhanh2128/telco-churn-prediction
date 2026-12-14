"""Ráp báo cáo cuối kì (.docx, tùy chọn .pdf) từ các chương Markdown trong docs/report/.

Chạy từ thư mục gốc của repo:

    python docs/report/build_report.py           # -> docs/bao-cao/Bao_cao_cuoi_ki_Nhom3_IT3190.docx
    python docs/report/build_report.py --pdf     # cập nhật mục lục bằng Word và xuất thêm .pdf (Windows)

Cần pandoc >= 3.0 (cài pandoc, hoặc `pip install pypandoc_binary`; có thể chỉ đường dẫn bằng
--pandoc hoặc biến môi trường PANDOC) và python-docx. Bản .pdf và mục lục có số trang cần Microsoft
Word (pywin32); không có Word thì mở file .docx, bấm Ctrl+A rồi F9 để cập nhật mục lục.

Những gì script làm với mỗi chương (file nguồn không bị sửa):
- bỏ các dòng trích dẫn khối ("> Phụ trách: ...") ngay dưới tiêu đề, bỏ mục "## Nguồn trích dẫn của
  mục" (nếu còn) và các thẻ nguồn kiểu "(§7)" dùng để đối chiếu số liệu với
  reports/results_snapshot.md (kể cả thẻ nằm vắt qua hai dòng của một đoạn);
- các mục 4.x, 5.x, 7.x được đặt dưới tiêu đề chương 4, 5, 7 (hạ một bậc tiêu đề);
- đường dẫn hình được đổi sang đường dẫn tính từ gốc repo (file .docx không chứa đường dẫn của máy
  build), chú thích in nghiêng lặp lại dưới hình bị bỏ
  (pandoc đã lấy chú thích từ alt text);
- trích dẫn [@key] được pandoc --citeproc đánh số theo IEEE từ references.bib + ieee.csl, và danh
  sách tài liệu tham khảo được ghi lại vào docs/report/references.md.
"""

from __future__ import annotations

import argparse
import html
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs" / "report"
OUT_DIR = ROOT / "docs" / "bao-cao"
OUT_NAME = "Bao_cao_cuoi_ki_Nhom3_IT3190"
BIB = REPORT / "references.bib"
CSL = REPORT / "ieee.csl"
REFS_MD = REPORT / "references.md"

FRONT = ["00-tom-tat.md", "00-viet-tat.md"]
# (tiêu đề chương, [file]) — tiêu đề None nghĩa là file đã có tiêu đề "# Chương N. ..." của nó.
BODY = [
    (None, ["01-gioi-thieu.md"]),
    (None, ["02-tong-quan.md"]),
    (None, ["03-du-lieu-eda.md"]),
    ("Chương 4. Phương pháp", ["04-1-tien-xu-ly.md", "04-2-random-forest.md",
                               "04-3-dt-knn-svm.md", "04-4-danh-gia-nguong.md"]),
    ("Chương 5. Kết quả thực nghiệm", ["05-1-so-sanh-mo-hinh.md", "05-2-phan-tich-rf-ablation.md",
                                       "05-3-nguong-chi-phi.md", "05-4-ba-dataset.md"]),
    (None, ["06-he-thong.md"]),
    ("Chương 7. Kết luận", ["07-1-ket-luan.md", "07-2-han-che.md"]),
]
APPENDIX = [("Phụ lục A. Từ điển dữ liệu", ROOT / "docs" / "data_dictionary.md")]

TITLE_LINES = [
    ("ĐẠI HỌC BÁCH KHOA HÀ NỘI", 14, True),
    ("TRƯỜNG CÔNG NGHỆ THÔNG TIN VÀ TRUYỀN THÔNG", 14, True),
    ("", 13, False),
    ("", 13, False),
    ("BÁO CÁO BÀI TẬP LỚN", 22, True),
    ("Học phần: Nhập môn Học máy và Khai phá dữ liệu (IT3190)", 14, False),
    ("Mã lớp: 171145 · Học kỳ: 20261 · Nhóm 3", 14, False),
    ("", 13, False),
    ("DỰ ĐOÁN KHẢ NĂNG KHÁCH HÀNG RỜI BỎ DỊCH VỤ VIỄN THÔNG", 18, True),
    ("Random Forest và so sánh với Decision Tree, KNN, SVM trên ba bộ dữ liệu", 14, False),
    ("", 13, False),
]
MEMBERS = [
    ("Nguyễn Đức Nam Khánh (nhóm trưởng)", "20235755",
     "Điều phối nhóm; mô hình Random Forest, tổ chức thực nghiệm và đánh giá"),
    ("Lê Hải Anh", "20236019", "Xây dựng hệ thống demo, tổng hợp báo cáo và slide"),
    ("Quách Nguyễn Quỳnh Anh", "20236020", "Thu thập và phân tích dữ liệu, tìm hiểu tài liệu liên quan"),
    ("Mai Thùy Linh", "20236039", "Cài đặt và đánh giá các mô hình Decision Tree, KNN, SVM"),
    ("Nguyễn Nhật Linh", "20236040", "Đánh giá mô hình, chọn ngưỡng quyết định theo chi phí"),
]
TITLE_FOOTER = [
    "Mã nguồn: https://github.com/NamKhanh2128/telco-churn-prediction (tag v1.0-results)",
    "Kết quả thực nghiệm: https://github.com/NamKhanh2128/telco-churn-prediction/blob/v1.0-results/reports/results_snapshot.md",
    "Hà Nội, tháng 12 năm 2026",
]

IMAGE = re.compile(r'^!\[(?P<alt>[^\]]*)\]\((?P<path>[^)\s]+)(?P<title>\s+"[^"]*")?\)\s*(\{[^}]*\})?\s*$')
ITALIC_CAPTION = re.compile(r"^\s*([*_])(?P<text>(Hình|Figure)\s+\d+[.\d]*.*?)\1\s*$")
SOURCE_TAG = re.compile(r"\s?\((?:[^()]*?)§\s*\d+[^()]*\)")
SNAPSHOT_REF = re.compile(r"\s*\(\s*snapshot[^()]*\)", re.IGNORECASE)
HEADING = re.compile(r"^(#{1,6})(\s+.*)$")
FENCE = re.compile(r"^\s*(```|~~~)")
LEFTOVER = re.compile(r"TODO|\[cần trích dẫn\]|\[chờ|\([Cc]hờ|Bản nháp|<điền|§")
# "Bảng 5.1." trong các chương, "Bảng A.1." trong phụ lục.
TABLE_CAPTION = re.compile(r"^(Bảng|Table)\s+(?:\d+|[A-Z])\.\d+\.")

warnings: list[str] = []


def warn(msg: str) -> None:
    warnings.append(msg)
    print(f"  ! {msg}")


# ---------------------------------------------------------------- pandoc

def find_pandoc(cli: str | None) -> str:
    for cand in (cli, os.environ.get("PANDOC"), shutil.which("pandoc")):
        if cand and Path(cand).exists():
            return str(cand)
        if cand and shutil.which(cand):
            return shutil.which(cand)
    try:
        import pypandoc  # type: ignore

        return pypandoc.get_pandoc_path()
    except Exception:
        pass
    sys.exit("Không tìm thấy pandoc: cài pandoc hoặc `pip install pypandoc_binary`, hoặc dùng --pandoc.")


def repo_path(p: Path) -> str:
    """Đường dẫn của p tính từ gốc repo (nếu p nằm trong repo)."""
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.resolve().as_posix()


def run_pandoc(pandoc: str, args: list[str], cwd: Path) -> str:
    proc = subprocess.run([pandoc, *args], cwd=cwd, capture_output=True, text=True, encoding="utf-8")
    if proc.stderr.strip():
        for line in proc.stderr.strip().splitlines():
            warn(f"pandoc: {line}")
    if proc.returncode != 0:
        sys.exit(f"pandoc lỗi (mã {proc.returncode}).")
    return proc.stdout


# ---------------------------------------------------------------- markdown

def strip_source_tags(text: str) -> str:
    """Bỏ thẻ nguồn "(§N)" và "(snapshot ...)" theo từng đoạn (ngoài khối code), để thẻ nằm vắt qua
    hai dòng của cùng một đoạn cũng bị bỏ."""
    out: list[str] = []
    para: list[str] = []
    in_fence = False

    def flush() -> None:
        if para:
            joined = SNAPSHOT_REF.sub("", SOURCE_TAG.sub("", "\n".join(para)))
            out.extend(joined.split("\n"))
            para.clear()

    for line in text.split("\n"):
        if FENCE.match(line):
            flush()
            in_fence = not in_fence
            out.append(line)
        elif in_fence:
            out.append(line)
        elif not line.strip():
            flush()
            out.append(line)
        else:
            para.append(line)
    flush()
    return "\n".join(out)


def clean_chapter(path: Path, shift: int) -> str:
    """Đọc một chương và trả về Markdown đã làm sạch (xem docstring của module)."""
    text = path.read_text(encoding="utf-8")
    # Mục nguồn trích dẫn tạm của từng chương: đã gộp vào references.bib.
    text = re.split(r"^##\s+Nguồn trích dẫn của mục.*$", text, maxsplit=1, flags=re.MULTILINE)[0]
    lines = text.splitlines()
    out: list[str] = []
    in_fence = False
    seen_title = False
    skipping_header = False
    i = 0
    while i < len(lines):
        line = lines[i]
        if FENCE.match(line):
            in_fence = not in_fence
            out.append(line)
            i += 1
            continue
        if in_fence:
            out.append(line)
            i += 1
            continue
        m = HEADING.match(line)
        if m:
            level = len(m.group(1))
            if level == 1 and not seen_title:
                seen_title = True
                skipping_header = True
            out.append("#" * min(6, level + shift) + m.group(2))
            i += 1
            continue
        if skipping_header:
            if not line.strip():
                out.append(line)
                i += 1
                continue
            if line.lstrip().startswith(">"):
                i += 1
                continue
            skipping_header = False
        img = IMAGE.match(line)
        if img:
            alt = img.group("alt").strip()
            rel = img.group("path")
            target = (path.parent / rel).resolve()
            if not target.exists():
                warn(f"{path.name}: thiếu hình {rel}")
            # Chú thích in nghiêng ngay dưới hình là bản lặp của alt text.
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and ITALIC_CAPTION.match(lines[j]):
                caption = ITALIC_CAPTION.match(lines[j]).group("text").strip()
                if len(caption) > len(alt):
                    alt = caption
                del lines[j]
            if not alt:
                warn(f"{path.name}: hình {rel} không có chú thích")
            # Đường dẫn tính từ gốc repo (pandoc chạy ở ROOT): pandoc ghi đường dẫn này vào file .docx,
            # nên không dùng đường dẫn tuyệt đối của máy đang build.
            out.append(f"![{alt}]({repo_path(target)})")
            i += 1
            continue
        line = SOURCE_TAG.sub("", line)
        line = SNAPSHOT_REF.sub("", line)
        out.append(line)
        i += 1
    cleaned = strip_source_tags("\n".join(out).strip()) + "\n"
    for n, line in enumerate(cleaned.splitlines(), 1):
        if LEFTOVER.search(line):
            warn(f"{path.name}:{n}: còn đánh dấu cần xử lý: {line.strip()[:90]}")
    return cleaned


def openxml(xml: str) -> str:
    return f"\n```{{=openxml}}\n{xml}\n```\n"


def para_xml(text: str, size_pt: int, bold: bool, align: str = "center", space_after: int = 120,
             page_break_before: bool = False) -> str:
    half = size_pt * 2
    b = "<w:b/>" if bold else ""
    run = (f'<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" '
           f'w:cs="Times New Roman"/>{b}<w:sz w:val="{half}"/><w:szCs w:val="{half}"/></w:rPr>'
           f'<w:t xml:space="preserve">{html.escape(text)}</w:t></w:r>') if text else ""
    brk = "<w:pageBreakBefore/>" if page_break_before else ""
    return (f'<w:p><w:pPr>{brk}<w:jc w:val="{align}"/><w:spacing w:after="{space_after}"/></w:pPr>'
            f"{run}</w:p>")


def field_xml(instr: str, placeholder: str) -> str:
    # Đoạn chứa field rất thấp (1 pt): phần kết thúc field mà Word để lại sau danh sách sẽ không
    # đẩy sang một trang trắng.
    tiny = '<w:pPr><w:spacing w:before="0" w:after="0" w:line="20" w:lineRule="exact"/></w:pPr>'
    return (f'<w:p>{tiny}<w:r><w:fldChar w:fldCharType="begin" w:dirty="true"/></w:r>'
            f'<w:r><w:instrText xml:space="preserve"> {instr} </w:instrText></w:r>'
            '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
            f"<w:r><w:t>{html.escape(placeholder)}</w:t></w:r>"
            '<w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>')


def front_heading(text: str, page_break_before: bool = True) -> str:
    """Tiêu đề phần đầu (không vào mục lục): in đậm, căn giữa, cỡ 16, sang trang mới."""
    return openxml(para_xml(text, 16, True, space_after=240, page_break_before=page_break_before))


def title_page() -> str:
    parts = [para_xml(t, s, b) for t, s, b in TITLE_LINES]
    rows = "\n".join(f"| {i} | {name} | {mssv} | {task} |" for i, (name, mssv, task) in enumerate(MEMBERS, 1))
    table = ("\n**Thành viên nhóm**\n\n| STT | Họ và tên | MSSV | Nhiệm vụ |\n|---:|---|---|---|\n"
             f"{rows}\n")
    footer = "".join(para_xml(t, 13, False) for t in ["", *TITLE_FOOTER])
    return openxml("".join(parts)) + table + openxml(footer)


def build_markdown() -> str:
    chunks: list[str] = [title_page()]
    for name in FRONT:
        p = REPORT / name
        if p.exists():
            body = clean_chapter(p, 0)
            # Phần đầu dùng tiêu đề riêng, không đánh vào mục lục.
            first, _, rest = body.partition("\n")
            chunks.append(front_heading(first.lstrip("# ").strip().upper()) + rest)
        else:
            warn(f"thiếu {name} (phần đầu)")
    chunks.append(front_heading("MỤC LỤC")
                  + openxml(field_xml(r'TOC \o "1-3" \h \z \u', "Bấm Ctrl+A rồi F9 để cập nhật mục lục.")))
    chunks.append(front_heading("DANH MỤC HÌNH")
                  + openxml(field_xml(r'TOC \h \z \t "Image Caption,1"', "Bấm F9 để cập nhật."))
                  + front_heading("DANH MỤC BẢNG")
                  + openxml(field_xml(r'TOC \h \z \t "Table Caption,1"', "Bấm F9 để cập nhật.")))
    for chapter_title, files in BODY:
        shift = 0
        if chapter_title:
            chunks.append(f"# {chapter_title}\n")
            shift = 1
        for name in files:
            p = REPORT / name
            if not p.exists():
                warn(f"thiếu chương {name}")
                continue
            chunks.append(clean_chapter(p, shift))
    chunks.append("# Tài liệu tham khảo {#tai-lieu-tham-khao}\n\n::: {#refs}\n:::\n")
    for title, p in APPENDIX:
        if p.exists():
            # Tiêu đề phụ lục thay cho tiêu đề cấp 1 của file; các mục "## A.1." giữ cấp 2 như mục của chương.
            _, _, body = clean_chapter(p, 0).partition("\n")
            chunks.append(f"# {title}\n\n{body}")
        else:
            warn(f"thiếu phụ lục {p.name}")
    return "\n\n".join(chunks)


# ---------------------------------------------------------------- reference.docx

def make_reference_doc(pandoc: str, path: Path) -> None:
    import docx
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    data = subprocess.run([pandoc, "--print-default-data-file", "reference.docx"], capture_output=True)
    path.write_bytes(data.stdout)
    doc = docx.Document(str(path))

    def set_font(style, size=None, bold=None, italic=None, color_black=True):
        style.font.name = "Times New Roman"
        rpr = style.element.get_or_add_rPr()
        fonts = rpr.find(qn("w:rFonts"))
        if fonts is None:
            fonts = OxmlElement("w:rFonts")
            rpr.insert(0, fonts)
        for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            fonts.set(qn(attr), "Times New Roman")
        for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            if fonts.get(qn(attr)) is not None:
                del fonts.attrib[qn(attr)]
        if size:
            style.font.size = Pt(size)
        if bold is not None:
            style.font.bold = bold
        if italic is not None:
            style.font.italic = italic
        if color_black:
            style.font.color.rgb = RGBColor(0, 0, 0)

    styles = doc.styles
    for name in ("Normal", "Body Text", "First Paragraph", "Compact", "Block Text"):
        if name in [s.name for s in styles]:
            st = styles[name]
            set_font(st, 13 if name != "Compact" else 12)
            pf = st.paragraph_format
            pf.line_spacing = 1.3 if name != "Compact" else 1.1
            pf.space_after = Pt(6 if name != "Compact" else 2)
            pf.space_before = Pt(0)
            if name in ("Body Text", "First Paragraph"):
                pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            elif name == "Compact":  # ô bảng và danh sách ngắn: căn trái để chữ không bị giãn
                pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for level, size in ((1, 16), (2, 14), (3, 13), (4, 13)):
        st = styles[f"Heading {level}"]
        set_font(st, size, bold=True, italic=(level == 4))
        st.paragraph_format.space_before = Pt(12 if level > 1 else 0)
        st.paragraph_format.space_after = Pt(6)
        st.paragraph_format.keep_with_next = True
        if level == 1:
            st.paragraph_format.page_break_before = True
    for name in ("Image Caption", "Table Caption"):
        st = styles[name]
        set_font(st, 12, bold=False, italic=True)
        st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        st.paragraph_format.space_after = Pt(8)
        # Chú thích dài không bị tách qua hai trang.
        st.paragraph_format.keep_together = True
        if name == "Table Caption":
            st.paragraph_format.keep_with_next = True
    for name in ("Captioned Figure", "Figure"):
        if name in [s.name for s in styles]:
            styles[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            styles[name].paragraph_format.keep_with_next = True
    if "Hyperlink" in [s.name for s in styles]:
        styles["Hyperlink"].font.color.rgb = RGBColor(0x1F, 0x3A, 0x93)

    # Kẻ khung cho mọi bảng (style "Table" của pandoc).
    table_style = styles["Table"]
    tblpr = table_style.element.find(qn("w:tblPr"))
    if tblpr is None:
        tblpr = OxmlElement("w:tblPr")
        table_style.element.append(tblpr)
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "808080")
        borders.append(el)
    old = tblpr.find(qn("w:tblBorders"))
    if old is not None:
        tblpr.remove(old)
    tblpr.append(borders)

    for section in doc.sections:
        section.page_width, section.page_height = Cm(21.0), Cm(29.7)
        section.left_margin, section.right_margin = Cm(3.0), Cm(2.0)
        section.top_margin, section.bottom_margin = Cm(2.0), Cm(2.0)
        footer = section.footer
        p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
        p.text = ""
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fld = OxmlElement("w:fldSimple")
        fld.set(qn("w:instr"), "PAGE")
        p._p.append(fld)
    doc.save(str(path))


# ---------------------------------------------------------------- post-processing

def postprocess(docx_path: Path) -> None:
    import docx
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    doc = docx.Document(str(docx_path))
    # pandoc để bảng ở độ rộng "auto" (co theo nội dung), nhiều bảng hẹp hơn lề và tiêu đề cột bị ngắt
    # thành nhiều dòng: cho mọi bảng rộng hết lề, Word vẫn tự chia độ rộng cột theo nội dung.
    for tbl in doc.element.body.iter(qn("w:tbl")):
        tbl_w = tbl.find(qn("w:tblPr")).find(qn("w:tblW"))
        if tbl_w is not None:
            tbl_w.set(qn("w:type"), "pct")
            tbl_w.set(qn("w:w"), "5000")
        # Không cho một hàng bảng bị ngắt sang trang sau (w:cantSplit); hàng tiêu đề giữ cùng trang với
        # hàng dữ liệu đầu tiên (keepNext), để chú thích và tiêu đề bảng không bị bỏ lại cuối trang.
        # Bảng ngắn (tối đa 6 hàng) giữ trọn trên một trang; hàng cuối không nằm một mình ở trang sau.
        rows = list(tbl.iter(qn("w:tr")))
        for i, tr in enumerate(rows):
            tr_pr = tr.find(qn("w:trPr"))
            if tr_pr is None:
                tr_pr = OxmlElement("w:trPr")
                tr.insert(0, tr_pr)
            if tr_pr.find(qn("w:cantSplit")) is None:
                tr_pr.append(OxmlElement("w:cantSplit"))
            keep = (len(rows) <= 6 and i < len(rows) - 1) or i == len(rows) - 2
            if tr_pr.find(qn("w:tblHeader")) is None and not keep:
                continue
            for p in tr.iter(qn("w:p")):
                p_pr = p.find(qn("w:pPr"))
                if p_pr is None:
                    p_pr = OxmlElement("w:pPr")
                    p.insert(0, p_pr)
                if p_pr.find(qn("w:keepNext")) is None:
                    p_pr.insert(1 if p_pr.find(qn("w:pStyle")) is not None else 0, OxmlElement("w:keepNext"))
    # Chú thích bảng "**Bảng 5.1.** ..." -> style Table Caption (để vào danh mục bảng).
    n_tables = 0
    for p in doc.paragraphs:
        if TABLE_CAPTION.match(p.text.strip()) and p.style.name in ("Body Text", "First Paragraph", "Normal"):
            p.style = doc.styles["Table Caption"]
            n_tables += 1
    # Văn bản là tiếng Việt (citeproc chạy với en-US để giữ định dạng IEEE gốc).
    rpr_default = doc.styles.element.find(qn("w:docDefaults"))
    if rpr_default is not None:
        for lang in rpr_default.iter(qn("w:lang")):
            lang.set(qn("w:val"), "vi-VN")
    doc.core_properties.language = "vi-VN"
    doc.save(str(docx_path))
    print(f"  chú thích bảng: {n_tables}")


def word_update(docx_path: Path, pdf_path: Path | None) -> bool:
    try:
        import win32com.client  # type: ignore
    except ImportError:
        warn("không có pywin32/Word: mở file .docx rồi bấm Ctrl+A, F9 để cập nhật mục lục")
        return False
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        doc = word.Documents.Open(str(docx_path.resolve()))
        doc.Fields.Update()
        for toc in doc.TablesOfContents:
            toc.Update()
        doc.Save()
        if pdf_path is not None:
            doc.ExportAsFixedFormat(str(pdf_path.resolve()), 17)  # 17 = wdExportFormatPDF
        pages = doc.ComputeStatistics(2)  # 2 = wdStatisticPages
        doc.Close(False)
        print(f"  số trang: {pages}")
    finally:
        word.Quit()
    return True


def write_references_md(pandoc: str, md_path: Path, workdir: Path) -> None:
    # --mathjax: chỉ cần danh sách tài liệu, nên để công thức ở dạng TeX thay vì để pandoc cố chuyển
    # sang HTML (và báo cảnh báo thừa).
    out = run_pandoc(pandoc, [str(md_path), "--citeproc", f"--bibliography={BIB}", f"--csl={CSL}",
                              "-M", "lang=en-US", "-t", "html", "--mathjax", "--wrap=none"], workdir)
    # ieee.csl đặt số thứ tự và nội dung vào hai div con của mỗi csl-entry.
    entries = re.findall(r'<div class="csl-left-margin">(.*?)</div>\s*<div class="csl-right-inline">(.*?)</div>',
                         out, re.S)
    lines = []
    for num, text in entries:
        e = f"{num.strip()} {text}"
        e = re.sub(r"<(em|i)>(.*?)</\1>", r"*\2*", e, flags=re.S)
        e = re.sub(r"<[^>]+>", "", e)
        lines.append(" ".join(html.unescape(e).split()))
    header = ("# Tài liệu tham khảo\n\n"
              "> File này được sinh bởi `python docs/report/build_report.py` từ `references.bib` "
              "(kiểu IEEE, đánh số theo thứ tự trích dẫn đầu tiên trong báo cáo). Không sửa tay: "
              "thêm hoặc sửa nguồn trong `references.bib`, trích dẫn trong chương bằng `[@key]`.\n\n")
    REFS_MD.write_text(header + "\n".join(f"{line}  " for line in lines) + "\n", encoding="utf-8")
    print(f"  {len(lines)} tài liệu tham khảo -> {REFS_MD.relative_to(ROOT)}")


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pandoc", help="đường dẫn pandoc")
    ap.add_argument("--pdf", action="store_true", help="cập nhật mục lục bằng Word và xuất .pdf")
    ap.add_argument("--no-word", action="store_true", help="không mở Word để cập nhật mục lục")
    ap.add_argument("--out", default=str(OUT_DIR / f"{OUT_NAME}.docx"))
    args = ap.parse_args()

    pandoc = find_pandoc(args.pandoc)
    out_docx = Path(args.out)
    out_docx.parent.mkdir(parents=True, exist_ok=True)
    print(f"pandoc: {pandoc}")

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        md = tmpdir / "bao_cao.md"
        md.write_text(build_markdown(), encoding="utf-8")
        ref = tmpdir / "reference.docx"
        make_reference_doc(pandoc, ref)
        cite = []
        if BIB.exists() and CSL.exists():
            # Đường dẫn tương đối: pandoc chép giá trị của --bibliography/--csl vào thuộc tính của .docx.
            cite = ["--citeproc", f"--bibliography={repo_path(BIB)}", f"--csl={repo_path(CSL)}",
                    "-M", "link-citations=true"]
        else:
            warn("thiếu references.bib hoặc ieee.csl: trích dẫn [@key] sẽ giữ nguyên")
        # Chạy ở gốc repo để đường dẫn hình (tương đối, xem clean_chapter) tìm được.
        run_pandoc(pandoc, [str(md), "-f", "markdown", "-t", "docx", f"--reference-doc={ref}",
                            "--columns=1000", "-M", "lang=en-US", "-o", str(out_docx.resolve()), *cite],
                   ROOT)
        postprocess(out_docx)
        if cite:
            write_references_md(pandoc, md, tmpdir)
        if os.environ.get("KEEP_MD"):
            shutil.copy(md, out_docx.with_suffix(".md"))
    print(f"-> {out_docx.relative_to(ROOT) if out_docx.is_relative_to(ROOT) else out_docx}")
    if not args.no_word and (args.pdf or sys.platform == "win32"):
        pdf = out_docx.with_suffix(".pdf") if args.pdf else None
        if word_update(out_docx, pdf) and pdf:
            print(f"-> {pdf.relative_to(ROOT) if pdf.is_relative_to(ROOT) else pdf}")
    if warnings:
        print(f"{len(warnings)} cảnh báo (xem dòng '!').")


if __name__ == "__main__":
    main()
