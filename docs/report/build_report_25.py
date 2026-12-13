"""Ráp báo cáo tổng hợp rút gọn (tối đa 25 trang) từ các chương Markdown trong docs/report/ban-25-trang/.

Chạy từ thư mục gốc của repo:

    python docs/report/build_report_25.py --pdf
    # -> docs/bao-cao/Bao_cao_tong_hop_Nhom3_IT3190.docx và .pdf

Bản này dùng lại trang bìa, style (Times New Roman 13, lề 3/2/2/2 cm), trích dẫn IEEE và bước xuất PDF của
build_report.py, nên định dạng giống bản đầy đủ. Khác biệt so với bản đầy đủ:
- nguồn là các chương đã cô đọng trong ban-25-trang/ (mỗi chương một file, đã có tiêu đề "# Chương N.");
- mục lục chỉ gồm hai cấp, không có danh mục hình, danh mục bảng và phụ lục;
- hình giữ thuộc tính kích thước của pandoc, ví dụ ![Hình 5.1. ...](đường/dẫn.png){width=80%};
- danh sách tài liệu tham khảo được ghi vào ban-25-trang/references.md (không ghi đè references.md của bản
  đầy đủ);
- Hình 5.1 là bản vẽ lại cho khổ A4 (figures/rf/importance_methods_ibm_compact.png); nếu số liệu trong
  results/rf_analysis/ thay đổi, chạy lại python docs/report/plot_report_25.py trước khi ráp.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_report as br  # noqa: E402

SRC = br.REPORT / "ban-25-trang"
br.OUT_NAME = "Bao_cao_tong_hop_Nhom3_IT3190"
br.REFS_MD = SRC / "references.md"

# (file, có sang trang mới trước tiêu đề hay không): danh mục viết tắt nằm cùng trang với tóm tắt.
FRONT = [("00-tom-tat.md", True), ("00-viet-tat.md", False)]
BODY = [
    "01-gioi-thieu.md",
    "02-tong-quan.md",
    "03-du-lieu-eda.md",
    "04-phuong-phap.md",
    "05-ket-qua.md",
    "06-he-thong.md",
    "07-ket-luan.md",
]

IMAGE = re.compile(r"^!\[(?P<alt>[^\]]*)\]\((?P<path>[^)\s]+)\)(?P<attr>\{[^}]*\})?\s*$")


def clean(path: Path) -> str:
    """Đổi đường dẫn hình sang đường dẫn tính từ gốc repo (giữ thuộc tính kích thước) và cảnh báo phần còn sót."""
    out: list[str] = []
    in_fence = False
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if br.FENCE.match(line):
            in_fence = not in_fence
        elif not in_fence:
            m = IMAGE.match(line)
            if m:
                target = (path.parent / m.group("path")).resolve()
                if not target.exists():
                    br.warn(f"{path.name}:{n}: thiếu hình {m.group('path')}")
                if not m.group("alt").strip():
                    br.warn(f"{path.name}:{n}: hình không có chú thích")
                line = f"![{m.group('alt')}]({br.repo_path(target)}){m.group('attr') or ''}"
            elif br.LEFTOVER.search(line):
                br.warn(f"{path.name}:{n}: còn đánh dấu cần xử lý: {line.strip()[:90]}")
        out.append(line)
    return "\n".join(out).strip() + "\n"


def build_markdown() -> str:
    chunks: list[str] = [br.title_page()]
    for name, new_page in FRONT:
        body = clean(SRC / name)
        first, _, rest = body.partition("\n")
        chunks.append(br.front_heading(first.lstrip("# ").strip().upper(), page_break_before=new_page) + rest)
    chunks.append(br.front_heading("MỤC LỤC")
                  + br.openxml(br.field_xml(r'TOC \o "1-2" \h \z \u', "Bấm Ctrl+A rồi F9 để cập nhật mục lục.")))
    # Tiêu đề chương không tự sang trang (xem make_reference_doc), nên phần nội dung bắt đầu ở trang mới bằng một
    # dấu ngắt trang.
    chunks.append(br.openxml('<w:p><w:r><w:br w:type="page"/></w:r></w:p>'))
    for name in BODY:
        p = SRC / name
        if p.exists():
            chunks.append(clean(p))
        else:
            br.warn(f"thiếu chương {name}")
    chunks.append("# Tài liệu tham khảo {#tai-lieu-tham-khao}\n\n::: {#refs}\n:::\n")
    return "\n\n".join(chunks)


_make_reference_doc = br.make_reference_doc


def make_reference_doc(pandoc: str, path: Path) -> None:
    """Style của bản đầy đủ, trừ hai điểm: chương mới không sang trang (bản rút gọn bị giới hạn số trang, nên
    tiêu đề chương chỉ cách đoạn trước 18 pt), và mục lục dùng giãn dòng đơn."""
    import docx
    from docx.enum.style import WD_STYLE_TYPE
    from docx.oxml.ns import qn
    from docx.shared import Pt

    _make_reference_doc(pandoc, path)
    doc = docx.Document(str(path))
    h1 = doc.styles["Heading 1"].paragraph_format
    h1.page_break_before = False
    h1.space_before = Pt(18)
    names = {s.name for s in doc.styles}
    for level, indent in ((1, 0), (2, 13)):
        name = f"toc {level}"
        st = doc.styles[name] if name in names else doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        # Word chỉ nhận đây là style mục lục dựng sẵn khi styleId là "TOC1", "TOC2" và style không đánh dấu
        # customStyle; nếu không, Word đổi tên style này và tự tạo style mục lục mặc định.
        st.element.set(qn("w:styleId"), f"TOC{level}")
        if st.element.get(qn("w:customStyle")) is not None:
            del st.element.attrib[qn("w:customStyle")]
        st.base_style = doc.styles["Normal"]
        st.font.bold = level == 1
        pf = st.paragraph_format
        pf.line_spacing = 1.15
        pf.space_before = Pt(0)
        pf.space_after = Pt(3 if level == 1 else 0)
        pf.left_indent = Pt(indent)
    doc.save(str(path))


_postprocess = br.postprocess
# Hàng tiêu đề đi cùng ít nhất hai hàng dữ liệu đầu: bảng dài không mở đầu cuối trang bằng đúng một hàng. Giữ trọn
# cả bảng dài thì để lại nửa trang trống trước mỗi bảng, tốn trang của bản giới hạn 25 trang.
KEEP_HEAD = 3


def postprocess(docx_path: Path) -> None:
    """Hậu xử lý của bản đầy đủ, thêm hai điểm cho bản rút gọn: KEEP_HEAD hàng đầu của bảng đi cùng nhau, và đoạn
    văn ngay sau bảng cách viền bảng 6 pt."""
    import docx
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    _postprocess(docx_path)
    doc = docx.Document(str(docx_path))

    def p_pr_of(p):
        p_pr = p.find(qn("w:pPr"))
        if p_pr is None:
            p_pr = OxmlElement("w:pPr")
            p.insert(0, p_pr)
        return p_pr

    for tbl in doc.element.body.iter(qn("w:tbl")):
        rows = list(tbl.iter(qn("w:tr")))
        if len(rows) > KEEP_HEAD:
            for tr in rows[:KEEP_HEAD - 1]:
                for p in tr.iter(qn("w:p")):
                    p_pr = p_pr_of(p)
                    if p_pr.find(qn("w:keepNext")) is None:
                        p_pr.insert(1 if p_pr.find(qn("w:pStyle")) is not None else 0, OxmlElement("w:keepNext"))
        nxt = tbl.getnext()
        if nxt is not None and nxt.tag == qn("w:p"):
            p_pr = p_pr_of(nxt)
            spacing = p_pr.find(qn("w:spacing"))
            if spacing is None:
                spacing = OxmlElement("w:spacing")
                # Thứ tự phần tử trong w:pPr do schema quy định: w:spacing đứng sau keepNext/keepLines/
                # pageBreakBefore/... và trước w:ind/w:jc; chèn ngay trước phần tử đầu tiên phải đứng sau nó.
                after = {qn(t) for t in ("w:ind", "w:contextualSpacing", "w:mirrorIndents", "w:suppressOverlap",
                                         "w:jc", "w:textDirection", "w:textAlignment", "w:textboxTightWrap",
                                         "w:outlineLvl", "w:divId", "w:cnfStyle", "w:rPr", "w:sectPr",
                                         "w:pPrChange")}
                anchor = next((c for c in p_pr if c.tag in after), None)
                if anchor is None:
                    p_pr.append(spacing)
                else:
                    anchor.addprevious(spacing)
            spacing.set(qn("w:before"), "120")
    doc.save(str(docx_path))


br.build_markdown = build_markdown
br.make_reference_doc = make_reference_doc
br.postprocess = postprocess

if __name__ == "__main__":
    br.main()
