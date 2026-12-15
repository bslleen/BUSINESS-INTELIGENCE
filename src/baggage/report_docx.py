"""report/rapport.docx: pandoc does the conversion, python-docx adds the title page and the styles."""

from __future__ import annotations

from pathlib import Path

BLUE, HEADER_FILL, GREY = "1F5FB0", "E8F0FB", "C8C8C8"
FONT = "Cambria"
MARGIN_CM, TEXT_W_CM, MAX_H_CM = 2.4, 16.2, 19.0       # A4 page


def export_docx(md: Path, out: Path) -> None:
    import pypandoc
    from docx import Document

    from .report import REPORT_DIR

    pypandoc.convert_file(str(md), "docx", format="markdown", outputfile=str(out), extra_args=[
        "--toc", "--toc-depth=2", "--number-sections", "--metadata=toc-title:Table des matières",
        f"--resource-path={md.parent}", f"--lua-filter={REPORT_DIR / 'filter.lua'}"])
    doc = Document(str(out))
    _page(doc)
    _styles(doc)
    _title_page(doc, read_metadata(md))
    _contents(doc)
    _tables(doc)
    _images(doc)
    doc.save(str(out))


def read_metadata(md: Path) -> dict[str, str]:
    import yaml

    return yaml.safe_load(md.read_text(encoding="utf-8").split("---\n")[1])


def _element(tag: str, **attributes: str):
    """_element("w:shd", val="clear") -> <w:shd w:val="clear"/>"""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    e = OxmlElement(tag)
    for name, value in attributes.items():
        e.set(qn(f"w:{name}"), value)
    return e


def _page(doc) -> None:
    """A4, page number at the bottom except on the title page."""
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Cm

    s = doc.sections[0]
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(MARGIN_CM)
    s.different_first_page_header_footer = True
    p = s.footer.paragraphs[0] if s.footer.paragraphs else s.footer.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = _element("w:fldSimple", instr="PAGE")
    p._p.append(field)


def _styles(doc) -> None:
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor

    for style in doc.styles:
        rpr = style.element.find(qn("w:rPr"))
        fonts = rpr.find(qn("w:rFonts")) if rpr is not None else None
        if fonts is not None and "Verbatim" not in style.name:
            rpr.remove(fonts)                                   # every style inherits the font of the defaults
    defaults = doc.styles.element.find(qn("w:docDefaults")).find(qn("w:rPrDefault")).find(qn("w:rPr"))
    for tag in ("w:rFonts", "w:lang"):
        old = defaults.find(qn(tag))
        if old is not None:
            defaults.remove(old)
    defaults.insert(0, _element("w:rFonts", ascii=FONT, hAnsi=FONT, cs=FONT, eastAsia=FONT))
    defaults.append(_element("w:lang", val="fr-FR", eastAsia="fr-FR", bidi="ar-SA"))

    names = {s.name: s for s in doc.styles}
    for name, size in (("Heading 1", 18), ("Heading 2", 13.5), ("TOC Heading", 18)):
        f = names[name].font
        f.size, f.bold = Pt(size), True
        f.color.rgb = RGBColor.from_string(BLUE)
        color = names[name].element.rPr.find(qn("w:color"))      # a theme colour would win over ours
        for key in [k for k in color.attrib if "theme" in k]:
            del color.attrib[key]
        names[name].paragraph_format.keep_with_next = True
        if f"{name} Char" in names:                              # the linked style, read by some viewers
            names[f"{name} Char"].element.rPr.replace(names[f"{name} Char"].element.rPr.find(qn("w:color")), _element("w:color", val=BLUE))
    for name in ("Body Text", "First Paragraph"):
        names[name].font.size = Pt(11)
        names[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for name in ("Table Caption", "Image Caption"):
        f = names[name].font
        f.size, f.italic, f.color.rgb = Pt(9.5), False, RGBColor(70, 70, 70)
        names[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    names["Table Caption"].paragraph_format.keep_with_next = True
    for level in doc.part.numbering_part.element.iter(qn("w:lvl")):     # plain bullets, no Symbol font needed
        if level.find(qn("w:numFmt")).get(qn("w:val")) == "bullet":
            level.find(qn("w:lvlText")).set(qn("w:val"), "•")
            rpr = level.find(qn("w:rPr"))
            if rpr is not None:
                level.remove(rpr)


def _title_page(doc, meta: dict[str, str]) -> None:
    """Replaces pandoc's title block by a full page."""
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
    from docx.shared import Pt, RGBColor

    for p in list(doc.paragraphs[:6]):
        if p.style.name in ("Title", "Subtitle", "Author", "Date"):
            p._p.getparent().remove(p._p)
    anchor = doc.element.body[0]
    lines = [  # text, size, bold, blue, space before (pt)
        (meta["university"], 14, True, False, 30), (meta["department"], 12, False, False, 6),
        (f"{meta['subtitle']} · Module {meta['module']}", 12, False, False, 120),
        (meta["title"], 24, True, True, 24),
        ("Réalisé par", 11, False, False, 120), (meta["author"], 13, True, False, 4),
        ("Enseignant", 11, False, False, 24), (meta["teacher"], 13, True, False, 4)]
    for text, size, bold, blue, before in lines:
        p = doc.add_paragraph(style="Normal")
        anchor.addprevious(p._p)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(before), Pt(0)
        run = p.add_run(text)
        run.font.size, run.font.bold = Pt(size), bold
        if blue:
            run.font.color.rgb = RGBColor.from_string(BLUE)
    p.add_run().add_break(WD_BREAK.PAGE)


def _contents(doc) -> None:
    """Writes the headings, as links, inside the contents field, so that it is never empty.

    Only a word processor knows the page numbers: Word adds them when the field is updated by
    hand (right click, "update field"). Without the "dirty" mark, Word asks nothing on opening.
    """
    from docx.enum.text import WD_BREAK
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt

    sdt = next(doc.element.body.iter(qn("w:sdt")))
    content = sdt.find(qn("w:sdtContent"))
    field = next(p for p in content.iter(qn("w:p")) if p.find(".//" + qn("w:fldChar")) is not None)
    mark = next(c for c in field.iter(qn("w:fldChar")) if c.get(qn("w:fldCharType")) == "end")
    mark.getparent().remove(mark)                                # only the end mark moves after the list
    end = _element("w:r")
    end.append(mark)
    for mark in field.iter(qn("w:fldChar")):
        mark.attrib.pop(qn("w:dirty"), None)
    last = field
    for heading in [p for p in doc.paragraphs if p.style.name in ("Heading 1", "Heading 2")]:
        p = doc.add_paragraph(style="Normal")
        bookmark = heading._p.getprevious()                      # pandoc puts one just before each heading
        link = _element("w:hyperlink", anchor=bookmark.get(qn("w:name")))
        link.append(p.add_run(heading.text.replace("\t", "  "))._r)
        p._p.append(link)
        p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.left_indent = Cm(0.8 if heading.style.name == "Heading 2" else 0)
        last.addnext(p._p)
        last = p._p
    last.append(end)
    p = doc.add_paragraph(style="Normal")
    p.add_run().add_break(WD_BREAK.PAGE)
    sdt.addnext(p._p)


def _tables(doc) -> None:
    from docx.oxml.ns import qn
    from docx.shared import Pt

    for table in doc.tables:
        pr = table._tbl.tblPr
        borders = _element("w:tblBorders")
        for side in ("top", "bottom", "insideH"):
            borders.append(_element(f"w:{side}", val="single", sz="4", space="0", color=GREY))
        old = pr.find(qn("w:tblBorders"))
        if old is not None:
            pr.remove(old)
        look = pr.find(qn("w:tblLook"))                          # the schema wants borders before layout and look
        layout = pr.find(qn("w:tblLayout"))
        first = layout if layout is not None else look
        first.addprevious(borders) if first is not None else pr.append(borders)
        for i, row in enumerate(table.rows):
            rpr = row._tr.get_or_add_trPr()
            for old in [*rpr.findall(qn("w:cantSplit")), *rpr.findall(qn("w:tblHeader"))]:
                rpr.remove(old)
            rpr.append(_element("w:cantSplit"))
            if i == 0:
                rpr.append(_element("w:tblHeader"))               # repeated if the table crosses a page
            for cell in row.cells:
                if i == 0:
                    cell._tc.get_or_add_tcPr().append(_element("w:shd", val="clear", color="auto", fill=HEADER_FILL))
                for p in cell.paragraphs:
                    p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(2)
                    p.paragraph_format.keep_with_next = i < len(table.rows) - 1
                    for run in p.runs:
                        run.font.size = Pt(8.5)
                        run.font.bold = True if i == 0 else run.font.bold


def _images(doc) -> None:
    """Centred, never wider than the text nor taller than the page."""
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Cm, Pt

    for shape in doc.inline_shapes:
        k = min(1.0, Cm(TEXT_W_CM) / shape.width, Cm(MAX_H_CM) / shape.height)
        shape.width, shape.height = round(shape.width * k), round(shape.height * k)
    for p in doc.paragraphs:
        if p.style.name == "Captioned Figure":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = Pt(10)
