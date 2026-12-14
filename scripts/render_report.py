"""Render the Markdown report to a compact PDF; requires reportlab."""

import html
from pathlib import Path
import re

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]


def inline(text):
    text = html.escape(text).replace('–', '-').replace('—', '-').replace('−', '-')
    text = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'<link href="\2" color="#175d86">\1</link>', text)
    text = re.sub(r'`([^`]+)`', r'<font name="Courier" size="8">\1</font>', text)
    text = re.sub(r'\*\*([^*]+)\*\*', r'<b>\1</b>', text)
    return text


def render():
    body = ParagraphStyle('body', fontName='Helvetica', fontSize=9.5, leading=12.5,
                          spaceAfter=6, alignment=TA_LEFT)
    title = ParagraphStyle('title', parent=body, fontName='Helvetica-Bold', fontSize=17, leading=21, spaceAfter=10)
    heading = ParagraphStyle('heading', parent=body, fontName='Helvetica-Bold', fontSize=11, leading=14,
                             spaceBefore=8, spaceAfter=5, keepWithNext=True)
    small = ParagraphStyle('small', parent=body, fontSize=8, leading=10, spaceAfter=3)
    story = []
    lines = (ROOT / 'REPORT.md').read_text(encoding='utf-8').splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].startswith('|'):
                cells = [c.strip() for c in lines[i].strip('|').split('|')]
                if not all(re.fullmatch(r'[-:]+', c) for c in cells):
                    rows.append([Paragraph(inline(c), small) for c in cells])
                i += 1
            table = Table(rows, colWidths=[29*mm, 31*mm, 32*mm, 36*mm, 42*mm], repeatRows=1)
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#eaf0f5')),
                ('GRID', (0, 0), (-1, -1), .35, colors.HexColor('#c5ced7')),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                ('LEFTPADDING', (0, 0), (-1, -1), 4),
                ('RIGHTPADDING', (0, 0), (-1, -1), 4),
                ('TOPPADDING', (0, 0), (-1, -1), 5),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 4)]))
            story += [table, Spacer(1, 7)]
            continue
        style = title if line.startswith('# ') else heading if line.startswith('## ') else small if re.match(r'^\d+\. ', line) else body
        story.append(Paragraph(inline(re.sub(r'^#{1,2} ', '', line)), style))
        i += 1

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont('Helvetica', 8)
        canvas.setFillColor(colors.HexColor('#596674'))
        canvas.drawString(20*mm, 12*mm, 'Financial news reranking | CSC13114 / 23KTPM1')
        canvas.drawRightString(A4[0]-20*mm, 12*mm, str(doc.page))
        canvas.restoreState()

    SimpleDocTemplate(str(ROOT / 'REPORT.pdf'), pagesize=A4, rightMargin=20*mm, leftMargin=20*mm,
                      topMargin=17*mm, bottomMargin=19*mm,
                      title='Financial News Reranking: Quality Gains and Deployment Latency',
                      author='23127166, 23127260, 23127351').build(story, onFirstPage=footer, onLaterPages=footer)
    print('Rendered REPORT.pdf')


if __name__ == '__main__':
    render()
