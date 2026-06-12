import os
import re
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

def build_pdf(md_path, pdf_path):
    # 1. Register Vietnamese Font (Arial)
    font_path = "C:\\Windows\\Fonts\\arial.ttf"
    font_bold_path = "C:\\Windows\\Fonts\\arialbd.ttf"
    font_italic_path = "C:\\Windows\\Fonts\\ariali.ttf"
    
    if os.path.exists(font_path):
        pdfmetrics.registerFont(TTFont('Arial', font_path))
    else:
        # Fallback to Helvetica if Arial is not found (might show boxes for Vietnamese, but is safe)
        print("Warning: Arial font not found, falling back to Helvetica.")
        font_path = None

    if os.path.exists(font_bold_path):
        pdfmetrics.registerFont(TTFont('Arial-Bold', font_bold_path))
    if os.path.exists(font_italic_path):
        pdfmetrics.registerFont(TTFont('Arial-Italic', font_italic_path))

    font_name = 'Arial' if font_path else 'Helvetica'
    font_bold_name = 'Arial-Bold' if os.path.exists(font_bold_path) else 'Helvetica-Bold'
    font_italic_name = 'Arial-Italic' if os.path.exists(font_italic_path) else 'Helvetica-Oblique'

    # 2. Setup Styles
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName=font_bold_name,
        fontSize=20,
        leading=26,
        textColor=colors.HexColor('#FF4B4B'),
        spaceAfter=15,
        alignment=1 # Center
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubTitle',
        parent=styles['Normal'],
        fontName=font_italic_name,
        fontSize=11,
        leading=15,
        textColor=colors.HexColor('#555555'),
        spaceAfter=25,
        alignment=1 # Center
    )
    
    h1_style = ParagraphStyle(
        'Heading1_Custom',
        parent=styles['Normal'],
        fontName=font_bold_name,
        fontSize=14,
        leading=18,
        textColor=colors.HexColor('#1f77b4'),
        spaceBefore=15,
        spaceAfter=10,
        keepWithNext=True
    )
    
    h2_style = ParagraphStyle(
        'Heading2_Custom',
        parent=styles['Normal'],
        fontName=font_bold_name,
        fontSize=12,
        leading=16,
        textColor=colors.HexColor('#2ca02c'),
        spaceBefore=12,
        spaceAfter=8,
        keepWithNext=True
    )
    
    body_style = ParagraphStyle(
        'Body_Custom',
        parent=styles['Normal'],
        fontName=font_name,
        fontSize=10,
        leading=14,
        textColor=colors.HexColor('#333333'),
        spaceAfter=8
    )

    bullet_style = ParagraphStyle(
        'Bullet_Custom',
        parent=body_style,
        leftIndent=15,
        firstLineIndent=-10,
        spaceAfter=4
    )
    
    code_style = ParagraphStyle(
        'Code_Custom',
        parent=styles['Normal'],
        fontName='Courier',
        fontSize=9,
        leading=12,
        textColor=colors.HexColor('#d62728'),
        backColor=colors.HexColor('#f8f9fa'),
        borderColor=colors.HexColor('#e9ecef'),
        borderWidth=1,
        borderPadding=6,
        spaceAfter=10
    )

    table_cell_style = ParagraphStyle(
        'TableCell',
        parent=body_style,
        fontSize=8.5,
        leading=11,
        alignment=1 # Center
    )

    table_header_style = ParagraphStyle(
        'TableHeader',
        parent=table_cell_style,
        fontName=font_bold_name,
        textColor=colors.white
    )

    # 3. Read Markdown File
    with open(md_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )
    
    story = []
    
    in_code_block = False
    code_content = []
    
    in_table = False
    table_data = []

    # Regex helpers
    bold_pattern = re.compile(r'\*\*(.*?)\*\*')
    italic_pattern = re.compile(r'\*(.*?)\*')
    inline_code_pattern = re.compile(r'`(.*?)`')
    math_pattern1 = re.compile(r'\$\$(.*?)\$\$')
    math_pattern2 = re.compile(r'\$(.*?)\$')

    def clean_text(text):
        # Escape HTML tags for reportlab
        text = text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        # Convert markdown bold/italic/code
        text = bold_pattern.sub(r'<b>\1</b>', text)
        text = italic_pattern.sub(r'<i>\1</i>', text)
        text = inline_code_pattern.sub(r'<font name="Courier">\1</font>', text)
        # Strip LaTeX math delimiters
        text = math_pattern1.sub(r'\1', text)
        text = math_pattern2.sub(r'\1', text)
        return text.strip()

    # We iterate through the lines
    line_idx = 0
    while line_idx < len(lines):
        line = lines[line_idx]
        stripped = line.strip()
        
        # 1. Code Blocks
        if stripped.startswith('```'):
            if in_code_block:
                in_code_block = False
                story.append(Paragraph('\n'.join(code_content), code_style))
                story.append(Spacer(1, 5))
                code_content = []
            else:
                in_code_block = True
            line_idx += 1
            continue
            
        if in_code_block:
            code_content.append(line.replace('\t', '    '))
            line_idx += 1
            continue

        # 2. Markdown Tables
        if stripped.startswith('|'):
            if not in_table:
                in_table = True
                table_data = []
            
            # If it's a separator line like | :--- | :---: |, skip it
            if '---' in stripped:
                line_idx += 1
                continue
                
            cells = [clean_text(c) for c in stripped.split('|')[1:-1]]
            table_data.append(cells)
            line_idx += 1
            continue
        else:
            if in_table:
                # Construct Table
                in_table = False
                formatted_table_data = []
                for r_idx, row in enumerate(table_data):
                    formatted_row = []
                    for c_idx, cell in enumerate(row):
                        if r_idx == 0:
                            p = Paragraph(cell, table_header_style)
                        else:
                            p = Paragraph(cell, table_cell_style)
                        formatted_row.append(p)
                    formatted_table_data.append(formatted_row)
                
                # Column widths summing up to 515 points (A4 printable width)
                col_widths = [85, 75, 70, 80, 65, 70, 70]
                t = Table(formatted_table_data, colWidths=col_widths)
                t.setStyle(TableStyle([
                    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1f77b4')),
                    ('ALIGN', (0,0), (-1,-1), 'CENTER'),
                    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
                    ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#dddddd')),
                    ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#b5b5b5')),
                    ('TOPPADDING', (0,0), (-1,-1), 5),
                    ('BOTTOMPADDING', (0,0), (-1,-1), 5),
                    ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f8f9fa')])
                ]))
                story.append(t)
                story.append(Spacer(1, 10))
                table_data = []

        # 3. Horizontal Rule
        if stripped == '---':
            story.append(Spacer(1, 10))
            line_idx += 1
            continue

        # 4. Blank lines
        if not stripped:
            line_idx += 1
            continue

        # 5. Headings
        if stripped.startswith('# '):
            story.append(Paragraph(clean_text(stripped[2:]), title_style))
        elif stripped.startswith('## '):
            # Add pagebreak or spacer before main sections
            story.append(Spacer(1, 15))
            story.append(Paragraph(clean_text(stripped[3:]), h1_style))
        elif stripped.startswith('### '):
            story.append(Paragraph(clean_text(stripped[4:]), h2_style))
        # 6. Bullet lists
        elif stripped.startswith('- ') or stripped.startswith('* '):
            text = clean_text(stripped[2:])
            story.append(Paragraph(f"&bull; {text}", bullet_style))
        elif stripped.startswith('1. ') or stripped.startswith('2. ') or stripped.startswith('3. ') or stripped.startswith('4. ') or stripped.startswith('5. '):
            # Check if it's a numbered list item
            num_match = re.match(r'^(\d+)\.\s+(.*)$', stripped)
            num = num_match.group(1)
            text = clean_text(num_match.group(2))
            story.append(Paragraph(f"{num}. {text}", bullet_style))
        # 7. Author metadata (bold subtitle)
        elif stripped.startswith('**Nhóm thực hiện**:') or stripped.startswith('**Trọng tâm kỹ thuật**:') or stripped.startswith('Nhóm thực hiện'):
            story.append(Paragraph(clean_text(stripped), subtitle_style))
        # 8. Regular text
        else:
            story.append(Paragraph(clean_text(stripped), body_style))

        # 9. Insert Figures where appropriate!
        # Insert learning curves after Section V experiments
        if stripped.startswith('### 1. Kịch bản: Lưu lượng thấp'):
            img_path = "reports/figures/learning_curves_rare_calls.png"
            if os.path.exists(img_path):
                story.append(Spacer(1, 5))
                story.append(Image(img_path, width=420, height=180))
                story.append(Spacer(1, 5))
        elif stripped.startswith('### 2. Kịch bản: Lưu lượng trung bình'):
            img_path = "reports/figures/learning_curves_normal_calls.png"
            if os.path.exists(img_path):
                story.append(Spacer(1, 5))
                story.append(Image(img_path, width=420, height=180))
                story.append(Spacer(1, 5))
        elif stripped.startswith('### 3. Kịch bản: Giờ cao điểm'):
            img_path = "reports/figures/learning_curves_peak_hours.png"
            if os.path.exists(img_path):
                story.append(Spacer(1, 5))
                story.append(Image(img_path, width=420, height=180))
                story.append(Spacer(1, 5))

        # Insert heatmaps under Section VI Policy Analysis
        if stripped.startswith('## VI. Phân tích chính sách'):
            # Insert policy heatmaps
            for pattern in ["rare_calls", "normal_calls", "peak_hours"]:
                img_path = f"reports/figures/policy_heatmap_{pattern}.png"
                if os.path.exists(img_path):
                    story.append(Spacer(1, 5))
                    story.append(Image(img_path, width=420, height=120))
                    story.append(Spacer(1, 5))

        line_idx += 1

    # 4. Generate Document
    doc.build(story)
    print(f"Generated PDF report successfully at {pdf_path}")

if __name__ == '__main__':
    md_file = "reports/final_report.md"
    pdf_file = "reports/final_report.pdf"
    build_pdf(md_file, pdf_file)
