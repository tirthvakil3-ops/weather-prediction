import os
from docx import Document
from docx.shared import Pt, Inches
from pptx import Presentation
from pptx.util import Inches as PptxInches, Pt as PptxPt
import re

# Paths
DOCS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")
MD_PATH = os.path.join(DOCS_DIR, "research_paper.md")
DOCX_PATH = os.path.join(DOCS_DIR, "WeatherGuard_AI_Research_Paper.docx")
PPTX_PATH = os.path.join(DOCS_DIR, "WeatherGuard_AI_Defense.pptx")

def create_docx():
    print("Generating DOCX...")
    if not os.path.exists(MD_PATH):
        print(f"Error: {MD_PATH} not found.")
        return

    with open(MD_PATH, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    doc = Document()
    
    # Title formatting
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Times New Roman'
    font.size = Pt(12)

    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        if line.startswith('# '):
            p = doc.add_heading(line[2:], level=1)
        elif line.startswith('## '):
            doc.add_heading(line[3:], level=2)
        elif line.startswith('### '):
            doc.add_heading(line[4:], level=3)
        elif line.startswith('- ') or line.startswith('* '):
            doc.add_paragraph(line[2:], style='List Bullet')
        elif re.match(r'^\d+\.', line):
            doc.add_paragraph(line, style='List Number')
        else:
            doc.add_paragraph(line)
            
    doc.save(DOCX_PATH)
    print(f"DOCX saved to {DOCX_PATH}")

def create_pptx():
    print("Generating PPTX...")
    prs = Presentation()

    # 1. Title Slide
    slide_layout = prs.slide_layouts[0] 
    slide = prs.slides.add_slide(slide_layout)
    title = slide.shapes.title
    subtitle = slide.placeholders[1]
    title.text = "WeatherGuard AI"
    subtitle.text = "AI-Powered Real-Time Weather Monitoring & Alert System\nUsing Satellite Data from MOSDAC\n\nAuthors: Tirth, Rahul"

    # 2. Problem Statement
    slide_layout = prs.slide_layouts[1]
    slide = prs.slides.add_slide(slide_layout)
    title = slide.shapes.title
    title.text = "Problem Statement & Motivation"
    content = slide.placeholders[1]
    tf = content.text_frame
    tf.text = "Extreme weather events in India require robust early warning systems."
    p = tf.add_paragraph()
    p.text = "Current numerical models are computationally expensive."
    p = tf.add_paragraph()
    p.text = "Existing alert systems lack hyper-local personalization."
    p = tf.add_paragraph()
    p.text = "Need for an AI-driven, real-time consumer-facing alert engine."

    # 3. Related Work & Gaps
    slide = prs.slides.add_slide(slide_layout)
    title = slide.shapes.title
    title.text = "Literature Gaps"
    content = slide.placeholders[1]
    tf = content.text_frame
    tf.text = "Deep Learning for Satellites: Black-box architecture, hard to interpret."
    p = tf.add_paragraph()
    p.text = "NWP vs AI: Research stops at prediction, lacks actionable alerts."
    p = tf.add_paragraph()
    p.text = "Our Solution (Dual-Pipeline Interpretability): Uses Random Forest & Gradient Boosting."
    
    # 4. Methodology
    slide = prs.slides.add_slide(slide_layout)
    title = slide.shapes.title
    title.text = "Methodology & Architecture"
    content = slide.placeholders[1]
    tf = content.text_frame
    tf.text = "1. Data Acquisition: ERA5 historical + Open-Meteo API + MOSDAC wrappers."
    p = tf.add_paragraph()
    p.text = "2. Feature Engineering: Cyclical temporal encoding, lag features, rolling stats."
    p = tf.add_paragraph()
    p.text = "3. Alert Engine: Maps raw ML output to IMD severity thresholds (Green, Yellow, Orange, Red)."
    
    # 5. Results
    slide = prs.slides.add_slide(slide_layout)
    title = slide.shapes.title
    title.text = "Model Evaluation & Results"
    content = slide.placeholders[1]
    tf = content.text_frame
    tf.text = "Temperature (Random Forest Regressor): R² = 0.97"
    p = tf.add_paragraph()
    p.text = "Rainfall (Gradient Boosting Regressor): R² = 0.98"
    p = tf.add_paragraph()
    p.text = "Severity (Random Forest Classifier): Accuracy = 99.82%"

    # 6. Conclusion
    slide = prs.slides.add_slide(slide_layout)
    title = slide.shapes.title
    title.text = "Conclusion & Future Work"
    content = slide.placeholders[1]
    tf = content.text_frame
    tf.text = "Successfully created a real-time, dynamic web application using ML."
    p = tf.add_paragraph()
    p.text = "Future Work: Direct integration of raw MOSDAC satellite imagery using CNNs."
    p = tf.add_paragraph()
    p.text = "Future Work: Cloud deployment and push notifications."

    prs.save(PPTX_PATH)
    print(f"PPTX saved to {PPTX_PATH}")

if __name__ == "__main__":
    create_docx()
    create_pptx()
