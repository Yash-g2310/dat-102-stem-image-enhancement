import pdfplumber
from markdownify import markdownify as md

pdf_path = "STEM-Enhancement-Complete-Implementation-Guide.pdf"
output_path = "output.md"

text = ""

with pdfplumber.open(pdf_path) as pdf:
    for page in pdf.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n\n"

# Convert plain text to markdown-like structure
markdown_text = md(text)

with open(output_path, "w", encoding="utf-8") as f:
    f.write(markdown_text)

print(f"✅ Markdown saved as {output_path}")
