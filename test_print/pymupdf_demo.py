import pymupdf
import os

def create_sample_pdf(filename="sample.pdf"):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 50), "Hello, PyMuPDF! This is a sample PDF.")
    page.insert_text((50, 100), "This document contains some confidential information like 'secret_data'.")
    page.insert_text((50, 150), "Another line of text.")
    doc.save(filename)
    doc.close()
    print(f"Created {filename}")

def create_sample_watermark(filename="watermark.png"):
    from PIL import Image, ImageDraw
    img = Image.new('RGBA', (200, 100), (255, 255, 255, 0)) # Transparent background
    d = ImageDraw.Draw(img)
    d.text((10, 10), "WATERMARK", fill=(0, 0, 0, 128)) # Semi-transparent black text
    img.save(filename)
    print(f"Created {filename}")

def main():
    # Ensure sample files exist
    if not os.path.exists("sample.pdf"):
        create_sample_pdf()
    if not os.path.exists("watermark.png"):
        create_sample_watermark()

    pdf_path = "sample.pdf"
    watermark_path = "watermark.png"
    output_text_path = "output.txt"
    output_watermarked_pdf = "watermarked_sample.pdf"
    output_redacted_pdf = "redacted_sample.pdf"

    print(f"\n--- Processing {pdf_path} ---")

    # 1. 打开PDF并提取文本
    try:
        doc = pymupdf.open(pdf_path)
        print(f"Opened PDF: {pdf_path} with {doc.page_count} pages.")

        with open(output_text_path, "w", encoding="utf-8") as out_file:
            for page_num in range(doc.page_count):
                page = doc[page_num]
                text = page.get_text()
                out_file.write(f"--- Page {page_num + 1} ---\n")
                out_file.write(text)
                out_file.write("\n")
        print(f"Extracted text to {output_text_path}")
        doc.close()
    except Exception as e:
        print(f"Error extracting text: {e}")

    # 2. 添加水印
    try:
        doc = pymupdf.open(pdf_path)
        for page_num in range(doc.page_count):
            page = doc[page_num]
            # 插入图片水印，覆盖整个页面
            page.insert_image(page.rect, filename=watermark_path, overlay=False)
        doc.save(output_watermarked_pdf)
        doc.close()
        print(f"Added watermark to {output_watermarked_pdf}")
    except Exception as e:
        print(f"Error adding watermark: {e}")

    # 3. 文本修订 (Redaction)
    try:
        doc = pymupdf.open(pdf_path)
        for page_num in range(doc.page_count):
            page = doc[page_num]
            # 查找并修订所有 'secret_data' 的实例
            text_instances = page.search_for("secret_data")
            for inst in text_instances:
                page.add_redact_annot(inst)
            page.apply_redactions()
        doc.save(output_redacted_pdf)
        doc.close()
        print(f"Redacted 'secret_data' in {output_redacted_pdf}")
    except Exception as e:
        print(f"Error redacting text: {e}")

    print("\n--- Demo Finished ---")

if __name__ == "__main__":
    main()
