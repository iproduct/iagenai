from pdf2image import convert_from_path

if __name__=="__main__":
    images = convert_from_path("data/Prompt-Engineering-Lecture-Elvis.pdf", dpi=300,
                                         poppler_path = r"D:\Programs\poppler-24.08.0\Library\bin")
    for i, img in enumerate(images[:5]):
        img.save(f"page_{i}.jpg", "JPEG")