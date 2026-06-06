from pypdf import PdfReader # type: ignore
import os


def load_pdf(folder_path):
    documents = []

    for filename in os.listdir(folder_path):
        if filename.endswith(".pdf"):

            pdf_path = os.path.join(folder_path, filename)

            reader = PdfReader(pdf_path)

            for page_number, page in enumerate(reader.pages):
                text = page.extract_text()

                if text:
                    documents.append({
                        "filename": filename,
                        "page_number": page_number + 1,
                        "text": text
                    })

    return documents


if __name__ == "__main__":

    docs = load_pdf("data/pdfs")

    print(f"Loaded {len(docs)} pages from PDFs.\n")

    for doc in docs[:5]:
        print(f"Filename: {doc['filename']}")
        print(f"Page: {doc['page_number']}")
        print(f"Text preview: {doc['text'][:300]}")
        print("-" * 80)