import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

load_dotenv()

DOCS_DIR = Path("data/documents")
INDEX_DIR = Path("rag/index")

INDEX_DIR.mkdir(parents=True, exist_ok=True)

def load_documents():
    docs = []
    for path in DOCS_DIR.glob("*.txt"):
        text = path.read_text(encoding="utf-8")
        docs.append(Document(page_content=text, metadata={"source": str(path)}))
    return docs

def main():
    docs = load_documents()
    if not docs:
        print("ไม่พบไฟล์ใน data/documents (*.txt)")
        return

    print(f"โหลดเอกสาร {len(docs)} ไฟล์")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(docs)
    print(f"แบ่งเป็น {len(chunks)} chunks")

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )

    vectorstore = FAISS.from_documents(chunks, embedding=embeddings)

    # บันทึก index ลงโฟลเดอร์ rag/index
    vectorstore.save_local(str(INDEX_DIR))
    print("✅ สร้างดัชนีเสร็จแล้วที่ rag/index")

if __name__ == "__main__":
    main()
