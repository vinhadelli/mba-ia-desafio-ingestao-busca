import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_postgres import PGVector
from langchain_core.documents import Document
from providers import get_collection_name, get_embeddings, get_provider

def ingest_pdf():
    load_dotenv()
    current_dir = Path(__file__).parent.parent
    PDF_FILE = os.getenv("PDF_PATH")
    PDF_PATH = current_dir / PDF_FILE if PDF_FILE else None
    
    print (f"Path: {PDF_PATH}")
    print (f"Database: {os.getenv('DATABASE_URL')}")
    print (f"Embedding provider: {get_provider('EMBEDDING_PROVIDER')}")

    if PDF_PATH is None or not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF não encontrado em {PDF_PATH}")
    
    if os.getenv("DATABASE_URL") is None:
        raise EnvironmentError("DATABASE_URL não encontrado")
    
    doc = PyPDFLoader(str(PDF_PATH)).load()

    splits = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=150, 
        add_start_index=False).split_documents(doc)
    if not splits:
        raise SystemExit(0)

    enriched = [
        Document(
            page_content=d.page_content,
            metadata={k: v for k, v in d.metadata.items() if v not in ("", None)}
        )
        for d in splits
    ]    

    ids = [f"doc-{i}" for i in range(len(enriched))]

    embeddings = get_embeddings()

    store = PGVector(
        embeddings=embeddings,
        collection_name=get_collection_name(),
        connection=os.getenv("DATABASE_URL"),
        use_jsonb=True,
    )
    
    store.add_documents(documents=enriched, ids=ids)
    print("Ingest deu bom!")
    
if __name__ == "__main__":
    ingest_pdf()