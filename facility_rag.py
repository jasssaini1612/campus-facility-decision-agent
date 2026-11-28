from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_classic.chains import RetrievalQA
from llm import create_llm

DEFAULT_PDF_PATH = "./Campus Facility Infrastructure SOP & Maintenance Handbook.pdf"


def process_facility_data(file_path: str = DEFAULT_PDF_PATH):
    loader = PyPDFLoader(file_path)
    document = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=150,
    )

    chunks = splitter.split_documents(document)
    return chunks


embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = Chroma(
    embedding_function=embedding,
    collection_name="facility_data_collection",
    persist_directory="./facility_vector_db",
)


def ingest_data(file_path: str = DEFAULT_PDF_PATH):
    chunks = process_facility_data(file_path)
    vector_store.add_documents(chunks)
    return "Data ingestion completed."


def rag_chain(query: str):
    llm = create_llm()
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
    )

    return chain.invoke(query)


if __name__ == "__main__":
    query = input("Enter your query: ")
    response = rag_chain(query)
    print(response)
