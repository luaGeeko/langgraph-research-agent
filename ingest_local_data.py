import os
from hydra import compose, initialize
import fitz
from typing import Optional, List
from langchain_core.documents import Document
from omegaconf import DictConfig, OmegaConf
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def extract_content_from_pdf_text_n_tables(file_path: str, extract_tables: Optional[bool] = False) -> List:
    open_doc = fitz.open(file_path)
    documents_data = []

    for page_num in range(len(open_doc)):
        # get the current page
        page = open_doc[page_num]
        # get this page text
        page_text = page.get_text()

        # we need to handle if something fails with tables, remaining text can be taken as its from the document
        if extract_tables:
            try:
                tables = page.find_tables()
                # if tables are found
                if tables:
                    # we will put these table contents to markdown
                    table_markdown_data = []
                    for tab in tables:
                        table_data = tab.extract()
                        if not table_data or len(table_data) < 1:
                            continue

                        # construct markdown table
                        headers = table_data[0]
                        # empty headers
                        headers = [str(h) if h else "" for h in headers]

                        md_table = f"\n\n| {' | '.join(headers)} |\n"
                        md_table += f"| {' | '.join(['---'] * len(headers))} |\n"

                        # iterate over rows
                        for row in table_data[1:]:
                            row_str = [str(cell) if cell else "" for cell in row]
                            md_table += f"| {' | '.join(row_str)} |\n"
                        table_markdown_data.append(md_table)
                    
                    # append the processed Markdown tables to the end of the text page
                    if table_markdown_data:
                        page_text += "\n\n### Extracted Structured Table Data:\n" + "".join(table_markdown_data)
            except Exception as e:
                print(f" Warning: Failed to extract table on page {page_num} of {os.path.basename(file_path)}: {e}")
                
        # put the parsed text page into a standard LangChain Document object
        documents_data.append(Document(
            page_content=page_text,
            metadata={"source": os.path.basename(file_path), "page": page_num + 1}
        ))
    return documents_data

def run_ingestion_local_data_pipeline(cfg: DictConfig):
    print("Starting Data Ingestion Pipeline...")
    print(f"Loaded Configuration:\n{OmegaConf.to_yaml(cfg)}")

    # get paths from the directory
    data_dir = cfg.paths.data_dir
    index_dir = cfg.paths.index_dir

    # now lets load all local pdfs saved local directory , we are making sure the files are PDF only
    # hold all documents in a list
    documents = []
    for file in os.listdir(data_dir):
        if file.endswith(".pdf"):
            print(f"Parsing: {file}")
            pdf_path = os.path.join(data_dir, file)
            documents_result = extract_content_from_pdf_text_n_tables(file_path=pdf_path, extract_tables=cfg.rag.extract_tables)
            # we are returing list of documents..so extend
            documents.extend(documents_result)
    
    if not documents:
        print("No PDFs found in the data/ folder. Exiting.")
        return
    
    # now we need to chunk the data as per params in our config file
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=cfg.rag.chunk_size, chunk_overlap=cfg.rag.chunk_overlap, separators=list(cfg.rag.separators))
    # our data chunks
    chunks = text_splitter.split_documents(documents)
    print(f"Split documents into {len(chunks)} contextual chunks (text + markdown tables).")
    
    # lets create embeddings for the chunk text we have got from parsed documents so they can be saved in vector database
    print(f"Loading Embedding Model: {cfg.rag.embedding_model}...")
    embeddings = HuggingFaceEmbeddings(model_name=cfg.rag.embedding_model, model_kwargs={'device': cfg.rag.device})

    # create the faiss index and save
    print("Generating vectors and building FAISS index...")
    vector_db = FAISS.from_documents(chunks, embeddings)

    os.makedirs(os.path.dirname(index_dir), exist_ok=True)
    vector_db.save_local(index_dir)
    print(f"Pipeline Complete! Index saved successfully to {index_dir}")


if __name__ == "__main__":
    with initialize(version_base=None, config_path="conf"):
        # load and compose the config file as the mentioned in config.yaml file
        cfg = compose(config_name="config")

    run_ingestion_local_data_pipeline(cfg)