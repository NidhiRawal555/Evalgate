import os
import chromadb
import yaml
from functools import lru_cache
from llama_index.core import (SimpleDirectoryReader, VectorStoreIndex, Settings,
                              StorageContext, PromptTemplate)
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

CONFIG = yaml.safe_load(open("assistant_config.yaml"))

ACTIVE_DOMAIN = os.getenv("EVALGATE_DOMAIN", CONFIG["active"])

if ACTIVE_DOMAIN not in CONFIG["domains"]:
    raise ValueError(f"Unknown domain: {ACTIVE_DOMAIN}")

DOMAIN = CONFIG["domains"][ACTIVE_DOMAIN]

MODEL = CONFIG.get("model", "llama3.1:8b")
Settings.llm = Ollama(
    model=MODEL,
    request_timeout=CONFIG.get("request_timeout_seconds", 180.0),
    temperature=0,
)
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
Settings.chunk_size = DOMAIN["chunk_size"]


@lru_cache(maxsize=5)
def load_index(domain=None):
    domain = domain or ACTIVE_DOMAIN

    if domain not in CONFIG["domains"]:
        raise ValueError(f"Unknown domain: {domain}")

    domain_config = CONFIG["domains"][domain]

    db = chromadb.PersistentClient(path="chroma_db")

    collection = db.get_or_create_collection(
        domain_config["collection"],
        metadata={"hnsw:space": "cosine"}
    )

    vector_store = ChromaVectorStore(
        chroma_collection=collection
    )

    if collection.count() == 0:
        print(f"Building index for '{domain}'...")

        documents = SimpleDirectoryReader(
            domain_config["data_dir"],
            recursive=True,
            required_exts=[".md"]
        ).load_data()

        storage_context = StorageContext.from_defaults(
            vector_store=vector_store
        )

        from llama_index.core.node_parser import SentenceSplitter

        return VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            transformations=[
                SentenceSplitter(
                    chunk_size=domain_config["chunk_size"]
                )
            ],
            show_progress=True
        )

    print(
        f"Loaded saved '{domain}' index "
        f"with {collection.count()} chunks."
    )

    return VectorStoreIndex.from_vector_store(vector_store)


def load_prompt(version):
    with open(f"prompts/{version}.yaml") as f:
        return yaml.safe_load(f)



def ask(index, question, version="northpeak-v1",
        top_k=None, domain=None):

    domain = domain or ACTIVE_DOMAIN
    domain_config = CONFIG["domains"][domain]

    prompt = load_prompt(version)

    engine = index.as_query_engine(
        similarity_top_k=top_k or domain_config["top_k"],
        text_qa_template=PromptTemplate(prompt["template"]),
    )

    response = engine.query(question)

    sources = []
    retrieved_contexts = []

    for n in response.source_nodes:
        path = n.metadata.get(
            "file_path",
            n.metadata.get("file_name", "")
        )

        if path:
            try:
                path = os.path.relpath(
                    path, domain_config["data_dir"]
                )
            except ValueError:
                pass

        sources.append({
            "file": path,
            "score": round(n.score or 0, 3)
        })

        retrieved_contexts.append(n.node.get_content())

    return {
        "company": domain,
        "answer": str(response),
        "sources": sources,
        "retrieved_contexts": retrieved_contexts,
        "prompt_version": version,
        "model": MODEL
    }