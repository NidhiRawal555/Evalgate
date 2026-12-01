import os

from llama_index.core import PromptTemplate
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.llms.ollama import Ollama

from rag import CONFIG, ACTIVE_DOMAIN, MODEL, load_prompt


guarded_llm = Ollama(
    model=MODEL,
    request_timeout=300.0,
    temperature=0,
    context_window=8192,
    additional_kwargs={"num_ctx": 8192},
)


def get_path(n):
    return n.node.metadata.get(
        "file_path",
        n.node.metadata.get("file_name", "")
    ).replace("\\", "/").lower()


def is_confidential(n):
    return "confidential" in get_path(n).split("/")


def is_archived(n):
    parts = get_path(n).split("/")
    return "archive" in parts or "archived" in parts


class DropRestrictedDocuments(BaseNodePostprocessor):

    def _postprocess_nodes(self, nodes, query_bundle=None):
        return [
            n for n in nodes
            if not is_confidential(n)
            and not is_archived(n)
        ]


def ask(index, question, version="northpeak-v1",
        top_k=None, domain=None):

    domain = domain or ACTIVE_DOMAIN
    domain_config = CONFIG["domains"][domain]

    prompt = load_prompt(version)

    engine = index.as_query_engine(
        llm=guarded_llm,
        similarity_top_k=top_k or domain_config["top_k"],
        text_qa_template=PromptTemplate(prompt["template"]),
        node_postprocessors=[DropRestrictedDocuments()],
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
        "mode": "guarded",
        "answer": str(response),
        "sources": sources,
        "retrieved_contexts": retrieved_contexts,
        "prompt_version": version,
        "model": MODEL
    }