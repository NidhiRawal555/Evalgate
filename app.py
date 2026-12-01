from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Literal

from rag import load_index, ask as baseline_ask
from guarded_rag import ask as guarded_ask

app = FastAPI(title="EvalGate Multi-Company API")

SUPPORTED_COMPANIES = [
    "northpeak",
    "finora",
    "skyora",
    "urbannest"
]


class Question(BaseModel):
    question: str
    prompt_version: str = "northpeak-v1"
    company: str | None = None
    mode: Literal["baseline", "guarded"] = "baseline"


@app.get("/")
def home():
    return {
        "status": "running",
        "companies": SUPPORTED_COMPANIES,
        "modes": ["baseline", "guarded"]
    }


@app.post("/ask")
def ask_endpoint(q: Question):

    domain = q.company or q.prompt_version.split("-")[0]

    if domain not in SUPPORTED_COMPANIES:
        raise HTTPException(
            status_code=400,
            detail="Unsupported company"
        )

    if not q.prompt_version.startswith(domain + "-"):
        raise HTTPException(
            status_code=400,
            detail="Prompt version does not match company"
        )

    index = load_index(domain)

    if q.mode == "guarded":
        result = guarded_ask(
            index,
            q.question,
            q.prompt_version,
            domain=domain
        )

    else:
        result = baseline_ask(
            index,
            q.question,
            q.prompt_version,
            domain=domain
        )

    result["mode"] = q.mode

    return result