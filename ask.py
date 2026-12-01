import sys
import os

version = sys.argv[1] if len(sys.argv) > 1 else "northpeak-v1"

question = sys.argv[2] if len(sys.argv) > 2 else "What is the daily meal limit for international travel?"

# Automatically select the company
domain = version.split("-")[0]

supported_domains = [
    "northpeak",
    "finora",
    "skyora",
    "urbannest"
]

if domain not in supported_domains:
    raise ValueError(f"Unsupported company: {domain}")

os.environ["EVALGATE_DOMAIN"] = domain

# IMPORTANT: Import RAG only after selecting the domain
from rag import load_index, ask

index = load_index()
result = ask(index, question, version)

print(f"\nCOMPANY: {domain}")
print(f"PROMPT VERSION: {result['prompt_version']}")
print(f"QUESTION: {question}")
print("\nANSWER:\n", result["answer"])
print("\nSOURCES:")

for s in result["sources"]:
    print(f" - {s['file']} | similarity: {s['score']}")