
from rag import load_index, ask
from ragas_evaluator import evaluate_rag

index = load_index()

question = "What is the company leave policy?"

rag_result = ask(index, question)

print("Answer:", rag_result["answer"])
print("Contexts:", len(rag_result["retrieved_contexts"]))

scores = evaluate_rag(question, rag_result)

print("Ragas scores:", scores)
