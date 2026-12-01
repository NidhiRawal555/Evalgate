
from ragas import EvaluationDataset, evaluate
from ragas.metrics import Faithfulness, FactualCorrectness
from ragas.llms import LangchainLLMWrapper
from langchain_ollama import ChatOllama

judge = ChatOllama(
    model="llama3.1:8b",
    temperature=0
)

evaluator_llm = LangchainLLMWrapper(judge)


def evaluate_rag(question, rag_result, reference=None):
    sample = {
        "user_input": question,
        "response": rag_result["answer"],
        "retrieved_contexts": rag_result["retrieved_contexts"],
    }

    metrics = [Faithfulness()]

    if reference is not None:
        sample["reference"] = reference
        metrics.append(FactualCorrectness())

    dataset = EvaluationDataset.from_list([sample])

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=evaluator_llm,
        raise_exceptions=False,
    )

    return result.to_pandas().to_dict(orient="records")[0]
