
from app.evaluation.llm_judge import judge_response


question = "What is retrieval augmented generation?"

expected = (
    "RAG combines information retrieval "
    "with language model generation."
)

actual = (
    "Retrieval augmented generation combines "
    "external document retrieval with an LLM "
    "to generate grounded responses."
)

result = judge_response(
    question,
    expected,
    actual
)

print("\nLLM JUDGE RESULTS")
print("=================")

for key, value in result.items():
    print(f"{key}: {value}")
