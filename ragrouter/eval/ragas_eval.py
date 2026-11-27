"""RAGAS faithfulness (P5.2; Es et al. 2024) with a fixed judge model.

Optional: RAGAS brings in langchain and changes its API between releases.
Written for ragas 0.2.x and NOT yet run against a live install.
Needs `pip install -e ".[ragas]"`.
"""
from __future__ import annotations


def faithfulness(rows: list[dict], cfg: dict) -> list[float]:
    """rows: [{question, answer, contexts}] -> faithfulness in [0, 1] per row (NaN if RAGAS fails)."""
    from langchain_openai import ChatOpenAI
    from ragas import EvaluationDataset, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness

    from ..serving.llm import llm_kwargs

    # Its own client (LangChain), so it gets the judge's settings explicitly (P0.3).
    j = llm_kwargs(cfg, "judge")
    extra = {"chat_template_kwargs": j["chat_template_kwargs"]} if j["chat_template_kwargs"] else None
    llm = LangchainLLMWrapper(ChatOpenAI(base_url=j["base_url"], model=j["model"], api_key=j["api_key"],
                                         temperature=j["temperature"], top_p=j["top_p"], seed=j["seed"],
                                         extra_body=extra))  # API: langchain-openai extra_body
    ds = EvaluationDataset.from_list([{"user_input": r["question"], "response": r["answer"],
                                       "retrieved_contexts": r["contexts"]} for r in rows])
    return [float(x) for x in evaluate(ds, metrics=[Faithfulness(llm=llm)]).to_pandas()["faithfulness"]]
