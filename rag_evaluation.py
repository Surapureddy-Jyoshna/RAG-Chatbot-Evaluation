"""Illustrative RAG evaluation with human-reviewed answer scores."""
from statistics import mean

def evaluate(cases, k=3):
    scores=[]
    for case in cases:
        gold=set(case['gold_sources'])
        retrieved=case['retrieved_sources'][:k]
        hits=set(retrieved)&gold
        rank=next((i for i,s in enumerate(retrieved,1) if s in gold),0)
        scores.append({'recall_at_k':len(hits)/len(gold) if gold else 0,
                       'precision_at_k':len(hits)/k,
                       'mrr':1/rank if rank else 0,
                       'correctness':case['correctness'],
                       'faithfulness':case['faithfulness'],
                       'hallucination_rate':float(case['unsupported_claims']>0),
                       'latency_ms':case['latency_ms']})
    return {key:mean(s[key] for s in scores) for key in scores[0]} if scores else {}

if __name__=='__main__':
    # Synthetic example; replace with actual chatbot logs and HR-reviewed scores.
    cases=[dict(question='How do I request leave?',gold_sources=['leave_policy'],retrieved_sources=['leave_policy','payroll','benefits'],correctness=1,faithfulness=1,unsupported_claims=0,latency_ms=350)]
    print(evaluate(cases))
