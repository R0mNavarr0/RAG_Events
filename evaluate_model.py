import json, sys, time
from pathlib import Path
from rag_core import answer

IN_PATH = "./data/evaluation_dataset.jsonl"
OUT_PATH = "./data/evaluation_results.jsonl"

def run(in_path: str, out_path: str):
    inp = Path(in_path)
    assert inp.exists(), f"Introuvable: {in_path}"

    n = 0
    with open(in_path, "r", encoding="utf-8") as fin, \
         open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            item = json.loads(line)
            q = item["question"]

            start = time.time()
            try:
                model_ans = answer(q)
            except Exception as e:
                time.sleep(1.0)
                try:
                    model_ans = answer(q)
                except Exception as e2:
                    model_ans = f"[ERROR] {type(e2).__name__}: {e2}"
            elapsed = time.time() - start

            out_row = {
                "question": q,
                **({"expected_answer": item.get("expected_answer")} if "expected_answer" in item else {}),
                **({"expected_events": item.get("expected_events")} if "expected_events" in item else {}),
                "model_answer": model_ans,
                "latency_s": round(elapsed, 2),
            }
            fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            fout.flush()  # écrit immédiatement sur disque

            n += 1
            print(f"[{n}] Réponse obtenue en {elapsed:.1f}s pour : {q[:80]}...", file=sys.stderr)

    print(f"Fini. {n} questions traitées → {out_path}")

if __name__ == "__main__":
    run(IN_PATH, OUT_PATH)