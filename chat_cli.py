from rag_core import answer

def main():
    print("Chat RAG. 'quit' pour sortir.")
    while True:
        q = input("\nVous: ").strip()
        if not q or q.lower() in {"quit","exit"}: break
        print("\nBot:", answer(q))

if __name__ == "__main__":
    main()