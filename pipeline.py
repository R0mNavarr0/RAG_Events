import subprocess
import sys

STEPS = [
    ("Requête OpenAgenda", ["python", "./pipeline/query_open_agenda.py"]),
    ("Preprocessing", ["python", "./pipeline/preprocess.py"]),
    ("Construction vectorstore", ["python", "./pipeline/build_vectorstore.py"]),
    ("Tests vectorstore", ["python", "-m", "pytest", "./pipeline/tests_vectorstore_data.py", "-q"]),
]

def run_step(name, cmd):
    print(f"\n=== Étape: {name} ===")
    print("Commande:", " ".join(cmd))
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"Échec étape: {name}")
        sys.exit(result.returncode)
    print(f"OK: {name}")

def main():
    for name, cmd in STEPS:
        run_step(name, cmd)
    print("\n Pipeline complet terminé avec succès.")

if __name__ == "__main__":
    main()