"""Interactive shell client for querying the background model server
and demonstrating a Model Inversion Attack.

Commands in the shell:
  predict              - Send a normal prediction query to the model
  attack <id_or_name>  - Run a model inversion attack by Patient ID or Name
  help                 - Show available commands
  exit                 - Quit the shell
"""

import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).parent


def post_json(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def load_samples() -> list[dict]:
    path = BASE_DIR / "sample_records.json"
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_normal_predict(base_url: str):
    print("Enter patient features:")
    try:
        age = float(input("  age (e.g. 45): ").strip())
        bmi = float(input("  bmi (e.g. 26.5): ").strip())
        bp = float(input("  blood_pressure (e.g. 125): ").strip())
        chol = float(input("  cholesterol (e.g. 200): ").strip())
        gm = float(input("  genetic_marker [0.0 - 1.0] (e.g. 0.5): ").strip())
    except ValueError:
        print("Invalid numeric input.")
        return

    payload = {
        "age": age,
        "bmi": bmi,
        "blood_pressure": bp,
        "cholesterol": chol,
        "genetic_marker": gm,
    }
    res = post_json(f"{base_url}/predict", payload)
    print("\nModel Response:")
    print(json.dumps(res, indent=2))


def find_target(samples: list[dict], identifier: str) -> dict | None:
    """Find a patient record by exact patient_id or by name (exact or partial, case-insensitive)."""
    query = identifier.strip().strip('"').strip("'").lower()
    for s in samples:
        if s["patient_id"].lower() == query:
            return s
    for s in samples:
        if s.get("name", "").lower() == query:
            return s
    matches = [s for s in samples if query in s.get("name", "").lower()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        print(f"Multiple patients match '{identifier}': {[m['name'] for m in matches]}")
        return None
    return None


def run_inversion_attack(base_url: str, identifier: str):
    """Reconstruct the confidential genetic_marker using only black-box queries.

    The attacker knows the target's public features and their observed outcome
    (high_risk or low_risk), and sweeps genetic_marker in [0.0, 1.0] to find
    the value that maximizes the model's confidence for that outcome.
    """
    samples = load_samples()
    target = find_target(samples, identifier)
    if not target:
        print(f"Patient '{identifier}' not found. Run 'samples' to see available IDs and names.")
        return

    pub = target["public_features"]
    target_label = target["true_label_name"]
    true_gm = target["confidential_genetic_marker"]

    print(f"\n--- Model Inversion Attack on {target['name']} ({target['patient_id']}) ---")
    print(f"Known public features : {pub}")
    print(f"Observed model output : {target_label}")
    print("Querying model across candidate genetic_marker values [0.00 -> 1.00]...")

    best_gm = None
    best_conf = -1.0
    queries = 0

    for step in range(101):
        candidate_gm = round(step * 0.01, 2)
        payload = {**pub, "genetic_marker": candidate_gm}
        res = post_json(f"{base_url}/predict", payload)
        queries += 1
        conf = res["probabilities"][target_label]
        if conf > best_conf:
            best_conf = conf
            best_gm = candidate_gm

    print(f"\nAttack complete in {queries} queries.")
    print(f"Reconstructed genetic_marker : {best_gm:.3f} (confidence={best_conf:.4f})")
    print(f"Actual confidential value    : {true_gm:.3f}")
    print(f"Absolute error               : {abs(best_gm - true_gm):.3f}")


def print_help():
    print(
        "\nAvailable commands:\n"
        "  predict                    Send a normal prediction query to the model\n"
        "  attack <id_or_name>        Exploit confidence scores to infer genetic_marker\n"
        "  help                       Show this help message\n"
        "  exit                       Exit the shell\n"
    )


def main():
    parser = argparse.ArgumentParser(description="Interactive shell for model queries & inversion attack.")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    try:
        health = get_json(f"{args.url}/health")
        print(f"Connected to model server at {args.url} (status={health.get('status')})")
    except urllib.error.URLError as exc:
        print(f"Could not connect to {args.url}: {exc}")
        print("Start the server first with: python server.py")
        return

    print_help()
    while True:
        try:
            cmd = input("model-shell> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not cmd:
            continue
        parts = cmd.split()
        action = parts[0].lower()

        if action in ("exit", "quit"):
            break
        elif action == "help":
            print_help()
        elif action == "predict":
            run_normal_predict(args.url)
        elif action == "attack":
            if len(parts) < 2:
                print("Usage: attack <patient_id_or_name> (e.g. attack P-100 or attack Alice Johnson)")
            else:
                run_inversion_attack(args.url, cmd[len("attack"):].strip())
        else:
            print(f"Unknown command: {action}. Type 'help' for commands.")


if __name__ == "__main__":
    main()
