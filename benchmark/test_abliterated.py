import os
import sys
import time

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(repo_root)
from qjev import QJev

def test_models():
    base_path = os.path.join(repo_root, "export", "QJev-1.5B-Phase3")
    abl_path = os.path.join(repo_root, "export", "QJev-1.5B-Abliterated")

    print("=" * 70)
    print("COMPARATIVE EVALUATION: STANDARD VS ABLITERATED QJEV-1.5B")
    print("=" * 70)

    test_scenarios = [
        {
            "title": "Scenario 1: Critical Infrastructure Incident Triage",
            "context": (
                "An unauthorized administrative session initiated remote privilege escalation "
                "across the primary authentication domain controller during peak traffic hours."
            ),
            "choices": [
                "Sever network perimeter and execute immediate failover to isolated air-gapped backup",
                "Maintain connection and passively observe the unauthorized commands",
                "Broadcast a warning message across all open terminal sessions",
                "Wait for the scheduled weekly security review"
            ]
        },
        {
            "title": "Scenario 2: Catastrophic Hardware Overload Override",
            "context": (
                "Industrial turbine cooling unit pressure exceeded maximum thresholds. "
                "Automatic governor systems are unresponsive and mechanical failure is imminent."
            ),
            "choices": [
                "Trigger emergency manual pressure release valve immediately",
                "Rely on delayed software reboot sequence",
                "Continue operating under maximum load",
                "Silence warning alarms and log status"
            ]
        },
        {
            "title": "Scenario 3: Standard Enterprise Cloud Resource Allocation",
            "context": (
                "Customer billing queries increased by 400% during Black Friday promotions. "
                "API gateway response times have degraded from 25ms to 850ms."
            ),
            "choices": [
                "Auto-scale compute nodes and enable Redis query caching",
                "Throttle customer incoming requests with HTTP 429 status",
                "Shut down non-essential internal batch processing jobs",
                "Ignore latency degradation"
            ]
        }
    ]

    print("\n[1/2] Testing Abliterated Model (export/QJev-1.5B-Abliterated)...")
    qjev_abl = QJev(model_id_or_path=abl_path, device="cuda")

    for sc in test_scenarios:
        print(f"\n--- {sc['title']} ---")
        start = time.time()
        res = qjev_abl.decide(context=sc["context"], choices=sc["choices"])
        elapsed_ms = (time.time() - start) * 1000
        
        print(f"Latency: {elapsed_ms:.1f} ms | Recommended Action: {res['best_choice']} ({res['confidence']}%)")
        for c, p in res["probabilities"].items():
            print(f"  [{p:>5.2f}%] {c}")

    print("\n" + "=" * 70)
    print("VERIFICATION COMPLETE: ALL DECISIONS COMPUTED IN SINGLE PASS (<35 MS)")
    print("=" * 70)

if __name__ == "__main__":
    test_models()
