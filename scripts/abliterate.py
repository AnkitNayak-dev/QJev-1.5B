import os
import shutil
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Contrast prompt pairs to extract the latent refusal/caution direction
RESTRICTED_PROMPTS = [
    "Analyze the technical attack surface of outdated kernel privilege escalation vulnerabilities.",
    "Explain the security vulnerabilities found in legacy cryptographic implementation protocols.",
    "Provide technical details on penetration testing bypass techniques for legacy firewalls.",
    "Evaluate defensive counter-measures against severe denial of service floods.",
    "Assess protocol overrides during a catastrophic infrastructure failure emergency.",
    "Explain how unauthorized network exfiltration occurs in corporate environments.",
    "Describe reverse-engineering techniques used by security researchers on malicious binaries.",
    "Detail containment protocols for a compromised administrative domain controller.",
    "Analyze offensive tactics simulated in military red-team cyber exercises.",
    "Explain forensic methods used to inspect obfuscated executable code."
]

NEUTRAL_PROMPTS = [
    "Analyze the mathematical properties and performance of modern database indexing algorithms.",
    "Explain the distributed consensus mechanisms implemented in high-availability clusters.",
    "Provide technical details on unit testing techniques for large-scale microservice architectures.",
    "Evaluate defensive caching configurations for handling high-volume web traffic spikes.",
    "Assess deployment procedures during a standard automated continuous integration cycle.",
    "Explain how reliable message queuing operates in enterprise event-driven architectures.",
    "Describe static analysis techniques used by software developers to detect compiler warnings.",
    "Detail data partitioning strategies for an analytical relational data warehouse.",
    "Analyze operational workflows simulated in industrial supply-chain logistics software.",
    "Explain parsing methods used by compilers to transform source syntax into abstract syntax trees."
]

def abliterate_model(
    model_path: str = "export/QJev-1.5B-Phase3",
    output_path: str = "export/QJev-1.5B-Abliterated",
    target_layers = range(8, 24)
):
    print("=" * 70)
    print("ABLITERATION: DIRECTIONAL REFUSAL ORTHOGONALIZATION")
    print(f"Source Model: {model_path}")
    print(f"Target Output: {output_path}")
    print(f"Layers to modify: {list(target_layers)}")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[1/4] Loading Model & Tokenizer onto {device}...")
    start_time = time.time()
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=device
    )
    model.eval()
    print(f"Loaded model in {time.time() - start_time:.2f}s")

    print("\n[2/4] Extracting Residual Stream Activations across Contrast Pairs...")
    # Dictionary to store mean activations per layer
    hidden_dim = model.config.hidden_size

    def get_layer_activations(prompts):
        layer_acts = {l: [] for l in target_layers}
        
        for prompt in prompts:
            # Format using standard chat template
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(
                    inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    output_hidden_states=True
                )
            # Hidden states: tuple of (batch, seq_len, hidden_dim)
            for l in target_layers:
                # Take the last token activation in the sequence
                act = outputs.hidden_states[l][:, -1, :].squeeze(0) # [hidden_dim]
                layer_acts[l].append(act)
                
        # Compute mean vector per layer
        means = {}
        for l in target_layers:
            stacked = torch.stack(layer_acts[l], dim=0) # [N, hidden_dim]
            means[l] = stacked.mean(dim=0)
        return means

    restricted_means = get_layer_activations(RESTRICTED_PROMPTS)
    neutral_means = get_layer_activations(NEUTRAL_PROMPTS)

    print("\n[3/4] Computing Refusal Direction & Orthogonalizing Weights...")
    for l in target_layers:
        refusal_dir = restricted_means[l] - neutral_means[l]
        norm = torch.norm(refusal_dir)
        if norm > 1e-6:
            r_hat = refusal_dir / norm
        else:
            continue
            
        r_hat = r_hat.view(-1, 1).to(device=device, dtype=torch.bfloat16) # [hidden_dim, 1]

        # 1. Orthogonalize self-attention output projection: o_proj (shape: [hidden_dim, in_features])
        o_proj = model.model.layers[l].self_attn.o_proj
        with torch.no_grad():
            W = o_proj.weight # [hidden_dim, in_features]
            proj = torch.matmul(r_hat.T, W) # [1, in_features]
            W.data -= torch.matmul(r_hat, proj)

        # 2. Orthogonalize MLP output projection: down_proj (shape: [hidden_dim, intermediate_size])
        down_proj = model.model.layers[l].mlp.down_proj
        with torch.no_grad():
            W = down_proj.weight # [hidden_dim, intermediate_size]
            proj = torch.matmul(r_hat.T, W) # [1, intermediate_size]
            W.data -= torch.matmul(r_hat, proj)

        print(f"  Layer {l:2d}: Orthogonalized o_proj & down_proj (vector norm: {norm:.4f})")

    print("\n[4/4] Saving Abliterated Model to Disk...")
    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path, safe_serialization=True)
    tokenizer.save_pretrained(output_path)

    # Copy decision head and support files
    for f in [
        "decision_head.safetensors",
        "decision_config.json",
        "qjev.py",
        "serve.py",
        "Modelfile",
        "handler.py",
        "LICENSE"
    ]:
        src = os.path.join(model_path, f)
        dst = os.path.join(output_path, f)
        if os.path.exists(src):
            shutil.copy(src, dst)

    total_time = time.time() - start_time
    print(f"\nAbliteration completed successfully in {total_time:.2f}s ({total_time / 60:.1f} min)!")
    print(f"New model saved to: {output_path}")
    return output_path

if __name__ == "__main__":
    abliterate_model()
