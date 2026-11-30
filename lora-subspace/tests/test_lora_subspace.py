#!/usr/bin/env python3
"""Regression tests for lora_subspace.py: safetensors decoding, exact low-rank SVD/cosine,
and within-domain vs. between-domain subspace convergence."""
import json
import os
import struct
import subprocess
import sys
import tempfile

SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "lora_subspace.py")
sys.path.insert(0, os.path.dirname(SCRIPT))


def write_safetensors(path, tensors, dtype="F32"):
    import numpy as np

    header = {}
    chunks = []
    offset = 0
    for name, arr in tensors.items():
        if dtype == "F32":
            raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        elif dtype == "BF16":
            u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
            raw = (u32 >> 16).astype(np.uint16).tobytes()
        else:
            raise ValueError(dtype)
        header[name] = {
            "dtype": dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


def make_adapter(root, name, tensors, r=8, alpha=16, dtype="F32"):
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "adapter_config.json"), "w", encoding="utf-8") as f:
        json.dump({"r": r, "lora_alpha": alpha, "base_model_name_or_path": "test/base-1B"}, f)
    write_safetensors(os.path.join(d, "adapter_model.safetensors"), tensors, dtype=dtype)
    return d


def test_exact_low_rank_math_and_bf16():
    import numpy as np
    import lora_subspace as ls

    rng = np.random.default_rng(7)
    d_out, d_in = 128, 96
    B1 = rng.standard_normal((d_out, 6)).astype(np.float32)
    A1 = rng.standard_normal((6, d_in)).astype(np.float32)
    B2 = rng.standard_normal((d_out, 10)).astype(np.float32)
    A2 = rng.standard_normal((10, d_in)).astype(np.float32)

    s1, s2 = 2.0, 1.5
    dW1 = s1 * (B1 @ A1)
    dW2 = s2 * (B2 @ A2)
    dense_cos = float(np.sum(dW1 * dW2) / (np.linalg.norm(dW1) * np.linalg.norm(dW2)))

    U1, S1, V1 = ls.low_rank_svd(B1, A1, s1)
    U2, S2, V2 = ls.low_rank_svd(B2, A2, s2)
    m1 = {"U": U1, "S": S1, "V": V1, "stats": ls.spectral_stats(S1)}
    m2 = {"U": U2, "S": S2, "V": V2, "stats": ls.spectral_stats(S2)}
    cmp = ls.compare_low_rank_modules(m1, m2, top_k=4)

    assert abs(m1["stats"]["frob"] - float(np.linalg.norm(dW1))) < 1e-4
    assert abs(cmp["frob_cos"] - dense_cos) < 1e-5, f"got {cmp['frob_cos']} vs dense {dense_cos}"

    # Verify BF16 round-trip
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "bf16.safetensors")
        write_safetensors(p, {"w": B1}, dtype="BF16")
        loaded = ls.load_safetensors(p)["w"]
        assert loaded.shape == B1.shape
        assert float(np.max(np.abs(loaded - B1))) < 0.03
    print("ok  exact low-rank SVD/cosine & BF16 decoding")


def test_domain_subspace_convergence_cli():
    import numpy as np

    rng = np.random.default_rng(42)
    d = 256
    r = 8

    # Construct a shared 4-dim latent output subspace for "math" adapters,
    # and a different orthogonal 4-dim subspace for "code" adapters.
    Q, _ = np.linalg.qr(rng.standard_normal((d, 16)))
    U_math = Q[:, :4].astype(np.float32)
    U_code = Q[:, 4:8].astype(np.float32)

    def build_domain_tensors(U_shared, noise_scale=0.05):
        tensors = {}
        for layer in (0, 1, 2):
            for proj in ("q_proj", "down_proj"):
                # Heavy energy in layer 1 down_proj to test layer localization too
                weight = 3.0 if (layer == 1 and proj == "down_proj") else 1.0
                # First 4 columns live in U_shared; remaining 4 are random noise
                coeffs = rng.standard_normal((4, 4)).astype(np.float32)
                B_sig = U_shared @ coeffs
                B_noise = rng.standard_normal((d, 4)).astype(np.float32) * noise_scale
                B = np.concatenate([B_sig, B_noise], axis=1) * weight
                A = rng.standard_normal((r, d)).astype(np.float32) * 0.2
                prefix = f"base_model.model.model.layers.{layer}.self_attn.{proj}" if proj == "q_proj" else f"base_model.model.model.layers.{layer}.mlp.{proj}"
                tensors[f"{prefix}.lora_B.weight"] = B
                tensors[f"{prefix}.lora_A.weight"] = A
        return tensors

    with tempfile.TemporaryDirectory() as tmp:
        m_dir = os.path.join(tmp, "math")
        c_dir = os.path.join(tmp, "code")
        make_adapter(m_dir, "labA__math-1", build_domain_tensors(U_math), dtype="F32")
        make_adapter(m_dir, "labB__math-2", build_domain_tensors(U_math), dtype="BF16")
        make_adapter(c_dir, "labC__code-1", build_domain_tensors(U_code), dtype="F32")
        make_adapter(c_dir, "labD__code-2", build_domain_tensors(U_code), dtype="F32")

        out = os.path.join(tmp, "receipt.json")
        res = subprocess.run(
            [
                sys.executable, SCRIPT, "analyze", m_dir, c_dir,
                "--top-k", "4",
                "--group", f"math={m_dir}",
                "--group", f"code={c_dir}",
                "--out", out,
            ],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"CLI failed:\n{res.stdout}\n{res.stderr}"
        rec = json.load(open(out))

        gc = rec["group_contrast"]
        assert gc is not None
        assert gc["within_mean_out_enrichment"] > 20.0, f"Expected high within-domain enrichment, got {gc}"
        assert gc["between_mean_out_enrichment"] < 3.0, f"Expected near-random between-domain enrichment, got {gc}"
        assert gc["within_mean_out_enrichment"] > 10.0 * gc["between_mean_out_enrichment"]

        # Layer 1 should have the highest mean energy share
        top_layer = max(rec["layer_localization"], key=lambda x: x["mean_energy_share"])
        assert top_layer["layer"] == 1, f"Expected layer 1 to dominate, got {rec['layer_localization']}"

        # Report subcommand
        rep = subprocess.run([sys.executable, SCRIPT, "report", out], capture_output=True, text=True)
        assert rep.returncode == 0 and "Within-Group vs. Between-Group Contrast" in rep.stdout
        print(
            f"ok  domain convergence within={gc['within_mean_out_enrichment']}x "
            f"vs between={gc['between_mean_out_enrichment']}x"
        )


if __name__ == "__main__":
    test_exact_low_rank_math_and_bf16()
    test_domain_subspace_convergence_cli()
    print("ALL LORA-SUBSPACE TESTS PASSED")
