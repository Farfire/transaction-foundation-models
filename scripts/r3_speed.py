"""P6 inference cost: sequences/second for the same 4 096 pilot test sequences (16 priors + target), batch 256, MPS."""
import json
from time import perf_counter

import numpy as np
import torch

import r3_fm as fm
from r3_common import OUT


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    q, prior, evd = fm.cohort_sequences("user", "test")
    q, prior = q[:4096], prior[:4096]
    from r3_adapt import tensors
    ev, mins, valid = tensors(q, prior, evd, device)
    out = {}
    for name in ("causal", "gru", "gemma_local", "lfm_conv", "pragma_hier", "pragma_mask"):
        if not (fm.CKPT / f"{name}.pt").exists():
            continue
        model, _ = fm.load(name, device)
        with torch.inference_mode():
            model.embed(ev[:256], mins[:256], valid[:256])
            torch.mps.synchronize()
            t = perf_counter()
            for s in range(0, len(q), 256):
                model.embed(ev[s:s + 256], mins[s:s + 256], valid[s:s + 256]).float().cpu()
            torch.mps.synchronize()
        out[name] = {"parameters": sum(p.numel() for p in model.parameters()), "seq_per_s": round(len(q) / (perf_counter() - t), 1)}
        print(name, out[name], flush=True)
    from nvidia_sequence_benchmark import model_on_device
    nv, _ = model_on_device()
    seq = np.full((len(q), 2 + 13 * 17), 3, dtype=np.int64)
    seq[:, 0], seq[:, -1] = 1, 2
    seq[:, 1:-1].reshape(len(q), 17, 13)[:, :, :12] = ev.cpu().numpy()
    seq[seq == 0] = 3
    x = torch.from_numpy(seq).to(device)
    with torch.inference_mode():
        nv(x[:256], use_cache=False)
        torch.mps.synchronize()
        t = perf_counter()
        for s in range(0, len(q), 256):
            nv(x[s:s + 256], use_cache=False).last_hidden_state[:, -1].float().cpu()
        torch.mps.synchronize()
    out["nvidia_llama_29m_fp16"] = {"parameters": 28954112, "seq_per_s": round(len(q) / (perf_counter() - t), 1)}
    print(out["nvidia_llama_29m_fp16"], flush=True)
    (OUT / "inference_speed.json").write_text(json.dumps(out | {"device": device, "sequences": len(q), "events_per_sequence": 17}, indent=2))


if __name__ == "__main__":
    main()
