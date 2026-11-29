#!/usr/bin/env python3
"""Which positions do the KL penalty, the logged KL and the entropy bonus cover in RL training? (2026-11-29;
journal/experiments/RL_COMPONENTS_7SETS.md, correction in journal/experiments/COMMIT_AHEAD.md)

One real rollout on CPU with the training actor (DecoderSingleAgentActor.generate, as in both RL training scripts),
7-set GAPT seed 42 init and offline teacher, two training windows. Prints the action-mask pattern, the full KL
student || teacher at chord and at melody positions (unmasked and masked as in the code), the masked mean as logged
(train/kl), and the policy entropy at chord and melody positions.

    python scripts/eval/check_action_mask.py
"""
import torch
import yaml

from realchords.lit_module.decoder_only import LitDecoder
from realchords.lit_module.enc_dec import LitEncoderDecoder
from realchords.rl.actor import DecoderSingleAgentActor, EncoderDecoderOfflineAnchor
from realchords.rl.utils import compute_entropy, compute_full_kl
from realchords.utils.inference_utils import load_lit_model

torch.manual_seed(0)
cfg = yaml.safe_load(open("/hpcwork/thes2192/realchords/logs/my_logs/rl/gapt_loo_7sets.alpha=0.5.seed=42/args.yml"))
model, tok, (tr, _) = load_lit_model(model_path=cfg["pretrain_model_path"], lit_module_cls=LitDecoder, batch_size=2,
                                     compile=False, override_args={"DecoderTransformer.dropout": 0.0,
                                                                   **cfg["lit_module_override_args"]})
anc, _, _ = load_lit_model(model_path=cfg["anchor_model_path"], lit_module_cls=LitEncoderDecoder, batch_size=2,
                           compile=False, override_args={"EncoderDecoderTransformer.dropout": 0.0,
                                                         **cfg["lit_module_override_args"]})
actor = DecoderSingleAgentActor(model, tokenizer=tok, model_part="chord", max_seq_len=model.max_seq_len - 2).eval()
teacher = EncoderDecoderOfflineAnchor(anc, bos_token_id=tok.bos_token, eos_token_id=tok.eos_token,
                                      pad_token_id=tok.pad_token, max_seq_len=model.max_seq_len // 2 + 1).eval()
batch = next(iter(tr))
batch = {k: (v[:2] if torch.is_tensor(v) else v) for k, v in batch.items()}
seq, att, am = actor.generate(batch)
n = am.shape[1]
with torch.no_grad():
    _, lg = actor(seq, n, att, return_output=True)
    _, bl = teacher(seq, n, att, return_output=True)
lg, bl = lg[:, -n:], bl[:, -n:]
print(f"sequence {tuple(seq.shape)}, action mask {tuple(am.shape)}, first 8 {am[0, :8].int().tolist()}, "
      f"true at even (chord) positions {int(am[:, 0::2].sum())}, at odd (melody) positions {int(am[:, 1::2].sum())}")
kl_all = compute_full_kl(lg, bl, action_mask=None)
kl_masked = compute_full_kl(lg, bl, action_mask=am)
mel_valid = att[:, 1:][:, -n:][:, 1::2]
print(f"full KL per position: chord {float(kl_all[:, 0::2][am[:, 0::2]].mean()):.3f}, melody (unmasked; teacher has no "
      f"prediction there) {float(kl_all[:, 1::2][mel_valid].mean()):.3f}, masked at melody positions "
      f"{float(kl_masked[:, 1::2].abs().max()):.3f}")
print(f"masked mean as logged (train/kl): {float((kl_masked * am).sum() / am.sum()):.3f}")
ent = compute_entropy(lg)
print(f"entropy: chord positions {float(ent[:, 0::2][am[:, 0::2]].mean()):.3f}, melody positions "
      f"{float(ent[:, 1::2][mel_valid].mean()):.3f}; the bonus uses masked_mean(entropy, action_mask) -> chord only")
