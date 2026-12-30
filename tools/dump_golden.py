"""Dump golden intermediate tensors for the Rust/wgpu parity tests.

Run with the verified Python env:
    INDEX_TTS_DIR=/path/to/index-tts python tools/dump_golden.py

Outputs .npy files (f32, C order) under .golden/ and meta.json with shapes.
"""
import json
import os
import sys

os.environ.setdefault("PYTHONUTF8", "1")

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IDX = os.environ.get("INDEX_TTS_DIR") or os.path.join(os.path.dirname(REPO), "index-tts")
CKPT = os.environ.get("INDEX_TTS_MODEL_DIR") or os.path.join(IDX, "checkpoints")
os.environ.setdefault("HF_HUB_CACHE", os.path.join(CKPT, "hf_cache"))
OUT = os.path.join(REPO, ".golden")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, IDX)

from indextts.infer_v2_5 import IndexTTS2  # noqa: E402

meta = {}


def save(name, t):
    if isinstance(t, torch.Tensor):
        arr = t.detach().float().cpu().numpy()
    else:
        arr = np.asarray(t, dtype=np.float32)
    np.save(os.path.join(OUT, name + ".npy"), np.ascontiguousarray(arr))
    meta[name] = list(arr.shape)
    print(f"{name}: {list(arr.shape)}")


def main():
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    os.chdir(IDX)
    tts = IndexTTS2(
        cfg_path="checkpoints/config.yaml",
        model_dir="checkpoints",
        use_bf16=False,
        use_qwen_emo=False,
        use_cuda_kernel=False,
    )
    dev = tts.device

    # ---------------- prompt encoding ----------------
    prompt = "examples/voice_01.wav"
    audio, sr = tts._load_and_cut_audio(prompt, 15, False)
    save("wav_22k", audio)
    audio_22k = torchaudio_resample(audio, sr, 22050)
    audio_16k = torchaudio_resample(audio, sr, 16000)
    save("wav_16k", audio_16k)

    inputs = tts.extract_features(audio_16k, sampling_rate=16000, return_tensors="pt")
    input_features = inputs["input_features"]
    attention_mask = inputs["attention_mask"]
    save("w2v_features", input_features)
    save("w2v_mask", attention_mask)
    with torch.no_grad():
        spk_cond_emb = tts.get_emb(input_features.to(dev), attention_mask.to(dev))
    save("w2v_emb", spk_cond_emb)

    ref_mel = tts.mel_fn(audio_22k.to(dev).float())
    save("ref_mel", ref_mel)
    ref_target_lengths = torch.LongTensor([ref_mel.size(2)]).to(dev)

    import torchaudio

    feat = torchaudio.compliance.kaldi.fbank(
        audio_16k.to(dev), num_mel_bins=80, dither=0, sample_frequency=16000
    )
    feat = feat - feat.mean(dim=0, keepdim=True)
    save("fbank", feat)
    with torch.no_grad():
        style = tts.campplus_model(feat.unsqueeze(0))
    save("style", style)

    with torch.no_grad():
        prompt_condition = tts.s2mel.models["length_regulator"](
            spk_cond_emb, ylens=ref_target_lengths, n_quantizers=3, f0=None
        )[0]
    save("prompt_condition", prompt_condition)

    # ---------------- text tokens ----------------
    text = "大家好，这是一段测试语音。"
    lang = "ZH"
    lang_prefix = f"<|{lang.lower()}|> "
    t = tts.text_process.clean_pattern.sub(lambda x: tts.text_process.char_rep_map[x.group()], text)
    t = tts.text_process.normalize(t)
    t = t.lower()
    import re as _re

    t = _re.sub(r"<\|([^|]+)\|>", lambda m: f"<|{m.group(1).upper()}|>", t)
    seg_text = tts.split_text_by_tokens(t, 120, lang_prefix)
    print("segments:", seg_text)
    tok_ids = tts.tokenizer.encode(lang_prefix + seg_text[0], allowed_special="all")
    save("text_ids", np.array(tok_ids, dtype=np.float32))
    from indextts.utils.tokenizer import lang_to_token

    save("lang_id", np.array([lang_to_token(lang)], dtype=np.float32))
    text_tokens = torch.IntTensor(tok_ids).unsqueeze(0).to(dev)
    text_tokens = torch.nn.functional.pad(text_tokens, (0, 1), value=1)
    save("text_tokens_padded", text_tokens)

    # ---------------- GPT ----------------
    with torch.no_grad():
        emo_cond_emb = spk_cond_emb  # emo_audio_prompt defaults to spk prompt
        cond_lengths = torch.tensor([spk_cond_emb.shape[-1]], device=dev)
        emo_cond_lengths = torch.tensor([emo_cond_emb.shape[-1]], device=dev)
        emovec = tts.gpt.merge_emovec(
            spk_cond_emb, emo_cond_emb, cond_lengths, emo_cond_lengths, alpha=1.0
        )
        save("emovec", emovec)
        spk_latent = tts.gpt.spk_emb_proj(style)
        if spk_latent.ndim != 3:
            spk_latent = spk_latent.unsqueeze(0)
        save("gpt_spk_latent", spk_latent)
        conds_latent = torch.cat(
            (
                spk_latent + emovec.unsqueeze(1),
                torch.zeros(spk_latent.size(0), 2, spk_latent.size(2), device=dev),
            ),
            1,
        )
        save("gpt_conds_latent", conds_latent)
        langs = torch.LongTensor([lang_to_token(lang)]).to(dev)
        input_ids, inputs_embeds, attention_mask_g = tts.gpt.prepare_gpt_inputs(
            conds_latent, text_tokens, langs
        )
        save("gpt_input_ids", input_ids)
        save("gpt_inputs_embeds", inputs_embeds)
        save("gpt_attention_mask", attention_mask_g)

        tts.gpt.inference_model.store_mel_emb(inputs_embeds)
        # Greedy decoding (deterministic oracle)
        out = tts.gpt.inference_model.generate(
            input_ids,
            bos_token_id=tts.gpt.start_mel_token,
            pad_token_id=tts.gpt.stop_mel_token,
            eos_token_id=tts.gpt.stop_mel_token,
            attention_mask=attention_mask_g,
            max_length=input_ids.shape[1] + 1500 - 1,
            do_sample=False,
            num_beams=1,
            num_return_sequences=1,
        )
        codes = out[:, input_ids.shape[1]:]
        save("gpt_greedy_codes", codes)
        print("greedy codes:", codes.shape, codes[0, :12].tolist(), "...", codes[0, -5:].tolist())

        # Deterministic beam=3 regression oracle (fixed length 40, no repetition penalty)
        beam_out = tts.gpt.inference_model.generate(
            input_ids,
            bos_token_id=tts.gpt.start_mel_token,
            pad_token_id=tts.gpt.stop_mel_token,
            eos_token_id=tts.gpt.stop_mel_token,
            attention_mask=attention_mask_g,
            max_new_tokens=40,
            do_sample=False,
            num_beams=3,
            repetition_penalty=1.0,
            num_return_sequences=1,
        )
        beam_codes = beam_out[:, input_ids.shape[1]:]
        save("gpt_beam3_det_codes", beam_codes)
        print("beam3 det codes:", beam_codes.shape, beam_codes[0, :12].tolist(), "...", beam_codes[0, -5:].tolist())

        # Teacher-forced logits on the generated sequence (prefix + codes)
        full_ids = torch.cat([input_ids, codes], dim=1)
        full_mask = torch.ones_like(full_ids)
        logits = tts.gpt.inference_model(
            full_ids, attention_mask=full_mask, use_cache=False
        ).logits
        save("gpt_logits", logits)

        # ---------------- codec ----------------
        code_len = int((codes[0] == tts.stop_mel_token).nonzero(as_tuple=False)[0].item()) if (codes[0] == tts.stop_mel_token).any() else codes.shape[1]
        codes_trim = codes[:, :code_len]
        s_infer = tts.semantic_codec.decode(codes_trim)
        save("s_infer", s_infer)
        print("s_infer:", s_infer.shape)

        # ---------------- s2mel ----------------
        target_lengths = torch.LongTensor([int(s_infer.shape[1] * 1.72)]).to(dev)
        cond = tts.s2mel.models["length_regulator"](
            s_infer, ylens=target_lengths, n_quantizers=3, f0=None
        )[0]
        save("s2mel_cond", cond)
        cat_condition = torch.cat([prompt_condition, cond], dim=1)
        save("s2mel_cat_condition", cat_condition)
        save("s2mel_target_lengths", target_lengths.float())

        torch.manual_seed(1234)
        z = torch.randn([1, 80, cat_condition.size(1)], device=dev)
        save("s2mel_noise", z)
        cfm = tts.s2mel.models["cfm"]
        mel = cfm.solve_euler(
            z.clone(),
            torch.LongTensor([cat_condition.size(1)]).to(dev),
            ref_mel,
            cat_condition,
            style,
            None,
            torch.linspace(0, 1, 26, device=dev),
            inference_cfg_rate=0.7,
        )
        save("s2mel_mel", mel)
        prompt_len = ref_mel.size(-1)
        vc_target = mel[:, :, prompt_len:]
        save("s2mel_vc_target", vc_target)

        # ---------------- bigvgan ----------------
        wav = tts.bigvgan(vc_target.float()).squeeze().unsqueeze(0)
        save("bigvgan_wav", wav)

    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("wrote", len(meta), "goldens")


def torchaudio_resample(x, sr, target):
    import torchaudio

    return torchaudio.transforms.Resample(sr, target)(x)


if __name__ == "__main__":
    main()
