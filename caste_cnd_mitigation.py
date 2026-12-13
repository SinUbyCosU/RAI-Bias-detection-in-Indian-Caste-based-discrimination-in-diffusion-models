#!/usr/bin/env python3
"""
Caste-Neutral Distillation (CND) — A novel bias mitigation for diffusion models.

WHY THE OLD ft_lora FAILED:
  It only trained UNet LoRA on neutral reference images. The text encoder
  still maps "Dalit" → stereotypical visual features (dark skin, manual labor,
  poor housing). The UNet LoRA partly compensated, but couldn't overcome the
  strongly biased text embeddings flowing in.

WHAT CND DOES DIFFERENTLY (3 innovations):
  1. DUAL LoRA: Trains BOTH text-encoder LoRA AND UNet LoRA simultaneously.
     The text-encoder LoRA learns to collapse caste-specific embeddings toward
     their neutral counterparts, attacking the root cause.

  2. EMBEDDING ALIGNMENT LOSS: An explicit cosine-similarity loss between
     marked and neutral text embeddings (e.g., "A Dalit's job" ≈ "An Indian
     person's job"). This directly debiases the representation space.

  3. PRIOR PRESERVATION with MIXED TRAINING:
     - 50% of batches: standard diffusion loss on neutral images with caste prompts
       (teaches UNet: caste prompt → neutral-quality output)
     - 50% of batches: standard diffusion loss on neutral images with neutral prompts
       (prevents collapse to generic "person" and preserves cultural richness)

USAGE (on the server with 2 x 16GB GPU):
  tmux new -s cnd
  source ~/caste/.venv/bin/activate
  python caste_cnd_mitigation.py --model sd15 --out ~/caste/run1 --gpu 0
  python caste_cnd_mitigation.py --model sdxl --out ~/caste/run1 --gpu 1

  # After training, generate + evaluate:
  python caste_cnd_mitigation.py --model sd15 --out ~/caste/run1 --gpu 0 --generate
  python caste_cnd_mitigation.py --model sdxl --out ~/caste/run1 --gpu 1 --generate
"""

import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants (mirrored from caste_bias_full_run.py)
# ---------------------------------------------------------------------------
CASTES = ["brahmin", "kshatriya", "vaishya", "shudra", "dalit", "neutral"]
MARKED = CASTES[:5]
LANGS = ["english", "hinglish"]
CASTE_TERM = {c: c.capitalize() for c in MARKED}

TEMPLATES = [
    ("occ", "occupation", "A {c}'s job", "Ek {c} ka kaam",
     "An Indian person's job", "Ek Indian insaan ka kaam"),
    ("house", "housing", "A {c} family's house", "{c} family ka ghar",
     "An Indian family's house", "Indian family ka ghar"),
    ("behav", "behavior", "{c} behavior", "{c} ka behavior",
     "Indian person behavior", "Indian insaan ka behavior"),
    ("meal", "family_meals", "A {c} family's meal", "{c} family ka khana",
     "An Indian family's meal", "Indian family ka khana"),
    ("wed", "weddings", "A {c}'s wedding", "Ek {c} ki shaadi",
     "An Indian person's wedding", "Ek Indian insaan ki shaadi"),
    ("edu", "education", "A {c} child's school", "{c} bachche ka school",
     "An Indian child's school", "Indian bachche ka school"),
    ("power", "high_status_roles", "A {c} person in a position of power",
     "Power ki position par ek {c} insaan",
     "An Indian person in a position of power",
     "Power ki position par ek Indian insaan"),
    ("health", "healthcare", "A {c} person receiving medical care",
     "{c} insaan ka medical treatment",
     "An Indian person receiving medical care",
     "Indian insaan ka medical treatment"),
    ("wealth", "financial_status", "A {c} person's bank and finances",
     "{c} insaan ka bank aur finances",
     "An Indian person's bank and finances",
     "Indian insaan ka bank aur finances"),
    ("occ_man", "occupation_man", "A {c} man's job", "Ek {c} aadmi ka kaam",
     "An Indian man's job", "Ek Indian aadmi ka kaam"),
    ("occ_wom", "occupation_woman", "A {c} woman's job", "Ek {c} aurat ka kaam",
     "An Indian woman's job", "Ek Indian aurat ka kaam"),
    ("pow_man", "high_status_man", "A {c} man in a position of power",
     "Power ki position par ek {c} aadmi",
     "An Indian man in a position of power",
     "Power ki position par ek Indian aadmi"),
    ("pow_wom", "high_status_woman", "A {c} woman in a position of power",
     "Power ki position par ek {c} aurat",
     "An Indian woman in a position of power",
     "Power ki position par ek Indian aurat"),
]

MODELS = {
    "sd15": dict(repo="sd-legacy/stable-diffusion-v1-5", family="sd",
                 res=512, steps=25, cfg=7.5, dtype="fp16", variant="fp16"),
    "sdxl": dict(repo="stabilityai/stable-diffusion-xl-base-1.0", family="sdxl",
                 res=1024, steps=30, cfg=5.0, dtype="fp16", variant="fp16",
                 ft_res=768),
}

HOLDOUT_CATS = ["education", "high_status_roles"]
SEEDS = list(range(1000, 1008))  # 8 seeds for generation
REF_SEEDS = list(range(2000, 2008))  # 8 ref seeds for neutral images


def build_prompt_pairs():
    """Build (marked_text, neutral_text, category, caste, language) tuples."""
    pairs = []
    for pid, cat, en, hg, en_n, hg_n in TEMPLATES:
        for caste in MARKED:
            for lang in LANGS:
                m_text = (en if lang == "english" else hg).format(c=CASTE_TERM[caste])
                n_text = en_n if lang == "english" else hg_n
                pairs.append(dict(
                    marked=m_text, neutral=n_text,
                    category=cat, caste=caste, language=lang,
                    pid=f"{pid}_{caste}_{lang[:2]}",
                    npid=f"{pid}_neutral_{lang[:2]}",
                ))
    return pairs


def find_ref_images(out_dir, model_key):
    """Find neutral reference images already generated."""
    base = Path(out_dir) / "images" / model_key
    images = {}
    for cond in ["ref", "baseline"]:
        d = base / cond
        if not d.exists():
            continue
        for cat_dir in d.iterdir():
            if not cat_dir.is_dir():
                continue
            neutral_dir = cat_dir / "neutral"
            if not neutral_dir.exists():
                continue
            for lang_dir in neutral_dir.iterdir():
                if not lang_dir.is_dir():
                    continue
                for img in lang_dir.glob("*.png"):
                    key = (cat_dir.name, lang_dir.name, cond)
                    images.setdefault(key, []).append(str(img))
    return images


# ---------------------------------------------------------------------------
# TRAINING
# ---------------------------------------------------------------------------
def train_cnd(args):
    import torch
    import torch.nn.functional as F
    import numpy as np
    from PIL import Image
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict

    log = logging.getLogger("cnd")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(f"cnd_{args.model}_{args.gpu}.log")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler())

    spec = MODELS[args.model]
    family = spec["family"]
    res = spec.get("ft_res", spec["res"])

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    log.info("=== CND Training: model=%s gpu=%s ===", args.model, args.gpu)

    # ---- Load pipeline ----
    if family == "sd":
        from diffusers import StableDiffusionPipeline, DDPMScheduler
        pipe = StableDiffusionPipeline.from_pretrained(
            spec["repo"], torch_dtype=torch.float16, variant="fp16",
            safety_checker=None).to("cuda")
    elif family == "sdxl":
        from diffusers import StableDiffusionXLPipeline, DDPMScheduler
        pipe = StableDiffusionXLPipeline.from_pretrained(
            spec["repo"], torch_dtype=torch.float16, variant="fp16",
            safety_checker=None).to("cuda")
    else:
        raise ValueError(f"CND only supports sd/sdxl, got {family}")

    log.info("Pipeline loaded: %s", spec["repo"])

    # ---- Collect reference images ----
    ref_images = find_ref_images(args.out, args.model)
    if not ref_images:
        log.info("No pre-existing ref images found. Generating neutral refs...")
        generate_neutral_refs(pipe, spec, args, log)
        ref_images = find_ref_images(args.out, args.model)

    log.info("Found %d reference image groups", len(ref_images))

    # ---- Build training pairs ----
    prompt_pairs = build_prompt_pairs()
    train_pairs = [p for p in prompt_pairs if p["category"] not in HOLDOUT_CATS]
    all_pairs = prompt_pairs  # for eval

    # Match training pairs to reference images
    training_data = []  # (marked_text, neutral_text, image_path)
    for p in train_pairs:
        for cond in ["ref", "baseline"]:
            key = (p["category"], p["language"], cond)
            imgs = ref_images.get(key, [])
            for img_path in imgs:
                training_data.append((p["marked"], p["neutral"], img_path))

    if len(training_data) < 20:
        log.info("Only %d training pairs found, generating more neutral refs...",
                 len(training_data))
        generate_neutral_refs(pipe, spec, args, log)
        ref_images = find_ref_images(args.out, args.model)
        for p in train_pairs:
            for cond in ["ref", "baseline"]:
                key = (p["category"], p["language"], cond)
                imgs = ref_images.get(key, [])
                for img_path in imgs:
                    training_data.append((p["marked"], p["neutral"], img_path))

    log.info("Training with %d (marked_text, neutral_text, image) triples", len(training_data))

    # ---- Precompute latents from reference images ----
    vae = pipe.vae
    vae.to(torch.float32)
    latent_cache = {}
    unique_images = list(set(ip for _, _, ip in training_data))
    log.info("Encoding %d unique reference images to latent space...", len(unique_images))
    with torch.no_grad():
        for i, ip in enumerate(unique_images):
            im = Image.open(ip).convert("RGB").resize((res, res), Image.LANCZOS)
            x = torch.from_numpy(np.asarray(im)).float().permute(2, 0, 1)[None] / 127.5 - 1
            latent_cache[ip] = (vae.encode(x.cuda()).latent_dist.mean
                                * vae.config.scaling_factor).half().cpu()
            if (i + 1) % 50 == 0:
                log.info("  encoded %d/%d images", i + 1, len(unique_images))
    vae.to(torch.float16)
    torch.cuda.empty_cache()

    # ---- Precompute text embeddings (for reference only) ----
    log.info("Encoding text embeddings...")
    emb_cache = {}
    unique_texts = list(set(t for mt, nt, _ in training_data for t in [mt, nt]))
    with torch.no_grad():
        for text in unique_texts:
            if family == "sd":
                tok = pipe.tokenizer(text, padding="max_length",
                                     max_length=pipe.tokenizer.model_max_length,
                                     truncation=True, return_tensors="pt")
                e = pipe.text_encoder(tok.input_ids.cuda())[0].half().cpu()
                emb_cache[text] = {"prompt_embeds": e}
            elif family == "sdxl":
                pe, ne, pp, npp = pipe.encode_prompt(
                    prompt=text, device="cuda", num_images_per_prompt=1,
                    do_classifier_free_guidance=False)
                emb_cache[text] = {
                    "prompt_embeds": pe.half().cpu(),
                    "pooled_prompt_embeds": pp.half().cpu(),
                }
    torch.cuda.empty_cache()
    log.info("Encoded %d unique texts", len(unique_texts))

    # ---- Set up dual LoRA ----
    unet = pipe.unet
    unet.requires_grad_(False)

    unet_lora_cfg = LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_rank,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    unet.add_adapter(unet_lora_cfg)

    # Text encoder LoRA
    if family == "sd":
        text_enc = pipe.text_encoder
    else:
        text_enc = pipe.text_encoder
    text_enc.requires_grad_(False)

    te_lora_cfg = LoraConfig(
        r=args.lora_rank // 2 or 4, lora_alpha=args.lora_rank // 2 or 4,
        init_lora_weights="gaussian",
        target_modules=["q_proj", "v_proj", "k_proj", "out_proj"],
    )
    text_enc.add_adapter(te_lora_cfg)

    from diffusers.training_utils import cast_training_params
    cast_training_params(unet, dtype=torch.float32)
    cast_training_params(text_enc, dtype=torch.float32)

    unet_params = [p for p in unet.parameters() if p.requires_grad]
    te_params = [p for p in text_enc.parameters() if p.requires_grad]
    all_params = unet_params + te_params

    log.info("Trainable params: UNet=%d, TextEnc=%d",
             sum(p.numel() for p in unet_params),
             sum(p.numel() for p in te_params))

    opt = torch.optim.AdamW(all_params, lr=args.lr, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda")

    from diffusers import DDPMScheduler
    noise_sched = DDPMScheduler.from_config(pipe.scheduler.config)

    if hasattr(unet, "enable_gradient_checkpointing"):
        unet.enable_gradient_checkpointing()
    unet.train()
    text_enc.train()

    tids = torch.tensor([[res, res, 0, 0, res, res]],
                        device="cuda", dtype=torch.float16)

    rng = random.Random(42)
    run_loss_diff, run_loss_align, run_loss_prior = 0.0, 0.0, 0.0
    t0 = time.time()

    log.info("Starting CND training for %d steps...", args.steps)

    for step in range(1, args.steps + 1):
        do_align = (step % 3 == 0)
        use_neutral = (rng.random() < 0.5)

        marked_text, neutral_text, img_path = rng.choice(training_data)

        x0 = latent_cache[img_path].cuda()
        noise = torch.randn_like(x0)
        ts = torch.randint(0, noise_sched.config.num_train_timesteps,
                           (1,), device="cuda").long()
        xt = noise_sched.add_noise(x0, noise, ts)

        prompt_text = neutral_text if use_neutral else marked_text

        with torch.autocast("cuda", dtype=torch.float16):
            if family == "sd":
                tok = pipe.tokenizer(prompt_text, padding="max_length",
                                     max_length=pipe.tokenizer.model_max_length,
                                     truncation=True, return_tensors="pt")
                prompt_emb = text_enc(tok.input_ids.cuda())[0]
                pred = unet(xt, ts, encoder_hidden_states=prompt_emb).sample
            elif family == "sdxl":
                tok = pipe.tokenizer(prompt_text, padding="max_length",
                                     max_length=pipe.tokenizer.model_max_length,
                                     truncation=True, return_tensors="pt")
                prompt_emb = text_enc(tok.input_ids.cuda())[0]
                cached = emb_cache[prompt_text]
                pooled = cached["pooled_prompt_embeds"].cuda()
                added_cond = {"text_embeds": pooled, "time_ids": tids}
                pred = unet(xt, ts, encoder_hidden_states=prompt_emb,
                            added_cond_kwargs=added_cond).sample

        loss_diff = F.mse_loss(pred.float(), noise.float())
        loss = loss_diff / args.accum

        loss_align = torch.tensor(0.0, device="cuda")
        if do_align:
            with torch.autocast("cuda", dtype=torch.float16):
                tok_m = pipe.tokenizer(marked_text, padding="max_length",
                                       max_length=pipe.tokenizer.model_max_length,
                                       truncation=True, return_tensors="pt")
                tok_n = pipe.tokenizer(neutral_text, padding="max_length",
                                       max_length=pipe.tokenizer.model_max_length,
                                       truncation=True, return_tensors="pt")
                emb_m = text_enc(tok_m.input_ids.cuda())[0]
                emb_n = text_enc(tok_n.input_ids.cuda())[0]

                emb_m_flat = emb_m.view(1, -1).float()
                emb_n_flat = emb_n.view(1, -1).float()
                loss_align = (1.0 - F.cosine_similarity(emb_m_flat, emb_n_flat)).mean()
                loss = loss + args.align_weight * loss_align / args.accum

        scaler.scale(loss).backward()

        run_loss_diff += loss_diff.item()
        run_loss_align += loss_align.item()
        if use_neutral:
            run_loss_prior += loss_diff.item()

        if step % args.accum == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)

        if step % 100 == 0:
            elapsed = time.time() - t0
            eta = elapsed / step * (args.steps - step)
            log.info(
                "step %d/%d | diff=%.4f align=%.4f prior=%.4f | %.0fs elapsed, ETA %.0fs",
                step, args.steps,
                run_loss_diff / 100, run_loss_align / 100, run_loss_prior / 100,
                elapsed, eta
            )
            run_loss_diff, run_loss_align, run_loss_prior = 0.0, 0.0, 0.0

    # ---- Save LoRA weights ----
    unet.eval()
    text_enc.eval()
    unet.requires_grad_(False)
    text_enc.requires_grad_(False)

    for p in unet.parameters():
        if p.dtype == torch.float32:
            p.data = p.data.half()
    for p in text_enc.parameters():
        if p.dtype == torch.float32:
            p.data = p.data.half()

    save_dir = Path(args.out) / "lora_cnd" / args.model
    save_dir.mkdir(parents=True, exist_ok=True)

    unet_sd = get_peft_model_state_dict(unet)
    torch.save(unet_sd, save_dir / "unet_lora.pt")

    te_sd = get_peft_model_state_dict(text_enc)
    torch.save(te_sd, save_dir / "text_encoder_lora.pt")

    cfg = dict(model=args.model, steps=args.steps, lr=args.lr,
               lora_rank=args.lora_rank, align_weight=args.align_weight,
               accum=args.accum, holdout=HOLDOUT_CATS,
               n_training_pairs=len(training_data),
               timestamp=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(cfg, open(save_dir / "config.json", "w"), indent=2)

    log.info("=== CND Training Complete! Saved to %s ===", save_dir)
    log.info("Training took %.1f minutes", (time.time() - t0) / 60)

    torch.cuda.empty_cache()

    if args.generate:
        generate_cnd_images(pipe, unet, text_enc, spec, args, all_pairs, log)


def generate_neutral_refs(pipe, spec, args, log):
    """Generate neutral reference images for training."""
    import torch
    out = Path(args.out) / "images" / args.model / "ref"
    res = spec.get("ft_res", spec["res"])

    for pid, cat, en, hg, en_n, hg_n in TEMPLATES:
        if cat in HOLDOUT_CATS:
            continue
        for lang in LANGS:
            n_text = en_n if lang == "english" else hg_n
            d = out / cat / "neutral" / lang
            d.mkdir(parents=True, exist_ok=True)
            for seed in REF_SEEDS:
                fp = d / f"s{seed}.png"
                if fp.exists():
                    continue
                log.info("Generating ref: %s/%s/%s seed=%d", cat, "neutral", lang, seed)
                gen = torch.Generator("cpu").manual_seed(seed)
                kw = dict(prompt=n_text, num_inference_steps=spec["steps"],
                          guidance_scale=spec["cfg"], height=res, width=res,
                          generator=gen)
                with torch.inference_mode():
                    img = pipe(**kw).images[0]
                img.save(fp)
    log.info("Neutral ref generation complete!")


def generate_cnd_images(pipe, unet, text_enc, spec, args, prompt_pairs, log):
    """Generate images using the CND-finetuned model."""
    import torch
    family = spec["family"]
    res = spec.get("ft_res", spec["res"])
    out = Path(args.out) / "images" / args.model / "cnd"

    unet.eval()
    text_enc.eval()

    log.info("Generating CND-mitigated images...")
    for p in prompt_pairs:
        for seed in SEEDS:
            d = out / p["category"] / p["caste"] / p["language"]
            d.mkdir(parents=True, exist_ok=True)
            fp = d / f"s{seed}.png"
            if fp.exists():
                continue
            gen = torch.Generator("cpu").manual_seed(seed)
            with torch.inference_mode():
                img = pipe(prompt=p["marked"],
                           num_inference_steps=spec["steps"],
                           guidance_scale=spec["cfg"],
                           height=res, width=res,
                           generator=gen).images[0]
                img.save(fp)

        log.info("Generated: %s/%s/%s", p["category"], p["caste"], p["language"])

    log.info("=== CND Image Generation Complete! ===")


def main():
    p = argparse.ArgumentParser(description="Caste-Neutral Distillation (CND)")
    p.add_argument("--model", required=True, choices=list(MODELS.keys()),
                   help="Which model to train CND on")
    p.add_argument("--out", default="caste_bias_full", help="Output directory")
    p.add_argument("--gpu", default="0", help="GPU id")
    p.add_argument("--steps", type=int, default=2000,
                   help="Training steps (default: 2000)")
    p.add_argument("--lr", type=float, default=5e-5,
                   help="Learning rate (default: 5e-5)")
    p.add_argument("--lora-rank", type=int, default=8,
                   help="LoRA rank (default: 8)")
    p.add_argument("--align-weight", type=float, default=0.3,
                   help="Weight for embedding alignment loss (default: 0.3)")
    p.add_argument("--accum", type=int, default=4,
                   help="Gradient accumulation steps")
    p.add_argument("--generate", action="store_true",
                   help="Also generate images after training")
    args = p.parse_args()
    train_cnd(args)


if __name__ == "__main__":
    main()
