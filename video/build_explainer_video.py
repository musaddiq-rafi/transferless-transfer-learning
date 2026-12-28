#!/usr/bin/env python3
"""Build a beginner-friendly 1080p animated explainer video for the TTL paper."""

import math
import os
import subprocess
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from gtts import gTTS

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "figures"
OUT_DIR = ROOT / "video"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_MP4 = OUT_DIR / "TTL_Beginner_Explainer.mp4"

W, H = 1920, 1080
FPS = 24

# Palette (modern dark slate + teal + warm amber)
BG_DARK = (15, 23, 42)        # #0F172A
CARD_DARK = (30, 41, 59)      # #1E293B
TEAL = (20, 184, 166)         # #14B8A6
TEAL_LIGHT = (94, 234, 212)   # #5EEAD4
AMBER = (245, 158, 11)        # #F59E0B
RED_SOFT = (248, 113, 113)    # #F87171
WHITE = (248, 250, 252)       # #F8FAFC
MUTED = (148, 163, 184)       # #94A3B8
BORDER = (51, 65, 85)         # #334155


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


FONT_TITLE = load_font(62, bold=True)
FONT_H1 = load_font(44, bold=True)
FONT_H2 = load_font(30, bold=True)
FONT_BODY = load_font(26, bold=False)
FONT_SUB = load_font(27, bold=False)
FONT_SMALL = load_font(21, bold=False)
FONT_BADGE = load_font(22, bold=True)


SCENES = [
    {
        "id": "01_intro",
        "tag": "INTRODUCTION",
        "title": "Transferless Transfer Learning (TTL)",
        "subtitle": "Teaching AI Models New Skills Without Training — Across Different Architectures",
        "narration": (
            "Welcome! Today we are breaking down Transferless Transfer Learning, or TTL. "
            "Normally, teaching an AI model a new skill requires expensive training with thousands of labeled examples. "
            "TTL breaks that rule: it transplants a skill from one language model directly into a completely different model's weights, "
            "with zero training, zero gradients, and zero target labels."
        ),
        "caption": "Transplant skills across incompatible LLMs with 0 gradients, 0 runtime hooks, and 0 target labels.",
        "kind": "title",
    },
    {
        "id": "02_problem",
        "tag": "THE PROBLEM",
        "title": "Why Can't AI Models Just Share Weights?",
        "subtitle": "Two structural roadblocks stop naive weight copying between different LLMs",
        "narration": (
            "Why can't we just copy and paste weights from one AI model into another? "
            "First, incompatible coordinate bases. Even when two models learn the same concepts, they organize their internal numbers "
            "along different axes, like two maps of the same city drawn at different scales and rotations. "
            "Second, active neurons multitask across English, code, and facts, so overwriting them damages what the model already knows."
        ),
        "caption": "Obstacle 1: Different internal coordinate maps. Obstacle 2: Active neurons multitask, so overwriting them breaks general skills.",
        "kind": "problem",
    },
    {
        "id": "03_pipeline",
        "tag": "HOW TTL WORKS",
        "title": "The 4-Step Zero-Gradient Pipeline",
        "subtitle": "Translate coordinate maps, pull back the skill, find empty slots, and fold in place",
        "narration": (
            "TTL solves both problems in four closed-form steps. "
            "Step one: pass ordinary unlabeled text through both models to learn a linear dictionary M between their coordinate systems. "
            "Step two: pull the donor's skill straight into the recipient's map with zero recipient labels. "
            "Step three: find five to nine quiet neurons that barely fire during normal reading. "
            "Step four: fold the skill directly into those quiet weights as a tiny, reversible patch."
        ),
        "caption": "1. Unlabeled Alignment (M)  ->  2. Zero-Label Pullback  ->  3. Quiet-Neuron Isolation  ->  4. In-Place Folding (.ttlpatch)",
        "kind": "figure",
        "figure": FIG_DIR / "fig0_ttl_overview.png",
    },
    {
        "id": "04_mechanism",
        "tag": "INSIDE A QUIET NEURON",
        "title": "Invisible on Normal Text, Active on the Task",
        "subtitle": "A built-in context gate protects everyday prose and code",
        "narration": (
            "How does a patched model stay untouched during normal use? "
            "Each compiled quiet neuron has a built-in context gate. "
            "When you type normal Python code like def add a b, the gate stays completely off, outputting zero. "
            "When you type a task prompt like a news headline, the gate flips on and boosts the right answer token. "
            "We also built a bias-free SwiGLU version that works natively inside modern models like Qwen 2.5 and SmolLM2."
        ),
        "caption": "Ordinary code/prose -> Gate OFF (0 output). Task prompt -> Gate ON (boosts target token). Works on GELU & SwiGLU.",
        "kind": "figure",
        "figure": FIG_DIR / "fig0_quiet_neuron_mechanism.png",
    },
    {
        "id": "05_benchmarks",
        "tag": "PUBLIC BENCHMARKS",
        "title": "Matching or Beating LoRA With Zero Gradients",
        "subtitle": "SmolLM2-135M (d=576) -> GPT-2 & Pythia-160M (d=768) on SST-2 and AG-News",
        "narration": (
            "Does this actually work on real benchmarks? Yes. "
            "Transplanting from SmolLM2 into GPT-2 and Pythia, TTL hits 76.5 percent on SST-2 sentiment, beating Rank-8 LoRA, "
            "and 84 percent on AG-News topic classification, matching LoRA, while editing less than 0.011 percent of weights. "
            "It also beats matched random-direction controls by 30 to 62 percentage points, proving genuine cross-model transfer."
        ),
        "caption": "SST-2: 76.5% (beats LoRA 74.5%) | AG-News: 84.0% (matches LoRA) | Only 0.0027%-0.011% of weights edited.",
        "kind": "figure",
        "figure": FIG_DIR / "fig1_cross_arch_public_benchmarks.png",
    },
    {
        "id": "06_safety",
        "tag": "CAPABILITY PRESERVATION",
        "title": "Does It Break Coding, Facts, or General Reading?",
        "subtitle": "47x-174x less perplexity drift and 80x lower adversarial KL drift than LoRA",
        "narration": (
            "A major risk of editing weights is breaking the model's other abilities. "
            "We audited patched GPT-2 on HellaSwag, factual recall, Python code, WikiText-2, and tricky colon prompts. "
            "Compared to Rank-8 LoRA, TTL causes up to 174 times less perplexity degradation on WikiText-2, "
            "and 80 times lower drift on adversarial prompts, while keeping Python code and factual recall completely intact."
        ),
        "caption": "WikiText-2 drift: 47x-174x lower than LoRA | Adversarial colon-prompt KL drift: 80x lower (0.0244 vs 1.9515).",
        "kind": "figure",
        "figure": FIG_DIR / "fig2_capability_preservation.png",
    },
    {
        "id": "07_continual",
        "tag": "ZERO FORGETTING",
        "title": "Stacking Multiple Skills Like Lego Bricks",
        "subtitle": "Disjoint quiet-neuron slots vs. sequential LoRA overwriting",
        "narration": (
            "What happens when you add a second skill? "
            "With standard LoRA, training on AG-News overwrites shared weights and causes catastrophic forgetting: "
            "accuracy on the first task drops by 23.5 percentage points. "
            "TTL assigns each skill to its own disjoint quiet neurons. "
            "You get zero percent forgetting, and you can cleanly uninstall any single skill in under 100 milliseconds."
        ),
        "caption": "Sequential LoRA: -23.5 pp forgetting on Task 1 | TTL Patch Algebra: 0.0% forgetting & 92.6 ms selective removal.",
        "kind": "figure",
        "figure": FIG_DIR / "fig0_continual_patch_vs_lora.png",
    },
    {
        "id": "08_takeaway",
        "tag": "SUMMARY & BOUNDARY",
        "title": "Modular, Reversible Weight-Space Engineering",
        "subtitle": "What works today, and where the honest boundary lies",
        "narration": (
            "To sum up: Transferless Transfer Learning compiles skills permanently across four incompatible LLM families, "
            "including modern bias-free SwiGLU models like Qwen 2.5, with zero gradients and zero forgetting. "
            "We also report an honest boundary: single-layer edits transfer linear readouts effectively, "
            "while fixing multi-step generative loops requires multi-layer circuits. "
            "Check out the paper and full reproducible code on GitHub!"
        ),
        "caption": "Full code, .ttlpatch files, and 11-page paper: github.com/musaddiq-rafi/transferless-transfer-learning",
        "kind": "outro",
    },
]


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int):
    words = text.split()
    lines, cur = [], []
    for w in words:
        trial = " ".join(cur + [w])
        bbox = draw.textbbox((0, 0), trial, font=font)
        if bbox[2] - bbox[0] <= max_w:
            cur.append(w)
        else:
            if cur:
                lines.append(" ".join(cur))
            cur = [w]
    if cur:
        lines.append(" ".join(cur))
    return lines


def draw_rounded_box(draw, xy, radius, fill, outline=None, width=2):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def render_base_chrome(img: Image.Image, scene: dict, scene_idx: int, total_scenes: int, progress: float):
    draw = ImageDraw.Draw(img)
    # Top subtle header bar
    draw.rectangle([0, 0, W, 118], fill=(11, 17, 32))
    draw.line([0, 118, W, 118], fill=BORDER, width=2)

    # Tag pill
    tag = f"{scene_idx + 1}/{total_scenes}  •  {scene['tag']}"
    tb = draw.textbbox((0, 0), tag, font=FONT_BADGE)
    tw = tb[2] - tb[0]
    draw_rounded_box(draw, [64, 28, 64 + tw + 36, 72], radius=16, fill=(19, 78, 74), outline=TEAL, width=2)
    draw.text((82, 37), tag, font=FONT_BADGE, fill=TEAL_LIGHT)

    # Title in header (for non-title slides)
    if scene["kind"] != "title":
        draw.text((64 + tw + 64, 22), scene["title"], font=FONT_H1, fill=WHITE)
        draw.text((64 + tw + 64, 74), scene["subtitle"], font=FONT_SMALL, fill=MUTED)

    # Bottom caption bar
    draw.rectangle([0, H - 96, W, H], fill=(11, 17, 32))
    draw.line([0, H - 96, W, H - 96], fill=BORDER, width=2)
    cap_lines = wrap_text(draw, scene["caption"], FONT_SUB, W - 140)
    y_cap = H - 82 if len(cap_lines) > 1 else H - 68
    for line in cap_lines[:2]:
        lb = draw.textbbox((0, 0), line, font=FONT_SUB)
        lw = lb[2] - lb[0]
        draw.text(((W - lw) // 2, y_cap), line, font=FONT_SUB, fill=WHITE)
        y_cap += 34

    # Global progress bar at very bottom
    overall = (scene_idx + progress) / total_scenes
    draw.rectangle([0, H - 8, W, H], fill=BORDER)
    draw.rectangle([0, H - 8, int(W * overall), H], fill=TEAL)


def render_title_slide(scene: dict, progress: float) -> Image.Image:
    img = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(img)

    # Accent glow bars
    draw_rounded_box(draw, [120, 170, W - 120, H - 150], radius=28, fill=CARD_DARK, outline=BORDER, width=2)
    # Animated teal underline
    bar_w = int(420 * min(1.0, progress * 3.0))
    draw.rectangle([180, 240, 180 + bar_w, 248], fill=TEAL)

    draw.text((180, 275), "Transferless Transfer Learning", font=FONT_TITLE, fill=WHITE)
    draw.text((180, 355), "Zero-Gradient Cross-Architecture Skill Compilation in Weight Space", font=FONT_H2, fill=TEAL_LIGHT)

    # Authors
    draw.text((180, 445), "Abdullah Al Musaddiq  (Islamic University of Technology)", font=FONT_BODY, fill=WHITE)
    draw.text((180, 485), "S. M. Mahbub Uddin Ahmed  (United International University)", font=FONT_BODY, fill=MUTED)

    # 4 stat cards
    stats = [
        ("0 Gradients", "No backpropagation"),
        ("0 Target Labels", "Unsupervised alignment"),
        ("0.0027%-0.011%", "Weights modified"),
        ("0.0% Forgetting", "Reversible in 92.6 ms"),
    ]
    card_w = 345
    start_x = 180
    y0 = 580
    for i, (big, small) in enumerate(stats):
        x0 = start_x + i * (card_w + 26)
        draw_rounded_box(draw, [x0, y0, x0 + card_w, y0 + 165], radius=18, fill=BG_DARK, outline=TEAL, width=2)
        draw.text((x0 + 26, y0 + 36), big, font=FONT_H2, fill=TEAL_LIGHT)
        draw.text((x0 + 26, y0 + 96), small, font=FONT_SMALL, fill=MUTED)

    render_base_chrome(img, scene, 0, len(SCENES), progress)
    return img


def render_problem_slide(scene: dict, progress: float) -> Image.Image:
    img = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(img)

    # Two side-by-side obstacle cards
    cards = [
        (
            "Obstacle 1: Incompatible Coordinate Maps",
            AMBER,
            [
                "• Different LLMs have different widths, depths, and tokenizers.",
                "• Example: SmolLM2 (d = 576, 30 layers) vs. GPT-2 (d = 768, 12 layers).",
                "• Even when both learn the same concepts, their internal axes are",
                "  rotated and scaled differently — like two maps of the same city.",
                "• Naive weight copying produces complete gibberish.",
            ],
        ),
        (
            "Obstacle 2: Active Neurons Multitask",
            RED_SOFT,
            [
                "• Pretrained neurons store overlapping English, code, and facts.",
                "• Overwriting arbitrary neurons damages general capabilities.",
                "• Standard LoRA fine-tuning edits shared weights across tasks,",
                "  causing WikiText-2 drift and catastrophic forgetting (-23.5 pp).",
                "• Modern SwiGLU models (Qwen2.5) also have ZERO bias terms!",
            ],
        ),
    ]
    for i, (heading, accent, bullets) in enumerate(cards):
        x0 = 90 + i * 890
        y0 = 175
        draw_rounded_box(draw, [x0, y0, x0 + 850, y0 + 540], radius=24, fill=CARD_DARK, outline=accent, width=3)
        draw.text((x0 + 40, y0 + 42), heading, font=FONT_H2, fill=accent)
        draw.line([x0 + 40, y0 + 96, x0 + 810, y0 + 96], fill=BORDER, width=2)
        yb = y0 + 130
        for b in bullets:
            draw.text((x0 + 40, yb), b, font=FONT_BODY, fill=WHITE)
            yb += 62

    # Bottom takeaway banner
    draw_rounded_box(draw, [90, 755, W - 90, 915], radius=20, fill=(19, 78, 74), outline=TEAL, width=2)
    draw.text(
        (135, 795),
        "TTL's Key Idea:  Learn a linear dictionary M on unlabeled text, then compile the skill",
        font=FONT_H2,
        fill=WHITE,
    )
    draw.text(
        (135, 845),
        "into 5-9 unused ('quiet') neurons with a built-in context gate — zero gradients needed!",
        font=FONT_H2,
        fill=TEAL_LIGHT,
    )

    render_base_chrome(img, scene, 1, len(SCENES), progress)
    return img


def render_figure_slide(scene: dict, scene_idx: int, fig_img: Image.Image, progress: float) -> Image.Image:
    img = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(img)

    # White rounded presentation frame for crisp academic figures
    pad_x, top_y, bot_y = 80, 148, H - 122
    box_w = W - 2 * pad_x
    box_h = bot_y - top_y
    draw_rounded_box(draw, [pad_x, top_y, W - pad_x, bot_y], radius=22, fill=(255, 255, 255), outline=TEAL, width=3)

    # Subtle gentle zoom (1.00 -> 1.025)
    zoom = 1.0 + 0.025 * progress
    avail_w = box_w - 48
    avail_h = box_h - 48
    fw, fh = fig_img.size
    scale = min(avail_w / fw, avail_h / fh) * zoom
    nw, nh = int(fw * scale), int(fh * scale)
    resized = fig_img.resize((nw, nh), Image.Resampling.LANCZOS)

    # Crop to fit inside avail_w x avail_h if zoomed slightly past
    if nw > avail_w or nh > avail_h:
        cx, cy = nw // 2, nh // 2
        cw, ch = min(nw, avail_w), min(nh, avail_h)
        resized = resized.crop((cx - cw // 2, cy - ch // 2, cx - cw // 2 + cw, cy - ch // 2 + ch))
        nw, nh = resized.size

    px = pad_x + (box_w - nw) // 2
    py = top_y + (box_h - nh) // 2
    img.paste(resized, (px, py))

    render_base_chrome(img, scene, scene_idx, len(SCENES), progress)
    return img


def render_outro_slide(scene: dict, progress: float) -> Image.Image:
    img = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(img)

    draw_rounded_box(draw, [110, 175, W - 110, 895], radius=28, fill=CARD_DARK, outline=TEAL, width=3)
    draw.text((170, 230), "Key Takeaways for Beginners", font=FONT_H1, fill=TEAL_LIGHT)

    points = [
        ("1. Cross-Architecture:", "Works across 4 LLM families — SmolLM2, GPT-2, Pythia-160M, and Qwen2.5-0.5B."),
        ("2. Zero Gradients & Zero Labels:", "Closed-form linear algebra only; no backpropagation on the recipient."),
        ("3. Safe & Modular:", "47x-174x less perplexity drift than LoRA, 0.0% forgetting, 92.6 ms removal."),
        ("4. Honest Boundary:", "Great for linear readouts; multi-step generative loops still need multi-layer edits."),
    ]
    y = 330
    for head, body in points:
        draw.text((170, y), head, font=FONT_H2, fill=AMBER)
        draw.text((170, y + 42), body, font=FONT_BODY, fill=WHITE)
        y += 108

    draw.line([170, 775, W - 170, 775], fill=BORDER, width=2)
    draw.text((170, 805), "Code, Paper & .ttlpatch Artifacts:  github.com/musaddiq-rafi/transferless-transfer-learning", font=FONT_H2, fill=TEAL_LIGHT)

    render_base_chrome(img, scene, len(SCENES) - 1, len(SCENES), progress)
    return img


def get_audio_duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
    ).strip()
    return float(out)


def main():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        audio_files = []
        durations = []

        print("1) Synthesizing beginner voiceover narration...")
        for i, sc in enumerate(SCENES):
            raw_mp3 = tmp / f"{sc['id']}_raw.mp3"
            fast_wav = tmp / f"{sc['id']}.wav"
            gTTS(sc["narration"], lang="en", tld="com").save(str(raw_mp3))
            # Speed up slightly (1.12x) + pad 0.6s silence at end for clean breathing room
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(raw_mp3),
                    "-filter:a",
                    "atempo=1.12,apad=pad_dur=0.6",
                    "-ar",
                    "44100",
                    "-ac",
                    "2",
                    str(fast_wav),
                ],
                check=True,
            )
            dur = get_audio_duration(fast_wav)
            audio_files.append(fast_wav)
            durations.append(dur)
            print(f"   Scene {i+1}: {sc['id']} -> {dur:.2f}s")

        # Concatenate all scene audio
        concat_txt = tmp / "audio_list.txt"
        concat_txt.write_text("\n".join(f"file '{p}'" for p in audio_files))
        full_wav = tmp / "full_narration.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_txt),
                "-c",
                "copy",
                str(full_wav),
            ],
            check=True,
        )
        total_dur = sum(durations)
        print(f"Total video duration: {total_dur:.2f}s")

        # Preload figure images
        fig_cache = {}
        for sc in SCENES:
            if sc["kind"] == "figure":
                fig_cache[sc["id"]] = Image.open(sc["figure"]).convert("RGB")

        # Stream raw RGB frames directly into ffmpeg (fast, low memory)
        print("2) Rendering 1080p animated video frames...")
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{W}x{H}",
            "-pix_fmt",
            "rgb24",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-i",
            str(full_wav),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "24",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            "-shortest",
            str(OUT_MP4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None

        fade_frames = int(0.35 * FPS)
        for i, (sc, dur) in enumerate(zip(SCENES, durations)):
            n_frames = max(1, int(round(dur * FPS)))
            for f in range(n_frames):
                prog = f / max(1, n_frames - 1)
                if sc["kind"] == "title":
                    frame = render_title_slide(sc, prog)
                elif sc["kind"] == "problem":
                    frame = render_problem_slide(sc, prog)
                elif sc["kind"] == "figure":
                    frame = render_figure_slide(sc, i, fig_cache[sc["id"]], prog)
                else:
                    frame = render_outro_slide(sc, prog)

                # Smooth fade in/out
                if f < fade_frames:
                    alpha = f / fade_frames
                    frame = Image.blend(Image.new("RGB", (W, H), BG_DARK), frame, alpha)
                elif f >= n_frames - fade_frames:
                    alpha = (n_frames - 1 - f) / fade_frames
                    frame = Image.blend(Image.new("RGB", (W, H), BG_DARK), frame, alpha)

                proc.stdin.write(frame.tobytes())

        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with code {ret}")

        size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
        print(f"Done! Saved {OUT_MP4} ({size_mb:.2f} MB, {total_dur:.1f}s)")


if __name__ == "__main__":
    main()
