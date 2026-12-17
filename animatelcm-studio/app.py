import os, random, tempfile, threading
import gradio as gr
import spaces
import torch
from PIL import Image
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from diffusers.utils import export_to_video
from pipeline import StableVideoDiffusionPipeline
from animatelcm_scheduler import AnimateLCMSVDStochasticIterativeScheduler

BASE_MODEL = "stabilityai/stable-video-diffusion-img2vid-xt"
MODEL_REPO = "wangfuyun/AnimateLCM-SVD-xt"
MODEL_FILE = "AnimateLCM-SVD-xt-1.1.safetensors"
pipe, lock = None, threading.Lock()

def get_pipe():
    global pipe
    if pipe is not None: return pipe
    with lock:
        if pipe is not None: return pipe
        if not torch.cuda.is_available():
            raise gr.Error("برای اجرای مدل به GPU انویدیا نیاز است.")
        scheduler = AnimateLCMSVDStochasticIterativeScheduler(
            num_train_timesteps=40, sigma_min=0.002, sigma_max=700.0,
            sigma_data=1.0, s_noise=1.0, rho=7, clip_denoised=False)
        p = StableVideoDiffusionPipeline.from_pretrained(
            BASE_MODEL, scheduler=scheduler, torch_dtype=torch.float16, variant="fp16")
        p.enable_model_cpu_offload()
        weights = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)
        state = load_file(weights, device="cpu")
        p.unet.load_state_dict(state, strict=True)
        del state
        pipe = p
    return pipe

def fit_image(image):
    if image is None: raise gr.Error("ابتدا یک تصویر بارگذاری کن.")
    image = image.convert("RGB")
    w, h = 1024, 576
    scale = max(w / image.width, h / image.height)
    image = image.resize((round(image.width*scale), round(image.height*scale)), Image.Resampling.LANCZOS)
    x, y = (image.width-w)//2, (image.height-h)//2
    return image.crop((x, y, x+w, y+h))

def generate(image, seed, randomize, motion, fps):
    if image is None: raise gr.Error("تصویر ورودی لازم است.")
    if randomize: seed = random.randint(0, 2**31-1)
    seed = int(seed)
    model = get_pipe()
    generator = torch.Generator(device="cuda").manual_seed(seed)
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            frames = model(fit_image(image), decode_chunk_size=2, generator=generator,
                motion_bucket_id=int(motion), height=576, width=1024,
                num_inference_steps=4, min_guidance_scale=1.0,
                max_guidance_scale=1.2).frames[0]
        out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        out.close()
        export_to_video(frames, out.name, fps=int(fps))
        return out.name, seed
    except Exception as e:
        raise gr.Error(f"ساخت ویدیو ناموفق بود: {e}") from e

if os.getenv("SPACE_ID"):
    generate = spaces.GPU(duration=180)(generate)

CSS = """
.gradio-container{direction:rtl;font-family:Tahoma,sans-serif!important;max-width:1100px!important;margin:auto!important}
#hero{text-align:center;padding:24px 10px}
#hero h1{font-size:2.2rem;font-weight:900;background:linear-gradient(90deg,#a184ff,#53dce8);-webkit-background-clip:text;color:transparent}
#hero p{color:#aab2ca}
.note{background:#171c2d;border:1px solid #343d59;border-radius:12px;padding:12px;color:#b9c2d9;font-size:13px}
"""

with gr.Blocks(theme=gr.themes.Soft(primary_hue="violet",secondary_hue="cyan",neutral_hue="slate"),
               css=CSS,title="حرکت‌نما | AnimateLCM") as demo:
    gr.HTML('<div id="hero"><div style="color:#a995ff;font-size:11px;letter-spacing:2px">IMAGE TO VIDEO · ANIMATELCM-SVD</div><h1>به تصویرت حرکت بده</h1><p>تصویرت را بارگذاری کن و ویدیوی کوتاه تحویل بگیر.</p></div>')
    with gr.Row(equal_height=True):
        with gr.Column():
            image = gr.Image(label="تصویر ورودی",type="pil",height=340)
            with gr.Row():
                seed = gr.Number(label="Seed",value=42,precision=0)
                randomize = gr.Checkbox(label="Seed تصادفی",value=True)
            motion = gr.Slider(1,255,value=80,step=1,label="شدت حرکت")
            fps = gr.Slider(5,30,value=8,step=1,label="نرخ فریم")
            btn = gr.Button("ساخت ویدیو",variant="primary")
        with gr.Column():
            video = gr.Video(label="ویدیوی خروجی")
            used_seed = gr.Number(label="Seed استفاده‌شده",interactive=False)
    btn.click(generate,[image,seed,randomize,motion,fps],[video,used_seed],api_name="generate")
    gr.HTML('<div class="note">این مدل تصویر به ویدیو است و پرامپت متنی نمی‌خواهد. اجرای مدل به GPU نیاز دارد. محدودیت و صف ZeroGPU در صورت استفاده از آن همچنان برقرار است.</div>')

if __name__ == "__main__":
    demo.queue(max_size=8).launch()
