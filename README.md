---
title: AnimateLCM Studio
emoji: 🎞️
colorFrom: purple
colorTo: blue
sdk: gradio
sdk_version: 4.19.2
app_file: animatelcm-studio/app.py
pinned: false
---

# AnimateLCM Studio

رابط فارسی مستقل برای تبدیل تصویر به ویدیو با مدل AnimateLCM-SVD. کد پایه از مخزن رسمی [G-U-N/AnimateLCM](https://github.com/G-U-N/AnimateLCM) گرفته شده است. وزن‌های مدل هنگام اولین اجرا از [wangfuyun/AnimateLCM-SVD-xt](https://huggingface.co/wangfuyun/AnimateLCM-SVD-xt) دریافت می‌شوند و داخل Git ذخیره نمی‌شوند.

## اجرا
```bash
pip install -r requirements.txt
python animatelcm-studio/app.py
```

## تنظیمات
- مدل پایه: Stable Video Diffusion XT
- آداپتر: AnimateLCM-SVD-xt-1.1
- تعداد گام: ۴
- وضوح: 1024×576
- CPU offload برای کاهش مصرف VRAM

## نیاز سخت‌افزاری
اجرای واقعی مدل به GPU انویدیا نیاز دارد؛ Render Free و CPU برای inference این مدل مناسب نیستند. در Hugging Face ZeroGPU سهمیه و صف همان سرویس اعمال می‌شود.

## مجوزها
کد اصلی AnimateLCM تحت MIT است. فایل‌های بالادستی و مجوزها در پوشه پروژه نگهداری می‌شوند.
