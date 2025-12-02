# Grammar Correction Transformer — Educational Project

این پروژه یک **Grammar Error Correction (GEC)** کامل است که از **صفر** و بدون استفاده از هیچ‌کدام از مدل‌های آمادهٔ HuggingFace ساخته شده است. هدف پروژه، **یادگیری عمیق معماری Transformer، طراحی دیتاپایپ‌لاین، آموزش مدل از صفر، و ساخت سیستم کامل NLP** بوده است.

این پروژه به‌طور کامل شامل:
- ساخت **توکنایزر BPE**
- پیش‌پردازش تخصصی داده‌ها
- تبدیل داده به Pair (input → target)
- پیاده‌سازی **Transformer Encoder–Decoder**
- ساخت Maskهای ضروری (Padding + Causal)
- طراحی **Training Loop حرفه‌ای** با Early Stopping و ReduceLROnPlateau
- ذخیره مدل و Export به **ONNX** برای Visualize در Netron
- ساخت یک **ماژول Inference واقعی**
می‌باشد.

پروژه به دلیل محدودیت سخت‌افزاری (CPU-only) نیمه‌تمام مانده .

---

##  Dataset
دیتاست شامل حدود **۳۰۰۰ نمونه جفت جمله (Input → Corrected)** بوده که از نسخهٔ ساده‌شدهٔ BEA-2019 ساخته شده است. آمده است.

---

##  Preprocessing 
1. پاک‌سازی متن (حذف whitespace اضافی، Unicode cleanup)
2. تبدیل متن به input/target pair
3. Merge کل دیتا در یک JSONL
4. ساخت فایل آموزش tokenizer
5. تولید مدل BPE با SentencePiece
6. ساخت دیتاست نهایی train/dev/test

---

##  Model Architecture
مدل شامل:
- Embedding Layer
- Positional Encoding (Sinusoidal)
- Transformer Encoder × 4
- Transformer Decoder × 4
- Feedforward Layer 1024
- Dropout 0.1
- Linear projection → vocab size
---

##  Training
- Optimizer: **AdamW**
- Scheduler: **ReduceLROnPlateau**
- Early Stopping با patience=6
- Gradient Clipping
- Batch Size = 32
- تعداد اپوک = 200 (آموزش روی CPU ~۱۲ ساعت)

### Training Results
- **dev loss=2.5050**
- **Final test loss: 2.2900**

به دلیل:
- CPU-only training
- دیتاست کوچک
- مدل از صفر
دقت نهایی پایین است—اما هدف آموزشی کاملاً محقق شد.

---

##  Model Visualization
با استفاده از ONNX مدل export شده و در Netron قابل مشاهده است:
```bash
python export_onnx.py
```
خروجی:
```
transformer_model.onnx
```

---

##  Installation
```bash
pip install -r requirements.txt
```

---

##  License
MIT
