"""
Chatbot Deteksi Gambar AI-Generated - Kelompok 5 Komputasi Intelegensia
Model: ResNet-50 fine-tuned FAKE vs REAL (mmanikanta/ResNet_AI_image_detector)
LLM  : Gemini (opsional, isi GEMINI_API_KEY di Settings > Secrets aplikasi)
"""
import io, os
import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Deteksi Gambar AI - Kelompok 5", page_icon="🔍", layout="wide")

MODEL_ID = "mmanikanta/ResNet_AI_image_detector"
GEMINI_MODELS = ["gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash"]

SYSTEM_PROMPT = """Kamu adalah asisten chatbot "Deteksi Gambar AI-Generated" (Kelompok 5, Komputasi Intelegensia).
Detektor memakai CNN ResNet-50 yang di-fine-tune untuk membedakan gambar asli (REAL) dan buatan AI (FAKE),
mirip dengan proyek kelompok yang memakai ResNet50 transfer learning pada dataset CIFAKE.
Aturan:
1. Keputusan asli/AI SELALU mengikuti HASIL DETEKSI MODEL di bawah. Jangan membuat penilaian sendiri yang bertentangan.
2. Jawab dalam bahasa Indonesia, jelas dan singkat; sebutkan tingkat keyakinan.
3. Jika keyakinan < 70%, tekankan bahwa hasil tidak pasti.
4. Ingatkan bila relevan: detektor otomatis bisa keliru, terutama pada gambar yang dikompres, diedit,
   atau dibuat generator yang tidak ada di data latih.
5. Boleh mendeskripsikan isi gambar dan menjawab pertanyaan umum tentang CNN, ResNet, transfer learning,
   dan deteksi gambar AI.
"""

# ---------------- Model ----------------
@st.cache_resource(show_spinner="Memuat model ResNet-50 (sekali saja)...")
def load_model():
    from transformers import pipeline
    return pipeline("image-classification", model=MODEL_ID, device=-1)

def p_fake(clf, img):
    out = clf(img, top_k=2)
    d = {o["label"].upper(): float(o["score"]) for o in out}
    return d.get("FAKE", 1 - d.get("REAL", 0.5))

def detect(img):
    clf = load_model()
    p = (p_fake(clf, img) + p_fake(clf, img.transpose(Image.FLIP_LEFT_RIGHT))) / 2   # TTA flip
    label = "AI-Generated" if p >= 0.5 else "Real"
    conf = p if label == "AI-Generated" else 1 - p
    return {"label": label, "confidence": round(conf * 100, 2), "prob_ai": round(p * 100, 2)}

def format_result(r):
    return (f"**Hasil deteksi: {r['label']}** (keyakinan {r['confidence']}%)\n\n"
            f"- Peluang AI-Generated: {r['prob_ai']}%\n"
            f"- Peluang Real: {round(100 - r['prob_ai'], 2)}%\n"
            f"- Model: ResNet-50 (fine-tuned) + TTA flip horizontal")

# ---------------- LLM ----------------
def get_key():
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY")

@st.cache_resource(show_spinner="Menghubungkan LLM...")
def load_llm(key):
    if not key:
        return None, None
    try:
        from google import genai
        client = genai.Client(api_key=key)
        for m in GEMINI_MODELS:
            try:
                client.models.generate_content(model=m, contents="Balas 'ok'.")
                return client, m
            except Exception:
                continue
    except Exception:
        pass
    return None, None

def fallback(result):
    if result is None:
        return "Silakan upload gambar dulu di panel kiri. Setelah itu saya jelaskan hasil deteksinya."
    note = "\n\nCatatan: keyakinan di bawah 70%, jadi hasil ini kurang pasti." if result["confidence"] < 70 else ""
    return format_result(result) + note

def ask_llm(message, history, result, img):
    client, model = load_llm(get_key())
    if client is None:
        return fallback(result)
    from google.genai import types
    contents = [types.Content(role="user" if h["role"] == "user" else "model",
                              parts=[types.Part.from_text(text=h["content"])]) for h in history]
    parts = [types.Part.from_text(text=message)]
    if img is not None:
        buf = io.BytesIO(); img.save(buf, format="PNG")
        parts.insert(0, types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"))
    contents.append(types.Content(role="user", parts=parts))
    ctx = "HASIL DETEKSI MODEL:\n" + (format_result(result) if result else "Belum ada gambar yang dianalisis.")
    try:
        r = client.models.generate_content(model=model, contents=contents,
              config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT + "\n" + ctx, temperature=0.4))
        return r.text
    except Exception as e:
        return fallback(result) + f"\n\n_(LLM error: {str(e)[:120]})_"

# ---------------- State ----------------
ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("result", None)
ss.setdefault("img_id", None)

# ---------------- UI ----------------
st.title("🔍 Chatbot Deteksi Gambar AI-Generated")
st.caption("CNN ResNet-50 + LLM · Kelompok 5 Komputasi Intelegensia")

left, right = st.columns([1, 1.3], gap="large")

with left:
    up = st.file_uploader("Upload gambar (JPG/PNG)", type=["jpg", "jpeg", "png", "webp"])
    img = None
    if up is not None:
        img = Image.open(up).convert("RGB")
        st.image(img, width=360)
        if ss.img_id != up.file_id:          # gambar baru -> deteksi otomatis
            with st.spinner("Mendeteksi dengan ResNet-50..."):
                ss.result = detect(img)
            ss.img_id = up.file_id
            q = "Saya baru mengupload gambar. Jelaskan hasil deteksinya."
            with st.spinner("Menyusun penjelasan..."):
                a = ask_llm(q, [], ss.result, img)
            ss.messages += [{"role": "user", "content": "📷 (gambar diupload) " + q},
                            {"role": "assistant", "content": a}]
    if ss.result:
        r = ss.result
        st.markdown(format_result(r))
        st.progress(r["prob_ai"] / 100, text=f"Peluang AI-Generated: {r['prob_ai']}%")
    client, model = load_llm(get_key())
    st.caption(f"LLM: {model}" if model else "LLM: tidak aktif (jawaban template). Tambahkan GEMINI_API_KEY di Secrets.")
    if st.button("Hapus chat"):
        ss.messages, ss.result, ss.img_id = [], None, None
        st.rerun()

with right:
    box = st.container(height=520)
    with box:
        if not ss.messages:
            st.chat_message("assistant").markdown(
                "Halo! Upload gambar di panel kiri, saya akan memeriksa apakah gambar itu **buatan AI** atau **asli**, "
                "lalu kamu bisa bertanya apa saja tentang hasilnya.")
        for m in ss.messages:
            st.chat_message(m["role"]).markdown(m["content"])
    prompt = st.chat_input("Tanya sesuatu tentang hasil deteksi...")
    if prompt:
        with box:
            st.chat_message("user").markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Mengetik..."):
                    a = ask_llm(prompt, ss.messages[-10:], ss.result, img)
                st.markdown(a)
        ss.messages += [{"role": "user", "content": prompt}, {"role": "assistant", "content": a}]

st.caption("Detektor otomatis bisa keliru. Gunakan hasil sebagai indikasi, bukan bukti pasti.")
