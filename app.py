import streamlit as st
from ultralytics import YOLO
from PIL import Image
import tempfile
import os
import av
import pandas as pd
from datetime import datetime
from fpdf import FPDF
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import cv2
from geopy.geocoders import Nominatim
import folium
from streamlit_folium import st_folium

from PIL import Image
import numpy as np

def prepare_image_for_dark_mode(image_source, padding=16, bg_color=(255, 255, 255)):
    """
    Biar gambar/logo tetap jelas di dark mode.
    Bisa dipakai untuk file path, PIL Image, atau numpy array (OpenCV).
    """
    if isinstance(image_source, str):
        img = Image.open(image_source).convert("RGBA")

    elif isinstance(image_source, Image.Image):
        img = image_source.convert("RGBA")

    elif isinstance(image_source, np.ndarray):
        if len(image_source.shape) == 3:
            img = Image.fromarray(cv2.cvtColor(image_source, cv2.COLOR_BGR2RGB)).convert("RGBA")
        else:
            img = Image.fromarray(image_source).convert("RGBA")
    else:
        raise ValueError("Format image_source tidak didukung")

    w, h = img.size
    canvas = Image.new("RGBA", (w + padding * 2, h + padding * 2), bg_color + (255,))
    canvas.paste(img, (padding, padding), img)

    return canvas.convert("RGB")


st.set_page_config(page_title="Road Damage Detector", layout="wide")

st.markdown("""
<h1 style='text-align:center; color:#ff7b00;'>
ROAD DAMAGE DETECTOR AI
</h1>

<p style='text-align:center; font-size:18px;'>
Smart Road Monitoring System By UBSI Student
</p>
""", unsafe_allow_html=True)


st.sidebar.image(
    "logo.png",
    use_container_width=True
)

st.sidebar.markdown(
    """
    <h3 style='text-align:center; color:#ff7b00;'>
        Road Damage Detector AI
    </h3>
    <p style='text-align:center; color:gray;'>
        Smart Road Monitoring System
    </p>
    """,
    unsafe_allow_html=True
)

st.sidebar.markdown("---")

MODEL_PATH = r"runs\detect\road_damage_multiclass-2\weights\best.pt"
HISTORY_FILE = "detection_history.csv"
ADMIN_PASSWORD = "1524031626072003"

WILAYAH_JAWA = {
    "DKI Jakarta": [
        "Jakarta Pusat",
        "Jakarta Utara",
        "Jakarta Barat",
        "Jakarta Selatan",
        "Jakarta Timur",
        "Kepulauan Seribu"
    ],
    "Banten": [
        "Kota Tangerang",
        "Kota Tangerang Selatan",
        "Kabupaten Tangerang",
        "Kota Serang",
        "Kabupaten Serang",
        "Kota Cilegon",
        "Kabupaten Pandeglang",
        "Kabupaten Lebak"
    ],
    "Jawa Barat": [
        "Kota Bandung",
        "Kabupaten Bandung",
        "Kabupaten Bandung Barat",
        "Kota Bogor",
        "Kabupaten Bogor",
        "Kota Bekasi",
        "Kabupaten Bekasi",
        "Kota Depok",
        "Kota Cimahi",
        "Kota Sukabumi",
        "Kabupaten Sukabumi",
        "Kota Cirebon",
        "Kabupaten Cirebon",
        "Kabupaten Karawang",
        "Kabupaten Purwakarta",
        "Kabupaten Subang",
        "Kabupaten Sumedang",
        "Kabupaten Garut",
        "Kabupaten Cianjur",
        "Kabupaten Tasikmalaya",
        "Kota Tasikmalaya",
        "Kabupaten Ciamis",
        "Kota Banjar",
        "Kabupaten Kuningan",
        "Kabupaten Majalengka",
        "Kabupaten Indramayu",
        "Kabupaten Pangandaran"
    ],
    "Jawa Tengah": [
        "Kota Semarang",
        "Kabupaten Semarang",
        "Kota Surakarta",
        "Kota Magelang",
        "Kabupaten Magelang",
        "Kota Pekalongan",
        "Kabupaten Pekalongan",
        "Kota Tegal",
        "Kabupaten Tegal",
        "Kabupaten Banyumas",
        "Kabupaten Cilacap",
        "Kabupaten Kebumen",
        "Kabupaten Purworejo",
        "Kabupaten Pati",
        "Kabupaten Kudus",
        "Kabupaten Jepara",
        "Kabupaten Demak",
        "Kabupaten Kendal",
        "Kabupaten Boyolali",
        "Kabupaten Klaten",
        "Kabupaten Sukoharjo",
        "Kabupaten Karanganyar",
        "Kabupaten Sragen",
        "Kabupaten Wonogiri",
        "Kabupaten Blora",
        "Kabupaten Rembang",
        "Kabupaten Grobogan",
        "Kabupaten Brebes",
        "Kabupaten Pemalang",
        "Kabupaten Batang",
        "Kabupaten Wonosobo",
        "Kabupaten Temanggung",
        "Kabupaten Banjarnegara",
        "Kabupaten Purbalingga"
    ],
    "DI Yogyakarta": [
        "Kota Yogyakarta",
        "Kabupaten Sleman",
        "Kabupaten Bantul",
        "Kabupaten Gunungkidul",
        "Kabupaten Kulon Progo"
    ],
    "Jawa Timur": [
        "Kota Surabaya",
        "Kabupaten Sidoarjo",
        "Kabupaten Gresik",
        "Kota Malang",
        "Kabupaten Malang",
        "Kota Batu",
        "Kota Kediri",
        "Kabupaten Kediri",
        "Kota Blitar",
        "Kabupaten Blitar",
        "Kota Madiun",
        "Kabupaten Madiun",
        "Kota Pasuruan",
        "Kabupaten Pasuruan",
        "Kota Probolinggo",
        "Kabupaten Probolinggo",
        "Kabupaten Jember",
        "Kabupaten Banyuwangi",
        "Kabupaten Lamongan",
        "Kabupaten Bojonegoro",
        "Kabupaten Tuban",
        "Kabupaten Mojokerto",
        "Kota Mojokerto",
        "Kabupaten Lumajang",
        "Kabupaten Bondowoso",
        "Kabupaten Situbondo",
        "Kabupaten Nganjuk",
        "Kabupaten Ngawi",
        "Kabupaten Magetan",
        "Kabupaten Ponorogo",
        "Kabupaten Pacitan",
        "Kabupaten Trenggalek",
        "Kabupaten Tulungagung",
        "Kabupaten Jombang",
        "Kabupaten Bangkalan",
        "Kabupaten Sampang",
        "Kabupaten Pamekasan",
        "Kabupaten Sumenep"
    ]
}


st.sidebar.success(
    "🚀 YOLOv8 Road Monitoring"
)

@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)


model = load_model()


def save_history(
    lokasi,
    pothole,
    crack,
    manhole,
    avg_conf,
    status,
    image_path="-",
    latitude=0.0,
    longitude=0.0,
    detail_lokasi="-"
):
    if os.path.exists(HISTORY_FILE):
        df_old = pd.read_csv(HISTORY_FILE)

        if "id" not in df_old.columns:
            df_old.insert(0, "id", range(1, len(df_old) + 1))

        df_old["id"] = pd.to_numeric(df_old["id"], errors="coerce")
        last_id = int(df_old["id"].max()) if not df_old["id"].isna().all() else 0
        new_id = last_id + 1
    else:
        df_old = pd.DataFrame()
        new_id = 1

    data = {
        
        "id": new_id,
        "tanggal": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "lokasi": lokasi if lokasi else "-",
        "detail_lokasi": detail_lokasi if detail_lokasi else "-",
        "pothole": pothole,
        "crack": crack,
        "manhole": manhole,
        "confidence": round(avg_conf, 2),
        "status": status,
        "image_path": image_path,
        "latitude": latitude,
        "longitude": longitude
        
    }

    df_new = pd.DataFrame([data])
    df = pd.concat([df_old, df_new], ignore_index=True)
    df.to_csv(HISTORY_FILE, index=False)
    return new_id

def create_pdf(
    lokasi,
    pothole,
    crack,
    manhole,
    avg_conf,
    status,
    description,
    road_score,
    recommendation,
    image_path=None,
    detail_lokasi="-",
    detection_id="-"
):
    pdf = FPDF()
    pdf.add_page()

    # Matikan auto page break biar tidak loncat halaman otomatis
    pdf.set_auto_page_break(auto=False)

    # =========================
    # HEADER
    # =========================
    if os.path.exists("logo.png"):
        pdf.image("logo.png", x=10, y=8, w=22)

    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 8, "Road Damage Detector AI", ln=True, align="C")

    pdf.set_font("Arial", "", 10)
    pdf.cell(0, 6, "Inspection Report", ln=True, align="C")

    pdf.set_draw_color(255, 128, 0)
    pdf.set_line_width(0.5)
    pdf.line(10, 27, 200, 27)

    pdf.ln(7)

    # Biar teks panjang nggak bikin PDF turun terlalu jauh
    lokasi_short = str(lokasi if lokasi else "-")[:75]
    detail_short = str(detail_lokasi if detail_lokasi else "-")[:75]
    desc_short = str(description if description else "-")[:120]
    recommendation_short = str(recommendation if recommendation else "-")[:180]

    # =========================
    # REPORT INFORMATION
    # =========================
    pdf.set_font("Arial", "B", 11)
    pdf.cell(0, 6, "Report Information", ln=True)

    pdf.set_font("Arial", "", 9)
    pdf.cell(0, 5, f"Detection ID: {detection_id}", ln=True)
    pdf.cell(0, 5, f"Tanggal: {datetime.now().strftime('%d-%m-%Y %H:%M')}", ln=True)
    pdf.cell(0, 5, f"Lokasi: {lokasi_short}", ln=True)
    pdf.cell(0, 5, f"Detail: {detail_short}", ln=True)

    pdf.ln(2)

    # =========================
    # DETECTION SUMMARY
    # =========================
    pdf.set_font("Arial", "B", 11)
    pdf.cell(0, 6, "Detection Summary", ln=True)

    pdf.set_font("Arial", "", 9)

    pdf.cell(0, 5, f"Pothole: {pothole}", ln=True)
    pdf.cell(0, 5, f"Crack: {crack}", ln=True)
    pdf.cell(0, 5, f"Manhole: {manhole}", ln=True)
    pdf.cell(0, 5, f"Average Confidence: {avg_conf:.2f}", ln=True)

    pdf.ln(2)

    # =========================
    # ROAD ASSESSMENT
    # =========================
    pdf.set_font("Arial", "B", 11)
    pdf.cell(0, 6, "Road Assessment", ln=True)

    pdf.set_font("Arial", "", 9)
    pdf.cell(0, 5, f"Road Health Score: {road_score}/100", ln=True)
    pdf.cell(0, 5, f"Road Status: {status}", ln=True)

    severity_badge = get_severity_badge(road_score)
    pdf.cell(0, 5, f"Severity Level: {severity_badge}", ln=True)

    pdf.multi_cell(0, 5, f"Assessment Note: {desc_short}")

    pdf.ln(2)

    # =========================
    # AI RECOMMENDATION
    # =========================
    pdf.set_font("Arial", "B", 11)
    pdf.cell(0, 6, "AI Recommendation", ln=True)

    pdf.set_font("Arial", "", 9)
    pdf.multi_cell(0, 5, recommendation_short)

    pdf.ln(2)

    # =========================
    # DETECTION IMAGE
    # =========================
    if image_path is not None and os.path.exists(image_path):
        pdf.set_font("Arial", "B", 11)
        pdf.cell(0, 6, "Detection Result Image", ln=True)

        # Ukuran gambar diperkecil biar muat 1 halaman
        image_y = pdf.get_y() + 10

        pdf.image(
            image_path,
            x=55,
            y=image_y,
            w=100
        )

    # =========================
    # FOOTER
    # =========================
    pdf.set_y(282)

    pdf.set_font("Arial", "I", 8)
    pdf.cell(
        0,
        5,
        "Generated by Road Damage Detector AI | Final Project Artificial Intelligence",
        ln=True,
        align="C"
    )

    pdf_path = "road_damage_report.pdf"
    pdf.output(pdf_path)

    return pdf_path

def create_dashboard_pdf(df):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    if os.path.exists("logo.png"):
        pdf.image("logo.png", x=10, y=8, w=25)

    pdf.set_font("Arial", "B", 18)
    pdf.cell(0, 10, "Road Damage Detector AI", ln=True, align="C")

    pdf.set_font("Arial", "", 11)
    pdf.cell(0, 7, "Dashboard Statistics Report", ln=True, align="C")

    pdf.ln(6)
    pdf.set_draw_color(255, 128, 0)
    pdf.line(10, 30, 200, 30)
    pdf.ln(10)

    total_scan = len(df)
    total_pothole = int(df["pothole"].sum()) if len(df) > 0 else 0
    total_crack = int(df["crack"].sum()) if len(df) > 0 else 0
    total_manhole = int(df["manhole"].sum()) if len(df) > 0 else 0

    pdf.set_font("Arial", "B", 13)
    pdf.cell(0, 8, "Summary", ln=True)

    pdf.set_font("Arial", "", 11)
    pdf.cell(0, 7, f"Total Deteksi: {total_scan}", ln=True)
    pdf.cell(0, 7, f"Total Pothole: {total_pothole}", ln=True)
    pdf.cell(0, 7, f"Total Crack: {total_crack}", ln=True)
    pdf.cell(0, 7, f"Total Manhole: {total_manhole}", ln=True)

    pdf.ln(5)

    pdf.set_font("Arial", "B", 13)
    pdf.cell(0, 8, "Top Lokasi Kerusakan", ln=True)

    ranking_df = df.copy()
    ranking_df["damage_score"] = (
        ranking_df["pothole"] * 3
        + ranking_df["crack"] * 2
        + ranking_df["manhole"] * 1
    )

    ranking = (
        ranking_df.groupby("lokasi")["damage_score"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    pdf.set_font("Arial", "", 10)

    if len(ranking) > 0:
        for lokasi, score in ranking.items():
            pdf.cell(0, 7, f"{lokasi}: {int(score)}", ln=True)
    else:
        pdf.cell(0, 7, "Belum ada data ranking.", ln=True)

    pdf.ln(5)

    pdf.set_font("Arial", "B", 13)
    pdf.cell(0, 8, "Riwayat Deteksi", ln=True)

    pdf.set_font("Arial", "B", 9)
    pdf.cell(12, 7, "ID", border=1)
    pdf.cell(35, 7, "Tanggal", border=1)
    pdf.cell(45, 7, "Lokasi", border=1)
    pdf.cell(18, 7, "Pot", border=1)
    pdf.cell(18, 7, "Crk", border=1)
    pdf.cell(18, 7, "Mnh", border=1)
    pdf.cell(32, 7, "Status", border=1)
    pdf.ln()

    pdf.set_font("Arial", "", 8)

    export_df = df.drop(columns=["image_path"], errors="ignore").head(25)

    for _, row in export_df.iterrows():
        lokasi = str(row.get("lokasi", "-"))[:20]
        status = str(row.get("status", "-"))[:15]

        pdf.cell(12, 7, str(row.get("id", "-")), border=1)
        pdf.cell(35, 7, str(row.get("tanggal", "-"))[:16], border=1)
        pdf.cell(45, 7, lokasi, border=1)
        pdf.cell(18, 7, str(row.get("pothole", 0)), border=1)
        pdf.cell(18, 7, str(row.get("crack", 0)), border=1)
        pdf.cell(18, 7, str(row.get("manhole", 0)), border=1)
        pdf.cell(32, 7, status, border=1)
        pdf.ln()

    pdf.ln(8)
    pdf.set_font("Arial", "I", 9)
    pdf.cell(0, 6, "Generated by Road Damage Detector AI", ln=True, align="C")

    pdf_path = "dashboard_statistics_report.pdf"
    pdf.output(pdf_path)

    return pdf_path


def analyze_result(result):
    class_counts = {
        "pothole": 0,
        "crack": 0,
        "manhole": 0
    }

    confidences = []

    for box in result.boxes:
        class_id = int(box.cls[0])
        class_name = model.names[class_id].lower()
        conf = float(box.conf[0])

        if class_name in class_counts:
            class_counts[class_name] += 1

        confidences.append(conf)

    total = sum(class_counts.values())
    avg_conf = sum(confidences) / len(confidences) if confidences else 0

    score = (
        class_counts["pothole"] * 3
        + class_counts["crack"] * 2
        + class_counts["manhole"] * 1
    )

    road_score = max(0, 100 - (score * 10))

    if total == 0:
        status = "Aman"
        description = "Tidak ada kerusakan jalan yang terdeteksi."
    elif score >= 6:
        status = "Bahaya"
        description = "Kerusakan cukup parah. Disarankan segera dilakukan perbaikan."
    elif score >= 3:
        status = "Perlu Perbaikan"
        description = "Terdapat beberapa kerusakan yang perlu diperhatikan."
    else:
        status = "Perlu Diperhatikan"
        description = "Kerusakan ringan terdeteksi."

    return class_counts, avg_conf, status, description, road_score

def get_recommendation(pothole, crack, manhole, road_score, status):
        if status == "Bahaya":
            return (
                "Segera lakukan perbaikan jalan. "
                "Kerusakan terdeteksi cukup parah dan berpotensi membahayakan pengguna jalan."
            )
        elif status == "Perlu Perbaikan":
            return (
                "Disarankan dilakukan pemeriksaan lapangan dan perbaikan ringan hingga sedang."
            )
        elif status == "Perlu Diperhatikan":
            return (
                "Kerusakan masih ringan, namun perlu dipantau agar tidak berkembang menjadi kerusakan berat."
            )
        else:
            return (
                "Kondisi jalan relatif aman berdasarkan hasil deteksi."
            )

@st.cache_data(show_spinner=False)


def get_severity_badge(road_score):
    if road_score <= 20:
        return "Critical"
    elif road_score <= 40:
        return "High"
    elif road_score <= 70:
        return "Medium"
    else:
        return "Low"

def get_coordinates(address):
    if not address or address.strip() == "":
        return 0.0, 0.0

    geolocator = Nominatim(
        user_agent="road_damage_detector_ai"
    )

    try:
        location = geolocator.geocode(
            address,
            timeout=10
        )

        if location:
            return location.latitude, location.longitude
        else:
            return 0.0, 0.0

    except Exception:
        return 0.0, 0.0

st.markdown("""
# 🚧 Sistem Deteksi Kerusakan Jalan

### Aplikasi ini dapat mendeteksi:


- Pothole (Lubang Di Jalan)
- Crack (Retakan Di Jalan)
- Manhole 
""")
st.divider()

conf_threshold = st.slider(
    "Confidence threshold - Recommend use 0.10",
    min_value=0.05,
    max_value=0.80,
    value=0.10,
    step=0.05
)

menu = st.sidebar.radio(
    "Menu",
    [
        "Deteksi Gambar",
        "Webcam Realtime",
        "Dashboard Statistik",
        "About Us"
    ]
)
st.divider()

if menu == "Deteksi Gambar":
    st.subheader("📷 Deteksi dari Gambar")

    st.subheader("📍 Informasi Lokasi")

    nama_jalan = st.text_input(
        "Nama Jalan",
        placeholder="Contoh: Jl. Sudirman"
    )

    provinsi = st.selectbox(
        "Provinsi",
        ["Pilih Provinsi"] + list(WILAYAH_JAWA.keys())
    )

    if provinsi != "Pilih Provinsi":
        kota = st.selectbox(
            "Kota/Kabupaten",
            ["Pilih Kota/Kabupaten"] + WILAYAH_JAWA[provinsi]
        )
    else:
        kota = st.selectbox(
            "Kota/Kabupaten",
            ["Pilih Provinsi terlebih dahulu"],
            disabled=True
        )

    detail_lokasi = st.text_input(
        "Detail Lokasi / Patokan",
        placeholder="Contoh: depan SPBU, dekat kampus, KM 5"
    )

    lokasi_valid = (
        nama_jalan.strip() != ""
        and provinsi != "Pilih Provinsi"
        and kota not in ["Pilih Kota/Kabupaten", "Pilih Provinsi terlebih dahulu"]
    )

    if lokasi_valid:
        lokasi = f"{nama_jalan}, {kota}, {provinsi}, Indonesia"

        latitude, longitude = get_coordinates(lokasi)

        if latitude != 0.0 and longitude != 0.0:
            st.success(
                f"Koordinat ditemukan: {latitude:.6f}, {longitude:.6f}"
            )
        else:
            st.warning(
                "Koordinat belum ditemukan. Coba isi nama jalan yang lebih spesifik."
            )
    else:
        lokasi = ""
        latitude, longitude = 0.0, 0.0

        st.info(
            "Isi nama jalan, provinsi, dan kota/kabupaten sebelum melakukan deteksi."
        )

    uploaded_file = st.file_uploader(
        "Upload gambar jalan",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Gambar yang diupload",
            use_container_width=True
        )

        lokasi_valid = lokasi.strip() != ""

        if not lokasi_valid:
           st.warning("❗ Lokasi jalan wajib diisi sebelum melakukan deteksi.")

        if not lokasi_valid:
            st.warning("📍 Nama jalan, kota/kabupaten, dan provinsi wajib diisi sebelum deteksi.")

        if not lokasi_valid:
            st.warning("📍 Lokasi wajib diisi lengkap sebelum melakukan deteksi.")

        if st.button("🔍 Deteksi Sekarang", disabled=not lokasi_valid):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp:
                image.save(temp.name)
                temp_path = temp.name

            results = model.predict(
                source=temp_path,
                conf=conf_threshold,
                imgsz=640,
                save=False,
                verbose=False
            )

            result = results[0]
            detected_img = result.plot()

            os.makedirs("reports", exist_ok=True)

            detected_image_path = (
                f"reports/detected_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            )

            cv2.imwrite(
                detected_image_path,
                detected_img
            )

            class_counts, avg_conf, status, description, road_score = analyze_result(result)

            pothole = class_counts["pothole"]
            crack = class_counts["crack"]
            manhole = class_counts["manhole"]

            
            detection_id = save_history(
            lokasi,
            pothole,
            crack,
            manhole,
            avg_conf,
            status,
            detected_image_path,
            latitude,
            longitude,
            detail_lokasi
        )

            st.subheader("📷 Before vs After Detection")

            col_before, col_after = st.columns(2)

            with col_before:
                st.markdown("### Gambar Asli")
                st.image(
                    image,
                    use_container_width=True
                )

            with col_after:
                st.markdown("### Hasil Deteksi AI")
                st.image(
                    detected_img,
                    use_container_width=True
                )

            st.subheader("📊 Ringkasan Deteksi")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Pothole", pothole)
            c2.metric("Crack", crack)
            c3.metric("Manhole", manhole)
            c4.metric("Confidence rata-rata", f"{avg_conf:.2f}")

            st.subheader("🚦 Status Jalan")
            st.metric("Kategori", status)
            st.info(description)

            st.subheader("🧠 Analisis AI")
            st.metric("Road Health Score", f"{road_score}/100")
            st.progress(road_score / 100)

            severity_badge = get_severity_badge(road_score)
            st.metric("Severity Level", severity_badge)

            recommendation = get_recommendation(
                pothole,
                crack,
                manhole,
                road_score,
                status
            )

            st.success(recommendation)

            pdf_path = create_pdf(
                lokasi,
                pothole,
                crack,
                manhole,
                avg_conf,
                status,
                description,
                road_score,
                recommendation,
                detected_image_path,
                detail_lokasi,
                detection_id
            )

            with open(pdf_path, "rb") as pdf_file:
                pdf_bytes = pdf_file.read()

            st.download_button(
                label="📄 Download PDF Report",
                data=pdf_bytes,
                file_name="road_damage_report.pdf",
                mime="application/pdf"
            )

            os.remove(temp_path)



elif menu == "Webcam Realtime":
    st.subheader("🎥 Webcam Realtime")
    st.info(
        "Mode realtime aktif. Klik Start untuk menyalakan kamera, "
        "lalu klik Capture untuk menyimpan hasil deteksi."
    )

    st.subheader("📍 Informasi Lokasi")

    nama_jalan = st.text_input(
        "Nama Jalan",
        placeholder="Contoh: Jl. Sudirman"
    )

    provinsi = st.selectbox(
        "Provinsi",
        ["Pilih Provinsi"] + list(WILAYAH_JAWA.keys())
    )

    if provinsi != "Pilih Provinsi":
        kota = st.selectbox(
            "Kota/Kabupaten",
            ["Pilih Kota/Kabupaten"] + WILAYAH_JAWA[provinsi]
        )
    else:
        kota = st.selectbox(
            "Kota/Kabupaten",
            ["Pilih Provinsi terlebih dahulu"],
            disabled=True
        )

    detail_lokasi = st.text_input(
        "Detail Lokasi / Patokan",
        placeholder="Contoh: depan SPBU, dekat kampus, KM 5"
    )

    lokasi_valid = (
        nama_jalan.strip() != ""
        and provinsi != "Pilih Provinsi"
        and kota not in ["Pilih Kota/Kabupaten", "Pilih Provinsi terlebih dahulu"]
    )

    if lokasi_valid:
        lokasi = f"{nama_jalan}, {kota}, {provinsi}, Indonesia"

        latitude, longitude = get_coordinates(lokasi)

        if latitude != 0.0 and longitude != 0.0:
            st.success(
                f"Koordinat ditemukan: {latitude:.6f}, {longitude:.6f}"
            )
        else:
            st.warning(
                "Koordinat belum ditemukan. Coba isi nama jalan yang lebih spesifik."
            )
    else:
        lokasi = ""
        latitude, longitude = 0.0, 0.0

        st.info(
            "Isi nama jalan, provinsi, dan kota/kabupaten sebelum melakukan deteksi."
        )

    class RoadDamageVideo(VideoTransformerBase):
        def __init__(self):
            self.latest_frame = None

        def recv(self, frame):
            img = frame.to_ndarray(format="bgr24")

            self.latest_frame = img.copy()

            results = model.predict(
                source=img,
                conf=conf_threshold,
                imgsz=640,
                save=False,
                verbose=False
            )

            annotated_frame = results[0].plot()

            return av.VideoFrame.from_ndarray(
                annotated_frame,
                format="bgr24"
            )

    col_webcam, col_capture = st.columns([3, 1])

    with col_webcam:
        ctx = webrtc_streamer(
            key="road-damage-webcam",
            video_transformer_factory=RoadDamageVideo,
            media_stream_constraints={
                "video": {
                    "width": 1280,
                    "height": 720,
                    "frameRate": 15
                },
                "audio": False
            },
            async_processing=True
        )

    with col_capture:
        st.markdown("### 📸")
        
        lokasi_valid = lokasi.strip() != ""

    if not lokasi_valid:
        st.warning("❗ Lokasi jalan wajib diisi sebelum capture webcam.")

    capture_button = st.button(
        "Capture Hasil Webcam",
        disabled=not lokasi_valid
    )

    if capture_button:
        video_processor = None

        if hasattr(ctx, "video_transformer"):
            video_processor = ctx.video_transformer

        elif hasattr(ctx, "video_processor"):
            video_processor = ctx.video_processor

        if video_processor is None:
            st.warning(
                "Webcam belum aktif. Klik Start terlebih dahulu dan izinkan akses kamera."
            )

        elif video_processor.latest_frame is None:
            st.warning(
                "Frame belum terbaca. Tunggu beberapa detik setelah webcam menyala."
            )

        else:
            captured_frame = video_processor.latest_frame.copy()

            os.makedirs("reports", exist_ok=True)

            captured_path = (
                f"reports/captured_webcam_"
                f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            )

            cv2.imwrite(
                captured_path,
                captured_frame
            )

            results = model.predict(
                source=captured_frame,
                conf=conf_threshold,
                imgsz=640,
                save=False,
                verbose=False
            )

            result = results[0]
            detected_img = result.plot()

            detected_image_path = (
                f"reports/detected_webcam_"
                f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            )

            cv2.imwrite(
                detected_image_path,
                detected_img
            )

            class_counts, avg_conf, status, description, road_score = analyze_result(result)

            pothole = class_counts["pothole"]
            crack = class_counts["crack"]
            manhole = class_counts["manhole"]

            detection_id = save_history(
                lokasi,
                pothole,
                crack,
                manhole,
                avg_conf,
                status,
                detected_image_path,
                latitude,
                longitude,
                detail_lokasi
            )

            st.success("Capture berhasil disimpan dan dianalisis.")

            st.subheader("📷 Capture Result")

            col_before, col_after = st.columns(2)

            with col_before:
                st.markdown("### Frame Webcam")
                st.image(
                    cv2.cvtColor(captured_frame, cv2.COLOR_BGR2RGB),
                    use_container_width=True
                )

            with col_after:
                st.markdown("### Hasil Deteksi AI")
                st.image(
                    cv2.cvtColor(detected_img, cv2.COLOR_BGR2RGB),
                    use_container_width=True
                )

            st.subheader("📊 Ringkasan Deteksi")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Pothole", pothole)
            c2.metric("Crack", crack)
            c3.metric("Manhole", manhole)
            c4.metric("Confidence rata-rata", f"{avg_conf:.2f}")

            st.subheader("🚦 Status Jalan")
            st.metric("Kategori", status)
            st.info(description)

            st.subheader("🧠 Analisis AI")
            st.metric("Road Health Score", f"{road_score}/100")
            st.progress(road_score / 100)

            severity_badge = get_severity_badge(road_score)
            st.metric("Severity Level", severity_badge)

            recommendation = get_recommendation(
                pothole,
                crack,
                manhole,
                road_score,
                status
            )

            st.success(recommendation)

            pdf_path = create_pdf(
                lokasi,
                pothole,
                crack,
                manhole,
                avg_conf,
                status,
                description,
                road_score,
                recommendation,
                detected_image_path
            )

            with open(pdf_path, "rb") as pdf_file:
                pdf_bytes = pdf_file.read()

            st.download_button(
                label="📄 Download PDF Report",
                data=pdf_bytes,
                file_name="road_damage_webcam_report.pdf",
                mime="application/pdf"
            )





elif menu == "Dashboard Statistik":
    st.subheader("📈 Dashboard Statistik Deteksi")

    if os.path.exists(HISTORY_FILE):

        df = pd.read_csv(HISTORY_FILE)

        # =========================
        # Tambah ID otomatis
        # =========================

        if "id" not in df.columns:
            df.insert(0, "id", range(1, len(df) + 1))
            df.to_csv(HISTORY_FILE, index=False)
            
        
        st.markdown("<br>", unsafe_allow_html=True)

        # =========================
        # FILTER TANGGAL DAN LOKASI
        # =========================

        st.subheader("🔎 Filter Data")

        col1, col2 = st.columns(2)

        with col1:
            lokasi_options = (
                df["lokasi"]
                .fillna("-")
                .astype(str)
                .replace("nan", "-")
                .unique()
                .tolist()
            )

            lokasi_options = sorted(lokasi_options)

            lokasi_filter = st.selectbox(
                "📍 Filter Lokasi",
                ["Semua"] + lokasi_options
            )

        with col2:
            tanggal_filter = st.date_input(
                "📅 Filter Tanggal",
                value=None
            )

        filtered_df = df.copy()

        filtered_df["lokasi"] = (
            filtered_df["lokasi"]
            .fillna("-")
            .astype(str)
            .replace("nan", "-")
        )

        if lokasi_filter != "Semua":
            filtered_df = filtered_df[
                filtered_df["lokasi"] == lokasi_filter
            ]

        if tanggal_filter is not None:
            filtered_df = filtered_df[
                pd.to_datetime(filtered_df["tanggal"]).dt.date == tanggal_filter
            ]

        st.divider()

        # =========================
        # KPI MONITORING
        # =========================

        st.subheader("📌 KPI Monitoring Jalan")

        if len(filtered_df) > 0:
            kpi_df = filtered_df.copy()

            kpi_df["damage_score"] = (
                kpi_df["pothole"] * 3
                + kpi_df["crack"] * 2
                + kpi_df["manhole"] * 1
            )

            kpi_df["road_score"] = (
                100 - (kpi_df["damage_score"] * 10)
            ).clip(lower=0)

            avg_road_score = int(kpi_df["road_score"].mean())

            critical_count = len(
                kpi_df[kpi_df["road_score"] <= 20]
            )

            safe_count = len(
                kpi_df[kpi_df["road_score"] >= 80]
            )

            damage_totals = {
                "Pothole": int(kpi_df["pothole"].sum()),
                "Crack": int(kpi_df["crack"].sum()),
                "Manhole": int(kpi_df["manhole"].sum())
            }

            dominant_damage = max(
                damage_totals,
                key=damage_totals.get
            )

            k1, k2, k3, k4 = st.columns(4)

            k1.metric("Avg Road Score", f"{avg_road_score}/100")
            k2.metric("Lokasi Kritis", critical_count)
            k3.metric("Lokasi Aman", safe_count)
            k4.metric("Dominan", dominant_damage)

            st.progress(avg_road_score / 100)

        else:
            st.info("Belum ada data untuk KPI monitoring.")

        st.divider()

        st.subheader("📊 Distribusi Status Jalan")

        if len(filtered_df) > 0:
            status_counts = filtered_df["status"].value_counts()

            aman = int(status_counts.get("Aman", 0))
            diperhatikan = int(status_counts.get("Perlu Diperhatikan", 0))
            perbaikan = int(status_counts.get("Perlu Perbaikan", 0))
            bahaya = int(status_counts.get("Bahaya", 0))

            s1, s2, s3, s4 = st.columns(4)

            s1.metric("Aman", aman)
            s2.metric("Diperhatikan", diperhatikan)
            s3.metric("Perbaikan", perbaikan)
            s4.metric("Bahaya", bahaya)

            dominant_status = status_counts.idxmax()

            st.caption(
                f"Status yang paling sering muncul: **{dominant_status}**"
            )

        else:
            st.info("Belum ada data status jalan.")

        st.markdown("<br>", unsafe_allow_html=True)
        st.divider()
        st.markdown("<br>", unsafe_allow_html=True)

        st.subheader("🚨 Alert Lokasi Kritis")

        if len(filtered_df) > 0:
            alert_df = filtered_df.copy()

            alert_df["damage_score"] = (
                alert_df["pothole"] * 3
                + alert_df["crack"] * 2
                + alert_df["manhole"] * 1
            )

            critical_locations = (
                alert_df
                .groupby("lokasi")["damage_score"]
                .sum()
                .sort_values(ascending=False)
            )

            critical_locations = critical_locations[
                critical_locations >= 10
            ]

            if len(critical_locations) > 0:
                st.error(
                    f"🚨 {len(critical_locations)} lokasi kritis membutuhkan perbaikan segera."
                )

                with st.expander("Lihat detail lokasi kritis"):
                    st.dataframe(
                        critical_locations.reset_index().rename(
                            columns={
                                "lokasi": "Lokasi",
                                "damage_score": "Damage Score"
                            }
                        ),
                        use_container_width=True
                    )

            else:
                st.success(
                    "✅ Tidak ada lokasi kritis berdasarkan data saat ini."
                )

        else:
            st.info(
                "Belum ada data untuk alert lokasi kritis."
            )


        st.markdown("<br>", unsafe_allow_html=True)
        st.divider()
        st.markdown("<br>", unsafe_allow_html=True)

        st.subheader("🚧 Prioritas Perbaikan Jalan")

        priority_df = filtered_df.copy()

        priority_df["priority_score"] = (
            priority_df["pothole"] * 5
            + priority_df["crack"] * 3
            + priority_df["manhole"] * 1
        )

        priority_rank = (
            priority_df
            .groupby("lokasi")["priority_score"]
            .sum()
            .sort_values(ascending=False)
        )

        if len(priority_rank) > 0:

            for i, (lokasi, score) in enumerate(
                priority_rank.head(5).items(),
                start=1
            ):

                if score >= 40:
                    priority = "🔴 Tinggi"

                elif score >= 15:
                    priority = "🟠 Sedang"

                else:
                    priority = "🟢 Rendah"

                st.write(
                    f"{i}. {lokasi} | Score: {int(score)} | Prioritas: {priority}"
                )

        else:
            st.info(
                "Belum ada data prioritas."
            )

            st.divider()


        st.markdown("<br>", unsafe_allow_html=True)
        st.divider()
        st.markdown("<br>", unsafe_allow_html=True)


        # =========================
        # PETA LOKASI KERUSAKAN
        # =========================

        st.subheader("🗺️ Peta Lokasi Kerusakan")

        if "latitude" in filtered_df.columns and "longitude" in filtered_df.columns:
            map_df = filtered_df.copy()

            map_df["latitude"] = pd.to_numeric(
                map_df["latitude"],
                errors="coerce"
            )

            map_df["longitude"] = pd.to_numeric(
                map_df["longitude"],
                errors="coerce"
            )

            map_df = map_df[
                (map_df["latitude"] != 0)
                &
                (map_df["longitude"] != 0)
            ]

            map_df = map_df.dropna(
                subset=["latitude", "longitude"]
            )

            if len(map_df) > 0:

                def get_marker_color(score):
                    if score >= 20:
                        return "red"
                    elif score >= 10:
                        return "orange"
                    elif score >= 5:
                        return "yellow"
                    else:
                        return "green"

                map_df["damage_score"] = (
                    map_df["pothole"] * 3
                    + map_df["crack"] * 2
                    + map_df["manhole"] * 1
                )

                center_lat = map_df["latitude"].mean()
                center_lon = map_df["longitude"].mean()

                m = folium.Map(
                    location=[center_lat, center_lon],
                    zoom_start=13
                )

                for _, row in map_df.iterrows():
                    damage_score = row["damage_score"]
                    color = get_marker_color(damage_score)

                    popup_text = f"""
                    <b>Lokasi:</b> {row['lokasi']}<br>
                    <b>Status:</b> {row['status']}<br>
                    <b>Damage Score:</b> {damage_score}<br>
                    <b>Pothole:</b> {row['pothole']}<br>
                    <b>Crack:</b> {row['crack']}<br>
                    <b>Manhole:</b> {row['manhole']}
                    """

                    folium.CircleMarker(
                        location=[row["latitude"], row["longitude"]],
                        radius=8,
                        popup=folium.Popup(popup_text, max_width=300),
                        color=color,
                        fill=True,
                        fill_color=color,
                        fill_opacity=0.7
                    ).add_to(m)

                st_folium(
                    m,
                    width=900,
                    height=500
                )

            else:
                st.info("Belum ada data koordinat yang valid.")

        else:
            st.info("Kolom latitude dan longitude belum tersedia.")

        st.divider()



        st.subheader("🏆 Top Lokasi Dengan Kerusakan Terbanyak")

        if len(filtered_df) > 0:
            ranking_df = filtered_df.copy()

            ranking_df["damage_score"] = (
                ranking_df["pothole"] * 3
                + ranking_df["crack"] * 2
                + ranking_df["manhole"] * 1
            )

            ranking = (
                ranking_df
                .groupby("lokasi")["damage_score"]
                .sum()
                .sort_values(ascending=False)
                .head(10)
            )

            st.bar_chart(ranking)

        else:
            st.info("Belum ada data untuk ranking lokasi.")


        st.markdown("<br>", unsafe_allow_html=True)
        st.divider()
        st.markdown("<br>", unsafe_allow_html=True)

        st.subheader("🤖 AI Insight")

        if len(filtered_df) > 0:
            insight_df = filtered_df.copy()

            total_detection = len(insight_df)
            total_pothole = int(insight_df["pothole"].sum())
            total_crack = int(insight_df["crack"].sum())
            total_manhole = int(insight_df["manhole"].sum())

            damage_totals = {
                "Pothole": total_pothole,
                "Crack": total_crack,
                "Manhole": total_manhole
            }

            dominant_damage = max(damage_totals, key=damage_totals.get)

            insight_df["damage_score"] = (
                insight_df["pothole"] * 3
                + insight_df["crack"] * 2
                + insight_df["manhole"] * 1
            )

            top_location = (
                insight_df.groupby("lokasi")["damage_score"]
                .sum()
                .sort_values(ascending=False)
            )

            if len(top_location) > 0:
                worst_location = top_location.index[0]
                worst_score = int(top_location.iloc[0])
            else:
                worst_location = "-"
                worst_score = 0

            st.info(
                f"Berdasarkan {total_detection} riwayat deteksi, "
                f"jenis kerusakan yang paling dominan adalah {dominant_damage}. "
                f"Lokasi dengan tingkat kerusakan tertinggi adalah {worst_location} "
                f"dengan damage score {worst_score}."
            )

            if worst_score >= 10:
                st.warning(
                    f"Rekomendasi: Prioritaskan pemeriksaan dan perbaikan di {worst_location}."
                )
            else:
                st.success(
                    "Rekomendasi: Kondisi riwayat deteksi masih dalam tingkat rendah hingga sedang."
                )
        else:
            st.info("Belum ada data untuk membuat AI Insight.")


        st.markdown("<br>", unsafe_allow_html=True)
        st.divider()
        st.markdown("<br>", unsafe_allow_html=True)

        # =========================
        # ANALISIS TREN KERUSAKAN JALAN
        # =========================

        st.subheader("📈 Analisis Tren Kerusakan Jalan")

        st.caption(
            "Analisis ini menunjukkan perubahan tingkat kerusakan jalan berdasarkan "
            "akumulasi damage score dari hasil deteksi AI pada setiap periode."
        )

        if len(filtered_df) > 0:

            trend_df = filtered_df.copy()

            trend_df["tanggal_only"] = pd.to_datetime(
                trend_df["tanggal"]
            ).dt.date

            trend_df["damage_score"] = (
                trend_df["pothole"] * 3
                + trend_df["crack"] * 2
                + trend_df["manhole"] * 1
            )

            daily_damage = (
                trend_df
                .groupby("tanggal_only")["damage_score"]
                .sum()
                .sort_index()
            )

            if len(daily_damage) >= 2:

                latest_score = daily_damage.iloc[-1]
                previous_score = daily_damage.iloc[-2]

                difference = latest_score - previous_score

                if previous_score != 0:
                    percentage_change = (
                        difference / previous_score
                    ) * 100
                else:
                    percentage_change = 100

                if difference > 0:

                    st.error(
                        f"Tingkat kerusakan jalan meningkat sebesar "
                        f"{percentage_change:.1f}% dibanding periode sebelumnya."
                    )

                elif difference < 0:

                    st.success(
                        f"Tingkat kerusakan jalan menurun sebesar "
                        f"{abs(percentage_change):.1f}% dibanding periode sebelumnya."
                    )

                else:

                    st.info(
                        "Kondisi kerusakan jalan relatif stabil "
                        "dibanding periode sebelumnya."
                    )

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Periode Sebelumnya",
                        int(previous_score)
                    )

                with col2:
                    st.metric(
                        "Periode Saat Ini",
                        int(latest_score)
                    )

                with col3:

                    if difference > 0:
                        st.metric(
                            "Perubahan",
                            f"+{percentage_change:.1f}%"
                        )

                    elif difference < 0:
                        st.metric(
                            "Perubahan",
                            f"-{abs(percentage_change):.1f}%"
                        )

                    else:
                        st.metric(
                            "Perubahan",
                            "0%"
                        )

                st.line_chart(daily_damage)

            else:

                st.info(
                    "Diperlukan minimal data dari dua periode berbeda "
                    "untuk melakukan analisis tren kerusakan jalan."
                )

        else:

            st.info(
                "Belum ada data untuk analisis tren kerusakan jalan."
            )


        st.markdown("<br>", unsafe_allow_html=True)
        st.divider()
        st.markdown("<br>", unsafe_allow_html=True)

        # =========================
        # HAPUS SEMUA
        # =========================

        st.subheader("🗂️ Kelola Riwayat Deteksi")
        st.caption("Fitur ini hanya dapat diakses oleh admin.")

        admin_password = st.text_input(
            "Masukkan password admin",
            type="password",
            key="admin_password_input"
        )

        is_admin = admin_password == ADMIN_PASSWORD

        if is_admin:
            st.success("Akses admin berhasil.")

            with st.expander("🗑️ Hapus Semua Riwayat"):
                confirm_delete_all = st.checkbox(
                    "Saya yakin ingin menghapus seluruh riwayat",
                    key="confirm_delete_all"
                )

                if st.button(
                    "🔥 Hapus Semua Data",
                    disabled=not confirm_delete_all,
                    key="delete_all_button"
                ):
                    if os.path.exists(HISTORY_FILE):
                        os.remove(HISTORY_FILE)

                    st.success("Semua riwayat berhasil dihapus.")
                    st.rerun()

            with st.expander("🗑️ Hapus Salah Satu Riwayat"):
                delete_df = filtered_df.copy()

                if len(delete_df) > 0:
                    delete_df["id"] = pd.to_numeric(
                        delete_df["id"],
                        errors="coerce"
                    )

                    delete_df = delete_df.dropna(subset=["id"])
                    delete_df["id"] = delete_df["id"].astype(int)

                    selected_id = st.selectbox(
                        "Pilih ID yang ingin dihapus",
                        delete_df["id"].tolist(),
                        key="delete_single_id"
                    )

                    selected_row = delete_df[
                        delete_df["id"] == selected_id
                    ]

                    st.write("Data yang dipilih:")

                    st.dataframe(
                        selected_row.drop(
                            columns=["image_path"],
                            errors="ignore"
                        ),
                        use_container_width=True
                    )

                    selected_image_path = str(
                        selected_row.iloc[0].get("image_path", "-")
                    )

                    if selected_image_path != "-" and os.path.exists(selected_image_path):
                        st.markdown("#### Preview Gambar Hasil Deteksi")
                        st.image(
                            selected_image_path,
                            caption=f"Hasil Deteksi ID {selected_id}",
                            width=450
                        )
                    else:
                        st.warning(
                            "Preview gambar tidak tersedia untuk data ini."
                        )

                    confirm_delete_one = st.checkbox(
                        "Saya yakin ingin menghapus riwayat ini",
                        key="confirm_delete_one"
                    )

                    if st.button(
                        "❌ Hapus Riwayat Terpilih",
                        disabled=not confirm_delete_one,
                        key="delete_one_button"
                    ):
                        df["id"] = pd.to_numeric(
                            df["id"],
                            errors="coerce"
                        )

                        df = df[df["id"] != selected_id]

                        df.to_csv(
                            HISTORY_FILE,
                            index=False
                        )

                        st.success(
                            f"Riwayat dengan ID {selected_id} berhasil dihapus."
                        )

                        st.rerun()

                else:
                    st.info("Tidak ada data yang bisa dihapus.")

        elif admin_password:
            st.error("Password admin salah.")

        else:
            st.info("Login sebagai admin untuk mengelola riwayat deteksi.")


        # =========================
        # STATISTIK
        # =========================

        total_scan = len(filtered_df)

        total_pothole = (
            filtered_df["pothole"].sum()
            if len(filtered_df) > 0
            else 0
        )

        total_crack = (
            filtered_df["crack"].sum()
            if len(filtered_df) > 0
            else 0
        )

        total_manhole = (
            filtered_df["manhole"].sum()
            if len(filtered_df) > 0
            else 0
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total Deteksi",
            int(total_scan)
        )

        c2.metric(
            "Total Pothole",
            int(total_pothole)
        )

        c3.metric(
            "Total Crack",
            int(total_crack)
        )

        c4.metric(
            "Total Manhole",
            int(total_manhole)
        )


        st.markdown("<br>", unsafe_allow_html=True)
        st.divider()
        st.markdown("<br>", unsafe_allow_html=True)

    

        st.subheader("🖼️ Preview Hasil Deteksi")

        if "image_path" in filtered_df.columns and len(filtered_df) > 0:
            preview_df = filtered_df.copy()

            preview_df["id"] = pd.to_numeric(
                preview_df["id"],
                errors="coerce"
            )

            preview_df = preview_df.dropna(subset=["id"])
            preview_df["id"] = preview_df["id"].astype(int)

            preview_options = preview_df["id"].tolist()

            selected_preview_id = st.selectbox(
                "Pilih ID untuk melihat preview gambar",
                preview_options,
                key="preview_selected_id"
            )

            selected_preview = preview_df[
                preview_df["id"] == selected_preview_id
            ].iloc[0]

            col_info, col_img = st.columns([1, 2])

            with col_info:
                st.markdown("#### Detail")
                st.write(f"**ID:** {selected_preview['id']}")
                st.write(f"**Tanggal:** {selected_preview['tanggal']}")
                st.write(f"**Lokasi:** {selected_preview.get('lokasi', '-')}")
                st.write(f"**Detail:** {selected_preview.get('detail_lokasi', '-')}")
                st.write(f"**Status:** {selected_preview.get('status', '-')}")
                st.write(
                    f"**Damage:** "
                    f"Pothole {selected_preview.get('pothole', 0)}, "
                    f"Crack {selected_preview.get('crack', 0)}, "
                    f"Manhole {selected_preview.get('manhole', 0)}"
                )

            with col_img:
                image_path = str(selected_preview.get("image_path", "-"))

                if image_path != "-" and os.path.exists(image_path):
                    st.image(
                        image_path,
                        caption=f"Hasil Deteksi ID {selected_preview_id}",
                        width=450
                    )
                else:
                    st.warning("Gambar tidak ditemukan atau belum tersedia.")

        else:
            st.info("Belum ada gambar hasil deteksi yang bisa ditampilkan.")

        st.markdown("<br>", unsafe_allow_html=True)
        st.divider()
        st.markdown("<br>", unsafe_allow_html=True)

        st.subheader("📋 Riwayat Deteksi")

        display_df = filtered_df.drop(
            columns=["image_path"],
            errors="ignore"
        )

        st.dataframe(
            display_df,
            use_container_width=True
        )

        csv_export = filtered_df.drop(
            columns=["image_path"],
            errors="ignore"
)

        csv_data = csv_export.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download CSV",
            csv_data,
            "filtered_detection_history.csv",
            "text/csv"
        )

        dashboard_pdf_path = create_dashboard_pdf(filtered_df)

        with open(dashboard_pdf_path, "rb") as pdf_file:
            st.download_button(
                "📄 Download Dashboard PDF",
                data=pdf_file,
                file_name="dashboard_statistics_report.pdf",
                mime="application/pdf"
            )

    else:
        st.warning(
            "Belum ada data deteksi."
        )


elif menu == "About Us":
    st.subheader("Tentang Kami")

    st.markdown("""
    ## Road Damage Detector AI

    **Road Damage Detector AI** adalah sistem monitoring kerusakan jalan berbasis
    kecerdasan buatan yang dikembangkan untuk membantu proses identifikasi
    kondisi jalan secara cepat, otomatis, dan informatif.

    Sistem ini menggunakan model **YOLOv8** untuk mendeteksi beberapa jenis
    kerusakan maupun objek jalan melalui gambar, kamera realtime, serta fitur
    capture dari webcam. Hasil deteksi kemudian diolah menjadi ringkasan,
    skor kesehatan jalan, rekomendasi perbaikan, laporan PDF, dashboard statistik,
    serta visualisasi lokasi pada peta.

    ### 🎯 Tujuan Project

    Project ini dibuat sebagai solusi awal untuk membantu masyarakat, mahasiswa,
    maupun instansi dalam melakukan pemantauan kondisi jalan. Dengan sistem ini,
    proses identifikasi kerusakan jalan dapat dilakukan dengan lebih praktis
    tanpa harus melakukan pencatatan manual secara penuh.

    ### 🧠 Teknologi yang Digunakan

    - **Python** sebagai bahasa pemrograman utama
    - **YOLOv8** sebagai model object detection
    - **Streamlit** sebagai framework antarmuka web
    - **OpenCV** untuk pengolahan gambar
    - **Streamlit WebRTC** untuk fitur kamera realtime
    - **Folium** untuk visualisasi peta lokasi kerusakan
    - **FPDF** untuk pembuatan laporan otomatis
    - **Ngrok** untuk akses aplikasi dari perangkat lain

    ### 🛣️ Jenis Objek yang Dideteksi

    - **Pothole** / lubang jalan
    - **Crack** / retakan jalan
    - **Manhole** / penutup saluran jalan

    ### 📊 Fitur Utama Sistem

    - Deteksi kerusakan jalan dari upload gambar
    - Deteksi realtime menggunakan webcam
    - Capture hasil dari kamera webcam
    - Road Health Score untuk menilai kondisi jalan
    - Severity Level untuk mengelompokkan tingkat kerusakan
    - AI Recommendation sebagai saran penanganan
    - Dashboard statistik hasil deteksi
    - Filter data berdasarkan tanggal dan lokasi
    - Preview gambar hasil deteksi
    - Export laporan deteksi ke PDF
    - Export dashboard statistik ke PDF
    - Visualisasi lokasi kerusakan menggunakan peta
    - Analisis tren kerusakan jalan
    - Prioritas perbaikan jalan berdasarkan damage score

    ### 📁 Dataset

    Dataset yang digunakan adalah **Road Damage Dataset: Potholes, Cracks and Manholes**.
    Dataset ini berisi gambar jalan dengan anotasi objek kerusakan yang digunakan
    untuk melatih model YOLOv8 agar mampu mengenali beberapa kategori kerusakan jalan.

    ### ✅ Kelebihan Sistem

    - Memiliki deteksi multiclass, bukan hanya satu jenis kerusakan
    - Dapat digunakan melalui web app yang sederhana dan mudah dipahami
    - Mendukung upload gambar dan kamera realtime
    - Hasil deteksi tersimpan dalam riwayat
    - Memiliki dashboard monitoring dan analisis data
    - Dapat menghasilkan laporan PDF secara otomatis
    - Bisa diakses dari perangkat lain menggunakan ngrok

    ### ⚠️ Batasan Sistem

    - Akurasi sangat dipengaruhi oleh kualitas gambar, pencahayaan, dan sudut kamera
    - Deteksi realtime membutuhkan kondisi kamera yang stabil dan jelas
    - Deteksi objek tertentu seperti manhole masih dapat ditingkatkan dengan dataset tambahan
    - Sistem belum menggantikan inspeksi lapangan secara resmi
    - Koordinat lokasi bergantung pada hasil pencarian alamat otomatis

    ### 🚀 Pengembangan Selanjutnya

    Sistem ini masih dapat dikembangkan lebih lanjut dengan menambahkan dataset
    jalan lokal Indonesia, meningkatkan jumlah data training, melakukan fine-tuning
    model, menambahkan autentikasi pengguna, serta deploy permanen agar aplikasi
    dapat digunakan secara lebih luas.

    ### 👨‍💻 Developer

    Project ini dikembangkan sebagai **Final Project Artificial Intelligence**
    dengan tujuan menerapkan computer vision dalam permasalahan nyata di bidang
    infrastruktur jalan.


    ### Contact Us :
    Whatsapp : +62 852 1499 3241,
    Email    : irsandaud26@gmail.com

    """)
    
st.markdown("---")
st.caption("Final Project Artificial Intelligence IT BootCamp 2026 | Road Damage Detector AI | UBSI Kaliabang - Informatika")
