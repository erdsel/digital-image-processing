"""
================================================================================
KUMAŞ KUSUR TESPİTİ - WEB UYGULAMASI
================================================================================

Bu dosya, Streamlit framework'ü kullanarak oluşturulmuş interaktif bir
web arayüzüdür. Kullanıcılar:
- Kendi kumaş görüntülerini yükleyebilir
- Örnek görüntülerden seçim yapabilir
- Hassasiyet ayarını değiştirebilir
- Tespit sonuçlarını görsel olarak inceleyebilir

KULLANILAN TEKNİKLER (stain_detector_best.py ile aynı):
- CLAHE (Contrast Limited Adaptive Histogram Equalization)
- Box Filter (Smoothing / Blur)
- Local Mean Subtraction (Arka Plan Çıkarma)
- Thresholding (Eşikleme)
- Morphological Operations (Erosion, Dilation, Opening, Closing)
- Contour Detection (Kontur Tespiti)

ÇALIŞTIRMA:
    streamlit run app.py

Yazar: Klasik Görüntü İşleme Projesi
================================================================================
"""

import streamlit as st
import cv2
import numpy as np
from pathlib import Path
import tempfile

# =============================================================================
# SAYFA AYARLARI
# =============================================================================
# Streamlit sayfa konfigürasyonu - tarayıcı sekmesinde görünen başlık ve ikon
st.set_page_config(
    page_title="Kumaş Kusur Tespiti",  # Tarayıcı sekmesi başlığı
    page_icon="",                      # Tarayıcı sekmesi ikonu
    layout="wide"                        # Geniş layout (tam ekran kullanımı)
)

# CSS ile stil
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        color: #1E88E5;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# LEKE TESPİT SINIFI
# =============================================================================
class StainDetector:
    """
    Leke Tespit Sınıfı - Web Arayüzü Versiyonu

    Bu sınıf, stain_detector_best.py'deki algoritmayı web arayüzü için
    uyarlanmış halidir. Ek olarak kullanıcının seçebileceği hassasiyet
    seviyeleri sunar.

    Hassasiyet Seviyeleri:
    - Düşük: Az tespit, az FP (yanlış alarm) - threshold=30, min_area=8000
    - Orta: Dengeli tespit - threshold=25, min_area=5000 (varsayılan)
    - Yüksek: Çok tespit, çok FP - threshold=18, min_area=3000
    """

    def __init__(self, sensitivity="Orta"):
        """
        Detector'ı belirtilen hassasiyet seviyesiyle başlat.

        Args:
            sensitivity: "Düşük", "Orta" veya "Yüksek"

        Hassasiyet Parametreleri:
        ┌──────────┬───────────┬──────────┬────────┐
        │ Seviye   │ Threshold │ Min Area │ Kernel │
        ├──────────┼───────────┼──────────┼────────┤
        │ Düşük    │ 30        │ 8000     │ 9x9    │
        │ Orta     │ 25        │ 5000     │ 7x7    │
        │ Yüksek   │ 18        │ 3000     │ 5x5    │
        └──────────┴───────────┴──────────┴────────┘

        - Threshold ↑ : Daha az tespit (sadece belirgin lekeler)
        - Min Area ↑  : Küçük tespitler filtrelenir
        - Kernel ↑    : Daha agresif morfoloji (daha fazla temizlik)
        """
        # =====================================================================
        # HASSASİYET AYARLARI
        # =====================================================================
        # Her hassasiyet seviyesi için önceden tanımlanmış parametreler
        settings = {
            "Düşük": {"threshold": 45, "min_area": 5000, "kernel": 11},  # Muhafazakar - az FP
            "Orta": {"threshold": 35, "min_area": 2000, "kernel": 9},    # Dengeli
            "Yüksek": {"threshold": 25, "min_area": 1000, "kernel": 7}   # Agresif - her şeyi yakala
        }
        s = settings.get(sensitivity, settings["Orta"])

        # Seçilen hassasiyete göre parametreleri ayarla
        self.sensitivity = sensitivity   # Hassasiyet seviyesi
        self.threshold = s["threshold"]  # Fark görüntüsü için eşik değeri (yedek)
        self.min_area = s["min_area"]    # Minimum kusur alanı (piksel)

        # =====================================================================
        # CLAHE - Contrast Limited Adaptive Histogram Equalization
        # =====================================================================
        # clipLimit=5.0: Kontrast sınırı (aşırı kontrastı önler)
        # tileGridSize=(16,16): 16x16 blok (her blok için ayrı işlem)
        self.clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(16, 16))

        # =====================================================================
        # STRUCTURING ELEMENT - Morfolojik İşlemler için Yapısal Eleman
        # =====================================================================
        # MORPH_ELLIPSE: Elips şeklinde (daha doğal kenarlar)
        # Boyut hassasiyete göre değişir (5x5, 7x7 veya 9x9)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s["kernel"], s["kernel"]))

    def detect(self, img):
        """
        Ana tespit fonksiyonu - Dual Pipeline Yaklaşımı

        Args:
            img: Giriş görüntüsü (BGR veya grayscale)

        Returns:
            binary: Final binary maske (beyaz=leke, siyah=arka plan)
            diff_norm: Normalize edilmiş fark görüntüsü (ara adım görselleştirme için)

        İşlem Akışı:
        1. Renk dönüşümü (BGR → Grayscale)
        2. CLAHE ile kontrast iyileştirme
        3. Pipeline 1: Local Mean Subtraction
        4. Pipeline 2: Direct Threshold (koşullu)
        5. Birleştirme (OR)
        """
        # =====================================================================
        # ADIM 1: RENK DÖNÜŞÜMÜ
        # =====================================================================
        # Eğer görüntü renkli (BGR) ise grayscale'e çevir
        # Grayscale görüntü tek kanallı (2D array) olur
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        # =====================================================================
        # ADIM 2: CLAHE - KONTRAST İYİLEŞTİRME
        # =====================================================================
        # Adaptive histogram equalization ile kontrastı artır
        # Bu sayede düşük kontrastlı lekeler daha belirgin hale gelir
        enhanced = self.clahe.apply(gray)

        # =====================================================================
        # PIPELINE 1: KÜÇÜK/ORTA LEKELER İÇİN
        # Local Mean Subtraction Yöntemi
        # =====================================================================

        # Adım 1.1: BOX FILTER - 101x101 kernel ile yerel ortalama
        # Her pikselin çevresindeki 101x101 bölgenin ortalaması = arka plan tahmini
        local_mean = cv2.blur(enhanced, (101, 101))

        # Adım 1.2: SUBTRACT - Arka plan çıkarma
        # local_mean - enhanced = Fark görüntüsü
        # Lekeli bölgelerde fark büyük, normal bölgelerde fark küçük
        diff = cv2.subtract(local_mean, enhanced)

        # Adım 1.3: NORMALIZE - 0-255 aralığına ölçeklendirme
        diff_norm = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)
        diff_norm = np.uint8(diff_norm)

        # Adım 1.4: THRESHOLD - Binary maske oluşturma
        # Sabit threshold kullan (hassasiyete göre)
        _, binary1 = cv2.threshold(diff_norm, self.threshold, 255, cv2.THRESH_BINARY)
        binary1 = np.uint8(binary1)

        # Adım 1.5: OPENING - Küçük gürültüleri temizle (Erosion + Dilation)
        binary1 = cv2.morphologyEx(binary1, cv2.MORPH_OPEN, self.kernel)
        binary1 = np.uint8(binary1)

        # Adım 1.6: CLOSING - Leke içindeki delikleri kapat (Dilation + Erosion)
        binary1 = cv2.morphologyEx(binary1, cv2.MORPH_CLOSE, self.kernel)
        binary1 = np.uint8(binary1)

        # =====================================================================
        # PIPELINE 2: BÜYÜK KOYU LEKELER İÇİN
        # Direct Thresholding (Koşullu Aktivasyon)
        # =====================================================================
        # ORİJİNAL görüntüde (CLAHE değil!) koyu piksel sayısını kontrol et
        # CLAHE yapay koyu pikseller oluşturabileceği için orijinal kullanıyoruz
        very_dark_pixels = np.sum(gray < 50)

        if very_dark_pixels > 10000:  # 10.000+ koyu piksel = büyük leke var
            # Adım 2.1: DIRECT THRESHOLD - Koyu pikselleri işaretle
            # THRESH_BINARY_INV: koyu (≤70) → beyaz, açık (>70) → siyah
            _, binary2 = cv2.threshold(gray, 70, 255, cv2.THRESH_BINARY_INV)

            # Adım 2.2: AGRESİF CLOSING - Büyük delikleri kapat (21x21 kernel)
            kernel_close_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
            binary2 = cv2.morphologyEx(binary2, cv2.MORPH_CLOSE, kernel_close_large)

            # Adım 2.3: AGRESİF OPENING - Büyük gürültüleri temizle (31x31 kernel)
            kernel_open_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
            binary2 = cv2.morphologyEx(binary2, cv2.MORPH_OPEN, kernel_open_large)

            # Adım 2.4: BİRLEŞTİRME - İki pipeline'ı OR ile birleştir
            binary = cv2.bitwise_or(binary1, binary2)
        else:
            # Koyu piksel az ise sadece Pipeline 1 kullan
            binary = binary1

        # Final binary mask uint8 olmalı
        binary = np.uint8(binary)
        return binary, diff_norm

    def get_detections(self, binary):
        """
        Binary maskeden tespit listesi oluştur.
        """
        # Binary maskeyi düzgün formata çevir (0 ve 255 değerleri)
        binary = np.asarray(binary, dtype=np.uint8)

        # Debug: Binary maskede beyaz piksel sayısı
        white_pixels = np.sum(binary > 0)
        print(f"DEBUG: Binary maskede beyaz piksel sayısı: {white_pixels}")
        print(f"DEBUG: Binary mask unique values: {np.unique(binary)}")
        print(f"DEBUG: Binary mask shape: {binary.shape}, dtype: {binary.dtype}")

        # 0'dan büyük her şeyi 255 yap (garanti)
        _, binary = cv2.threshold(binary, 1, 255, cv2.THRESH_BINARY)

        # Debug: Threshold sonrası
        white_after = np.sum(binary > 0)
        print(f"DEBUG: Threshold sonrası beyaz piksel: {white_after}")

        # Konturları bul
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Debug: Kontur bilgileri
        print(f"DEBUG: Toplam kontur sayısı: {len(contours)}")
        all_areas = [cv2.contourArea(cnt) for cnt in contours]
        print(f"DEBUG: Tüm kontur alanları: {all_areas[:10]}...")  # İlk 10
        print(f"DEBUG: min_area eşiği: {self.min_area}")

        detections = []
        for cnt in contours:
            area = cv2.contourArea(cnt)

            # min_area kontrolü
            if area >= self.min_area:
                x, y, w, h = cv2.boundingRect(cnt)
                detections.append({"x": x, "y": y, "w": w, "h": h, "area": int(area)})

        print(f"DEBUG: Filtreleme sonrası tespit sayısı: {len(detections)}")
        return detections

    def draw_detections(self, img, detections):
        """
        Tespitleri görüntü üzerine çiz.

        Args:
            img: Orijinal görüntü
            detections: Tespit listesi

        Returns:
            output: Üzerine dikdörtgenler ve etiketler çizilmiş görüntü
        """
        # Grayscale ise BGR'ye çevir (renkli çizim için gerekli)
        if len(img.shape) == 2:
            output = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            output = img.copy()

        # Her tespit için kırmızı dikdörtgen ve alan etiketi çiz
        for det in detections:
            x, y, w, h = det["x"], det["y"], det["w"], det["h"]

            # Kırmızı dikdörtgen çiz (BGR formatında kırmızı = (0, 0, 255))
            cv2.rectangle(output, (x, y), (x+w, y+h), (0, 0, 255), 2)

            # Alan bilgisini etiket olarak yaz
            label = f"{det['area']}px"
            cv2.putText(output, label, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        return output


# =============================================================================
# YARDIMCI FONKSİYONLAR
# =============================================================================
def load_sample_images():
    """
    Örnek görüntüleri yükle.

    Returns:
        samples: Örnek görüntü dosya yollarının listesi (ilk 10 tanesi)
    """
    base = Path("/mnt/c/Users/Asus/Desktop/dgi/images/stain")
    samples = []
    if base.exists():
        # İlk 10 jpg dosyasını al (sıralı)
        for f in sorted(base.glob("*.jpg"))[:10]:
            samples.append(str(f))
    return samples


# =============================================================================
# ANA FONKSİYON - STREAMLIT ARAYÜZÜ
# =============================================================================
def main():
    """
    Streamlit web arayüzünün ana fonksiyonu.

    Arayüz Bileşenleri:
    - Header: Başlık ve alt başlık
    - Sidebar: Ayarlar (hassasiyet, ara adımlar)
    - Tab 1: Görüntü yükleme
    - Tab 2: Örnek görüntüler
    """
    # =========================================================================
    # HEADER - BAŞLIK
    # =========================================================================
    st.markdown('<p class="main-header">🔍 Kumaş Kusur Tespiti</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Klasik Görüntü İşleme ile Leke Tespiti</p>', unsafe_allow_html=True)

    # =========================================================================
    # SIDEBAR - AYARLAR PANELİ
    # =========================================================================
    st.sidebar.header("⚙️ Ayarlar")

    # Hassasiyet seçimi (slider)
    # - Düşük: Muhafazakar, az FP
    # - Orta: Dengeli (varsayılan)
    # - Yüksek: Agresif, çok tespit
    sensitivity = st.sidebar.select_slider(
        "Hassasiyet",
        options=["Düşük", "Orta", "Yüksek"],
        value="Orta",
        help="Yüksek: Daha fazla tespit, daha fazla FP\nDüşük: Daha az tespit, daha az FP"
    )

    # Ara adımları gösterme seçeneği
    # True ise: Orijinal, Fark, Binary, Sonuç (4 görüntü)
    # False ise: Orijinal ve Sonuç (2 görüntü)
    show_intermediate = st.sidebar.checkbox("Ara adımları göster", value=False)

    # Yöntem açıklaması
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Yöntem")
    st.sidebar.markdown("""
    1. **CLAHE** - Kontrast artırma
    2. **Local Mean Sub.** - Arka plan çıkarma
    3. **Thresholding** - Binary maske
    4. **Morfoloji** - Gürültü temizleme
    5. **Contour** - Bounding box
    """)

    # =========================================================================
    # ANA İÇERİK - TABLAR
    # =========================================================================
    tab1, tab2 = st.tabs(["📤 Görüntü Yükle", "📁 Örnek Görüntüler"])

    # -------------------------------------------------------------------------
    # TAB 1: GÖRÜNTÜ YÜKLEME
    # -------------------------------------------------------------------------
    with tab1:
        # Dosya yükleyici widget
        uploaded_file = st.file_uploader(
            "Kumaş görüntüsü yükleyin",
            type=["jpg", "jpeg", "png"],  # Kabul edilen dosya türleri
            help="Gri tonlamalı veya renkli görüntü yükleyebilirsiniz"
        )

        if uploaded_file is not None:
            # Yüklenen dosyayı byte array'e çevir
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)

            # Byte array'den OpenCV görüntüsüne decode et
            # IMREAD_COLOR: BGR formatında renkli görüntü olarak oku
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            # Görüntüyü işle ve sonuçları göster
            process_image(img, sensitivity, show_intermediate)

    # -------------------------------------------------------------------------
    # TAB 2: ÖRNEK GÖRÜNTÜLER
    # -------------------------------------------------------------------------
    with tab2:
        # Örnek görüntülerin listesini al
        samples = load_sample_images()

        if samples:
            # Dropdown ile örnek görüntü seçimi
            # format_func: Tam yol yerine sadece dosya adını göster
            selected = st.selectbox("Örnek görüntü seçin", samples, format_func=lambda x: Path(x).name)

            # Analiz butonu
            if st.button("🔍 Analiz Et", type="primary"):
                # Seçilen görüntüyü oku
                img = cv2.imread(selected)

                # Görüntüyü işle ve sonuçları göster
                process_image(img, sensitivity, show_intermediate)
        else:
            st.warning("Örnek görüntüler bulunamadı. images/stain/ klasörünü kontrol edin.")


# =============================================================================
# GÖRÜNTÜ İŞLEME FONKSİYONU
# =============================================================================
def process_image(img, sensitivity, show_intermediate):
    """
    Görüntüyü işle ve sonuçları Streamlit arayüzünde göster.

    Args:
        img: OpenCV formatında giriş görüntüsü (BGR)
        sensitivity: Hassasiyet seviyesi ("Düşük", "Orta", "Yüksek")
        show_intermediate: Ara adımları göster/gizle (bool)

    İşlem Adımları:
    1. StainDetector oluştur (seçilen hassasiyetle)
    2. detect() ile binary maske oluştur
    3. get_detections() ile tespit listesi al
    4. draw_detections() ile sonuç görüntüsü oluştur
    5. Metrikleri ve görüntüleri göster
    """
    # =========================================================================
    # DETECTOR OLUŞTUR VE ANALİZ YAP
    # =========================================================================
    detector = StainDetector(sensitivity)

    # Spinner ile kullanıcıya işlemin devam ettiğini göster
    with st.spinner("Analiz ediliyor..."):
        # Ana tespit işlemi - Dual Pipeline
        binary, diff = detector.detect(img)

        # DEBUG: Binary mask analizi
        debug_info = {
            "white_pixels": int(np.sum(binary > 0)),
            "unique_values": np.unique(binary).tolist(),
            "shape": binary.shape,
            "max_val": int(np.max(binary)),
            "min_val": int(np.min(binary))
        }

        # Binary maskeden tespit listesi oluştur
        detections = detector.get_detections(binary)

        # DEBUG: Kontur analizi
        binary_copy = np.asarray(binary, dtype=np.uint8)
        _, binary_copy = cv2.threshold(binary_copy, 1, 255, cv2.THRESH_BINARY)
        contours_debug, _ = cv2.findContours(binary_copy, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        debug_info["contour_count"] = len(contours_debug)
        debug_info["contour_areas"] = sorted([cv2.contourArea(c) for c in contours_debug], reverse=True)[:5]
        debug_info["min_area_threshold"] = detector.min_area

        # Tespitleri görüntü üzerine çiz
        result = detector.draw_detections(img, detections)

    # =========================================================================
    # METRİKLER - ÖZET BİLGİLER
    # =========================================================================
    col1, col2, col3 = st.columns(3)

    with col1:
        # Tespit edilen kusur sayısı
        st.metric("Tespit Edilen Kusur", len(detections))

    with col2:
        # Toplam kusur alanı (piksel cinsinden)
        total_area = sum(d["area"] for d in detections)
        st.metric("Toplam Kusur Alanı", f"{total_area:,} px")

    with col3:
        # Durum: Kusurlu veya Temiz
        status = "🔴 KUSURLU" if len(detections) > 0 else "🟢 TEMİZ"
        st.metric("Durum", status)

    # DEBUG bilgisi göster
    with st.expander("🔧 DEBUG Bilgisi (Sorun Giderme)", expanded=True):
        st.write(f"**Binary Mask Beyaz Piksel:** {debug_info['white_pixels']}")
        st.write(f"**Binary Mask Unique Values:** {debug_info['unique_values']}")
        st.write(f"**Binary Mask Max/Min:** {debug_info['max_val']} / {debug_info['min_val']}")
        st.write(f"**Toplam Kontur Sayısı:** {debug_info['contour_count']}")
        st.write(f"**En Büyük 5 Kontur Alanı:** {debug_info['contour_areas']}")
        st.write(f"**Min Area Eşiği:** {debug_info['min_area_threshold']}")
        st.write(f"**Filtreleme Sonrası Tespit:** {len(detections)}")

    st.markdown("---")

    # =========================================================================
    # GÖRÜNTÜLER - ARA ADIMLAR VEYA SADECE SONUÇ
    # =========================================================================
    if show_intermediate:
        # 4 sütunlu görünüm: Orijinal, Fark, Binary, Sonuç
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            # Orijinal görüntü (BGR → RGB dönüşümü gerekli)
            st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Orijinal", use_container_width=True)

        with col2:
            # Fark görüntüsü (Local Mean - Enhanced)
            # Grayscale olduğu için dönüşüm gerekmez
            st.image(diff, caption="Fark Görüntüsü", use_container_width=True)

        with col3:
            # Binary maske (beyaz=leke, siyah=arka plan)
            st.image(binary, caption="Binary Maske", use_container_width=True)

        with col4:
            # Sonuç görüntüsü (üzerinde kırmızı dikdörtgenler)
            st.image(cv2.cvtColor(result, cv2.COLOR_BGR2RGB), caption="Sonuç", use_container_width=True)
    else:
        # 2 sütunlu görünüm: Orijinal ve Sonuç
        col1, col2 = st.columns(2)

        with col1:
            st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Orijinal Görüntü", use_container_width=True)

        with col2:
            st.image(cv2.cvtColor(result, cv2.COLOR_BGR2RGB), caption="Tespit Sonucu", use_container_width=True)

    # =========================================================================
    # DETAY TABLOSU - TESPİT BİLGİLERİ
    # =========================================================================
    if detections:
        st.markdown("### 📋 Tespit Detayları")

        # Her tespit için detay satırı oluştur
        data = []
        for i, det in enumerate(detections, 1):
            data.append({
                "Kusur #": i,                # Sıra numarası
                "X": det["x"],               # Sol üst köşe X koordinatı
                "Y": det["y"],               # Sol üst köşe Y koordinatı
                "Genişlik": det["w"],        # Bounding box genişliği
                "Yükseklik": det["h"],       # Bounding box yüksekliği
                "Alan (px)": det["area"]     # Kusur alanı (piksel)
            })

        # Pandas DataFrame olarak göster
        st.dataframe(data, use_container_width=True)


# =============================================================================
# PROGRAM GİRİŞ NOKTASI
# =============================================================================
if __name__ == "__main__":
    main()
