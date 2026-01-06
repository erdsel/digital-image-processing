"""
================================================================================
KUMAŞ KUSUR TESPİTİ - KLASİK GÖRÜNTÜ İŞLEME İLE LEKE TESPİTİ
================================================================================

Bu dosya, klasik görüntü işleme teknikleri kullanarak kumaş yüzeyindeki
lekeleri tespit eden ana algoritmaları içerir.

KULLANILAN TEKNİKLER:
- CLAHE (Contrast Limited Adaptive Histogram Equalization)
- Box Filter (Smoothing / Blur)
- Local Mean Subtraction (Arka Plan Çıkarma)
- Thresholding (Eşikleme)
- Morphological Operations (Erosion, Dilation, Opening, Closing)
- Contour Detection (Kontur Tespiti)

DUAL PIPELINE YAKLAŞIMI:
- Pipeline 1: Küçük ve orta boyutlu lekeler için (Local Mean Subtraction)
- Pipeline 2: Büyük koyu lekeler için (Direct Thresholding)

Yazar: Klasik Görüntü İşleme Projesi
================================================================================
"""

import cv2
import numpy as np
from pathlib import Path


class StainDetectorBest:
    """
    Leke Tespit Sınıfı

    Bu sınıf, kumaş görüntülerindeki lekeleri tespit etmek için
    dual pipeline yaklaşımı kullanır.

    Attributes:
        clahe: CLAHE nesnesi (kontrast iyileştirme için)
        kernel: Morfolojik işlemler için yapısal eleman (7x7 elips)
        min_area: Minimum kusur alanı (piksel cinsinden)
    """

    def __init__(self):
        """
        Detector'ı başlat ve parametreleri ayarla.

        CLAHE Parametreleri:
        - clipLimit=5.0: Kontrast sınırı. Yüksek değer = daha fazla kontrast.
          5.0, aşırı kontrastı önlerken lekeleri belirginleştirir.
        - tileGridSize=(16,16): Görüntü 16x16=256 bloğa bölünür.
          Her blok için ayrı histogram eşitleme yapılır.

        Kernel (Yapısal Eleman):
        - MORPH_ELLIPSE: Elips şeklinde kernel (daha doğal kenarlar için)
        - (7,7): 7x7 piksel boyutunda (küçük gürültüler için uygun)

        Min Area:
        - 5000 piksel: Bu değerin altındaki tespitler gürültü kabul edilir
        - Düşük değer = daha fazla FP, Yüksek değer = daha fazla FN
        """
        # =====================================================================
        # CLAHE - Contrast Limited Adaptive Histogram Equalization
        # =====================================================================
        # Görüntünün kontrastını artırır. Adaptive olduğu için farklı
        # aydınlık bölgelerinde farklı iyileştirme yapar.
        self.clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(16, 16))

        # =====================================================================
        # STRUCTURING ELEMENT (Yapısal Eleman) - Morfoloji için
        # =====================================================================
        # Elips şeklinde 7x7 kernel. Kare yerine elips kullanıyoruz çünkü
        # elips daha doğal, yuvarlak kenarlar üretir.
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

        # =====================================================================
        # MİNİMUM ALAN EŞİĞİ
        # =====================================================================
        # 5000 piksel altındaki tespitler filtrelenir (gürültü kabul edilir)
        self.min_area = 5000

    def detect(self, img):
        """
        Ana tespit fonksiyonu - Dual Pipeline

        Args:
            img: Giriş görüntüsü (grayscale, uint8)

        Returns:
            binary: Final binary maske (beyaz=leke, siyah=arka plan)

        Pipeline Akışı:
        1. CLAHE ile kontrast iyileştirme
        2. Pipeline 1: Local Mean Subtraction (küçük/orta lekeler)
        3. Pipeline 2: Direct Threshold (büyük koyu lekeler) - koşullu
        4. İki pipeline'ın birleştirilmesi (OR)
        """

        # =====================================================================
        # ADIM 1: CLAHE - KONTRAST İYİLEŞTİRME
        # =====================================================================
        # Kumaş görüntülerinde düzensiz aydınlatma olabilir.
        # CLAHE, görüntüyü bloklara bölerek her blokta ayrı histogram
        # eşitleme yapar. Bu sayede:
        # - Karanlık bölgelerdeki lekeler belirginleşir
        # - Aydınlık bölgelerde aşırı parlaklık önlenir
        # - Tüm görüntüde tutarlı kontrast elde edilir
        enhanced = self.clahe.apply(img)

        # =====================================================================
        # PIPELINE 1: KÜÇÜK/ORTA LEKELER İÇİN
        # Local Mean Subtraction Yöntemi
        # =====================================================================

        # -----------------------------------------------------------------
        # ADIM 1.1: BOX FILTER (BLUR) - YEREL ORTALAMA HESAPLAMA
        # -----------------------------------------------------------------
        # 101x101 kernel ile her pikselin çevresindeki ortalamayı hesapla.
        # Bu "arka plan tahmini" olarak kullanılacak.
        #
        # Neden 101x101?
        # - Küçük kernel (örn. 11x11): Lekeyi de ortlamaya dahil eder → başarısız
        # - Büyük kernel (101x101): Lekeden etkilenmez, gerçek arka planı verir
        #
        # Matematiksel olarak bu bir KONVOLÜSYON işlemidir:
        # Her piksel = çevresindeki 101x101 bölgenin ortalaması
        local_mean = cv2.blur(enhanced, (101, 101))

        # -----------------------------------------------------------------
        # ADIM 1.2: SUBTRACT - FARK GÖRÜNTÜSÜ (ARKA PLAN ÇIKARMA)
        # -----------------------------------------------------------------
        # local_mean - enhanced = Fark görüntüsü
        #
        # Mantık:
        # - Lekeli bölge: enhanced değeri düşük (koyu), local_mean yüksek → FARK BÜYÜK
        # - Normal bölge: enhanced ≈ local_mean → FARK KÜÇÜK (yaklaşık 0)
        #
        # Bu işlem, arka plan değişimlerini elimine eder ve sadece
        # yerel anomalileri (lekeleri) ortaya çıkarır.
        diff = cv2.subtract(local_mean, enhanced)

        # -----------------------------------------------------------------
        # ADIM 1.3: THRESHOLD - BİNARY MASKE OLUŞTURMA
        # -----------------------------------------------------------------
        # Normalize EDİLMEMİŞ fark görüntüsünde eşik değeri 25 kullanıyoruz.
        #
        # NOT: Normalize etmiyoruz çünkü normalize etmek küçük doku
        # farklılıklarını da 0-255'e yayar ve çok fazla FP üretir.
        #
        # threshold=25 seçiminin sebebi:
        # - Düşük (10-15): Çok fazla FP (yanlış alarm)
        # - Yüksek (35+): Gerçek lekeleri kaçırır (düşük recall)
        # - 25: Optimum denge noktası (iyi F1 score)
        #
        # THRESH_BINARY: değer > 25 → 255 (beyaz), değer ≤ 25 → 0 (siyah)
        _, binary1 = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

        # -----------------------------------------------------------------
        # ADIM 1.5: MORPHOLOGICAL OPENING - GÜRÜLTÜ TEMİZLEME
        # -----------------------------------------------------------------
        # Opening = Erosion + Dilation
        #
        # Erosion: Tüm beyaz bölgeleri küçültür
        #   → Küçük beyaz noktalar (gürültü) tamamen kaybolur
        # Dilation: Kalan bölgeleri tekrar büyütür
        #   → Ana leke bölgeleri orijinal boyutuna döner
        #
        # Sonuç: Küçük gürültü noktaları temizlenir, gerçek lekeler korunur
        binary1 = cv2.morphologyEx(binary1, cv2.MORPH_OPEN, self.kernel)

        # -----------------------------------------------------------------
        # ADIM 1.6: MORPHOLOGICAL CLOSING - DELİK KAPATMA
        # -----------------------------------------------------------------
        # Closing = Dilation + Erosion
        #
        # Dilation: Tüm beyaz bölgeleri büyütür
        #   → Leke içindeki küçük siyah delikler kapanır
        # Erosion: Bölgeleri tekrar küçültür
        #   → Orijinal boyuta döner ama delikler kapalı kalır
        #
        # Sonuç: Leke bölgeleri içi dolu, bütün hale gelir
        binary1 = cv2.morphologyEx(binary1, cv2.MORPH_CLOSE, self.kernel)

        # =====================================================================
        # PIPELINE 2: BÜYÜK KOYU LEKELER İÇİN
        # Direct Thresholding Yöntemi (Koşullu Aktivasyon)
        # =====================================================================
        #
        # PROBLEM: Local Mean Subtraction büyük lekelerde başarısız olur!
        #
        # Sebep: Leke 101x101 kernelden büyükse, local_mean de koyu olur.
        #        local_mean - enhanced ≈ 0 → Leke tespit edilemez!
        #
        # ÇÖZÜM: Büyük koyu lekeler için ayrı bir pipeline.

        # -----------------------------------------------------------------
        # ADIM 2.1: AKTİVASYON KOŞULU - KOYU PİKSEL KONTROLÜ
        # -----------------------------------------------------------------
        # ORİJİNAL görüntüde (CLAHE değil!) 50'nin altındaki piksel sayısı
        #
        # Neden ORİJİNAL görüntü?
        # - CLAHE, temiz görüntülerde bile yapay koyu pikseller oluşturabilir
        # - Örnek: defect_free görüntüde CLAHE sonrası 200.000+ yapay koyu piksel
        # - Orijinal görüntüde temiz kumaş → 0 koyu piksel
        # - Orijinal görüntüde lekeli kumaş → 100.000+ gerçek koyu piksel
        #
        # Eşik: 10.000 piksel (bu değerin altı normal kabul edilir)
        very_dark_pixels = np.sum(img < 50)

        if very_dark_pixels > 10000:  # Gerçek büyük koyu leke varsa
            # -----------------------------------------------------------------
            # ADIM 2.2: DIRECT THRESHOLD - DOĞRUDAN EŞİKLEME
            # -----------------------------------------------------------------
            # Orijinal görüntüye threshold=70 ile THRESH_BINARY_INV uygula
            #
            # THRESH_BINARY_INV (ters threshold):
            # - değer ≤ 70 → 255 (beyaz) → Koyu pikseller = LEKE
            # - değer > 70 → 0 (siyah) → Açık pikseller = ARKA PLAN
            #
            # Neden 70?
            # - Çok koyu lekeler genellikle 0-70 aralığında
            # - Normal kumaş dokusu genellikle 100-200 aralığında
            _, binary2 = cv2.threshold(img, 70, 255, cv2.THRESH_BINARY_INV)

            # -----------------------------------------------------------------
            # ADIM 2.3: AGRESİF CLOSING - BÜYÜK DELİKLERİ KAPATMA
            # -----------------------------------------------------------------
            # 21x21 kernel ile closing (Pipeline 1'deki 7x7'den çok daha büyük)
            #
            # Neden bu kadar büyük?
            # - Büyük lekelerin içinde geniş açık bölgeler olabilir
            # - 7x7 kernel bu büyük delikleri kapatamaz
            # - 21x21 kernel (441 piksel) büyük delikleri kapatabilir
            kernel_close_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
            binary2 = cv2.morphologyEx(binary2, cv2.MORPH_CLOSE, kernel_close_large)

            # -----------------------------------------------------------------
            # ADIM 2.4: AGRESİF OPENING - BÜYÜK GÜRÜLTÜLERİ TEMİZLEME
            # -----------------------------------------------------------------
            # 31x31 kernel ile opening (çok agresif temizlik)
            #
            # Neden bu kadar büyük?
            # - threshold=70 düşük bir değer, çok şey yakalıyor
            # - Küçük-orta gürültü blokları da beyaz olarak işaretleniyor
            # - 31x31 kernel (961 piksel) bunları temizler
            # - Sadece gerçekten büyük bölgeler hayatta kalır
            kernel_open_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
            binary2 = cv2.morphologyEx(binary2, cv2.MORPH_OPEN, kernel_open_large)

            # -----------------------------------------------------------------
            # ADIM 2.5: BİRLEŞTİRME - OR İŞLEMİ
            # -----------------------------------------------------------------
            # Pipeline 1 ve Pipeline 2 sonuçlarını birleştir
            #
            # bitwise_or: Her iki maskede de beyaz olan → beyaz
            #             En az birinde beyaz olan → beyaz
            #             İkisinde de siyah olan → siyah
            #
            # Sonuç: Hem küçük hem büyük lekeler tespit edilmiş olur
            binary = cv2.bitwise_or(binary1, binary2)
        else:
            # Koyu piksel sayısı düşükse Pipeline 2'yi atla
            # Sadece Pipeline 1 sonucunu kullan
            binary = binary1

        return binary

    def get_detections(self, binary):
        """
        Binary maskeden tespit listesi oluştur.

        Args:
            binary: Binary maske (beyaz=leke, siyah=arka plan)

        Returns:
            detections: Liste of tuples [(x, y, w, h, area), ...]

        Bu fonksiyon:
        1. Binary maskede konturları bulur
        2. Her konturun alanını hesaplar
        3. Minimum alan filtresini uygular
        4. Bounding box koordinatlarını çıkarır
        """
        # =====================================================================
        # CONTOUR DETECTION - KONTUR TESPİTİ
        # =====================================================================
        # Binary görüntüdeki beyaz bölgelerin sınırlarını bul
        #
        # RETR_EXTERNAL: Sadece dış konturları bul (iç içe konturları atla)
        # CHAIN_APPROX_SIMPLE: Sadece köşe noktalarını sakla (bellek tasarrufu)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = []
        for cnt in contours:
            # -----------------------------------------------------------------
            # ALAN HESAPLAMA VE FİLTRELEME
            # -----------------------------------------------------------------
            # Her konturun alanını hesapla (piksel cinsinden)
            area = cv2.contourArea(cnt)

            # Minimum alan filtresi
            # 5000 pikselden küçük tespitler gürültü kabul edilir
            if area >= self.min_area:
                # ---------------------------------------------------------
                # BOUNDING BOX - SINIRLAYICI DİKDÖRTGEN
                # ---------------------------------------------------------
                # Konturun etrafına tam sığan en küçük dikdörtgeni bul
                # x, y: Sol üst köşe koordinatları
                # w, h: Genişlik ve yükseklik
                x, y, w, h = cv2.boundingRect(cnt)
                detections.append((x, y, w, h, area))

        return detections

    def draw(self, img, detections, gt_bboxes=None):
        """
        Tespitleri görüntü üzerine çiz.

        Args:
            img: Orijinal görüntü
            detections: Tespit listesi [(x, y, w, h, area), ...]
            gt_bboxes: Ground truth bounding box'ları (opsiyonel)

        Returns:
            out: Üzerine dikdörtgenler çizilmiş görüntü

        Renk Kodlaması:
        - Yeşil (0, 255, 0): Ground Truth (gerçek leke konumları)
        - Kırmızı (0, 0, 255): Tespit edilen lekeler
        """
        # Grayscale ise BGR'ye çevir (renkli çizim için)
        out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if len(img.shape) == 2 else img.copy()

        # Ground Truth'ları yeşil ile çiz (varsa)
        if gt_bboxes:
            for x, y, w, h in gt_bboxes:
                cv2.rectangle(out, (x, y), (x+w, y+h), (0, 255, 0), 3)

        # Tespitleri kırmızı ile çiz
        for x, y, w, h, _ in detections:
            cv2.rectangle(out, (x, y), (x+w, y+h), (0, 0, 255), 2)

        return out


def parse_yolo(ann_path, w, h):
    bboxes = []
    if not ann_path.exists():
        return bboxes
    with open(ann_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                _, xc, yc, bw, bh = map(float, parts[:5])
                x = int((xc - bw/2) * w)
                y = int((yc - bh/2) * h)
                bboxes.append((x, y, int(bw*w), int(bh*h)))
    return bboxes


def main():
    base = Path("/mnt/c/Users/Asus/Desktop/dgi")
    img_dir = base / "images" / "stain"
    ann_dir = base / "annotations" / "stain"
    out_dir = base / "output" / "stain_best"
    out_dir.mkdir(parents=True, exist_ok=True)

    detector = StainDetectorBest()

    total_gt = total_gt_found = total_detections = total_fp = 0
    images_with_detection = 0

    files = sorted(img_dir.glob("*.jpg"))
    print(f"Toplam {len(files)} görüntü")
    print("=" * 70)

    for f in files:
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        h, w = img.shape
        binary = detector.detect(img)
        detections = detector.get_detections(binary)
        gt = parse_yolo(ann_dir / f"{f.stem}.txt", w, h)

        if len(detections) > 0:
            images_with_detection += 1

        # GT hit
        gt_found = 0
        for gx, gy, gw, gh in gt:
            for dx, dy, dw, dh, _ in detections:
                cx, cy = dx + dw//2, dy + dh//2
                if gx <= cx <= gx+gw and gy <= cy <= gy+gh:
                    gt_found += 1
                    break

        # FP
        fp = 0
        for dx, dy, dw, dh, _ in detections:
            cx, cy = dx + dw//2, dy + dh//2
            in_gt = any(gx <= cx <= gx+gw and gy <= cy <= gy+gh for gx, gy, gw, gh in gt)
            if not in_gt:
                fp += 1

        total_gt += len(gt)
        total_gt_found += gt_found
        total_detections += len(detections)
        total_fp += fp

        result = detector.draw(img, detections, gt)
        cv2.imwrite(str(out_dir / f"result_{f.name}"), result)

        status = "HIT" if gt_found > 0 else "MISS"
        print(f"[{status:5}] {f.name}: GT={len(gt)}, Det={len(detections)}, Hit={gt_found}/{len(gt)}, FP={fp}")

    print("=" * 70)
    print("\n" + "=" * 70)
    print("SONUÇLAR (BEST)")
    print("=" * 70)

    hit_rate = total_gt_found / total_gt * 100 if total_gt > 0 else 0
    precision = (total_detections - total_fp) / total_detections * 100 if total_detections > 0 else 0
    f1 = 2 * precision * hit_rate / (precision + hit_rate) if (precision + hit_rate) > 0 else 0
    fp_per_image = total_fp / len(files)
    det_per_image = total_detections / len(files)

    print(f"\n📊 PERFORMANS:")
    print(f"   GT Hit Rate (Recall): {hit_rate:.1f}%")
    print(f"   Precision:            {precision:.1f}%")
    print(f"   F1 Score:             {f1:.1f}%")
    print(f"")
    print(f"   Toplam Tespit:        {total_detections}")
    print(f"   True Positive:        {total_detections - total_fp}")
    print(f"   False Positive:       {total_fp}")
    print(f"")
    print(f"   Tespit/Görüntü:       {det_per_image:.1f}")
    print(f"   FP/Görüntü:           {fp_per_image:.1f}")
    print(f"")
    print(f"   Görüntü Sınıflandırma: {images_with_detection}/{len(files)} ({images_with_detection/len(files)*100:.1f}%)")

    print(f"\n📁 Çıktılar: {out_dir}")


if __name__ == "__main__":
    main()
