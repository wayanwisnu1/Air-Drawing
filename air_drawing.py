# ============================================================
# ✋ AIR DRAWING - Menggambar di Udara dengan Tangan!
# ============================================================
# Library yang dibutuhkan:
#   pip install opencv-python mediapipe numpy
# Jalankan:
#   python air_drawing.py
# ============================================================

# --- IMPORT LIBRARY ---
# 'import' artinya kita meminjam alat dari luar
import cv2          # OpenCV: untuk mengakses kamera dan menampilkan gambar
import mediapipe as mp  # MediaPipe: untuk mendeteksi tangan secara otomatis
import numpy as np  # NumPy: untuk membuat kanvas gambar kosong

# ============================================================
# PENGATURAN AWAL (KONSTANTA)
# Variabel dengan huruf kapital = nilai yang tidak berubah
# ============================================================

LEBAR_KAMERA = 1280   # Lebar tampilan kamera (pixel)
TINGGI_KAMERA = 720   # Tinggi tampilan kamera (pixel)

# Daftar warna dalam format BGR (Biru, Hijau, Merah) — kebalikan dari RGB!
DAFTAR_WARNA = {
    "Merah"  : (0,   0,   255),
    "Hijau"  : (0,   255, 0  ),
    "Biru"   : (255, 0,   0  ),
    "Kuning" : (0,   255, 255),
    "Putih"  : (255, 255, 255),
    "Cyan"   : (255, 255, 0  ),
    "Magenta": (255, 0,   255),
}

NAMA_WARNA = list(DAFTAR_WARNA.keys())   # ['Merah', 'Hijau', ...]
NILAI_WARNA = list(DAFTAR_WARNA.values()) # [(0,0,255), ...]

UKURAN_KUAS = [5, 10, 20, 35]  # Pilihan ukuran kuas (pixel)

# ============================================================
# INISIALISASI MediaPipe untuk deteksi tangan
# ============================================================
mp_hands    = mp.solutions.hands        # Modul deteksi tangan
mp_drawing  = mp.solutions.drawing_utils  # Modul gambar titik tangan

# Membuat detektor tangan
# max_num_hands=1  → hanya deteksi 1 tangan
# min_detection_confidence=0.7 → akurasi minimal 70%
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ============================================================
# FUNGSI-FUNGSI (def = mendefinisikan fungsi)
# Fungsi = blok kode yang bisa dipanggil berulang kali
# ============================================================

def buat_kanvas(lebar, tinggi):
    """
    Membuat kanvas hitam kosong untuk menggambar.
    np.zeros → buat array berisi angka 0 (= warna hitam)
    Shape (tinggi, lebar, 3) → 3 saluran warna: B, G, R
    dtype=np.uint8 → tipe data 0–255 untuk warna
    """
    return np.zeros((tinggi, lebar, 3), dtype=np.uint8)


def dapatkan_ujung_jari(hasil_deteksi, lebar, tinggi):
    """
    Mengambil posisi ujung JARI TELUNJUK dari hasil deteksi tangan.
    
    MediaPipe memberi kita 21 titik (landmark) di tangan.
    Titik ke-8 = ujung jari telunjuk (INDEX_FINGER_TIP)
    
    Koordinat dari MediaPipe berbentuk 0.0–1.0 (persentase),
    jadi kita kalikan dengan lebar/tinggi agar jadi pixel nyata.
    """
    if hasil_deteksi.multi_hand_landmarks:
        # Ambil tangan pertama yang terdeteksi
        tangan = hasil_deteksi.multi_hand_landmarks[0]
        
        # Landmark ke-8 = ujung jari telunjuk
        telunjuk = tangan.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
        
        # Konversi dari persentase (0–1) ke koordinat pixel
        x = int(telunjuk.x * lebar)
        y = int(telunjuk.y * tinggi)
        
        # Landmark ke-12 = ujung jari tengah
        tengah = tangan.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
        x_tengah = int(tengah.x * lebar)
        y_tengah = int(tengah.y * tinggi)
        
        return (x, y), (x_tengah, y_tengah), tangan
    
    # Jika tidak ada tangan terdeteksi, kembalikan None
    return None, None, None


def cek_mode_hapus(titik_telunjuk, titik_tengah):
    """
    Cek apakah jari telunjuk DAN tengah sama-sama terangkat
    → Mode HAPUS (eraser) aktif!
    
    Caranya: hitung jarak antara ujung keduanya.
    Jika dekat, artinya kedua jari berdekatan (mode gambar).
    Jika jauh, artinya dua jari terangkat (mode hapus).
    """
    if titik_telunjuk is None or titik_tengah is None:
        return False
    
    dx = titik_telunjuk[0] - titik_tengah[0]  # selisih x
    dy = titik_telunjuk[1] - titik_tengah[1]  # selisih y
    
    # Rumus jarak Euclidean: sqrt(dx² + dy²)
    jarak = (dx**2 + dy**2) ** 0.5
    
    return jarak > 60  # Jika jarak > 60 pixel → dua jari terangkat


def gambar_panel_kontrol(frame, warna_aktif, ukuran_aktif, indeks_warna):
    """
    Menampilkan panel kontrol di bagian atas layar:
    - Kotak-kotak pilihan warna
    - Tombol hapus semua
    - Indikator kuas aktif
    
    cv2.rectangle → gambar kotak
    cv2.putText   → tulis teks
    cv2.circle    → gambar lingkaran
    """
    # Latar belakang panel atas (semi-transparan)
    panel = frame.copy()
    cv2.rectangle(panel, (0, 0), (LEBAR_KAMERA, 80), (20, 20, 20), -1)
    # Blend panel dengan frame (alpha=0.85)
    cv2.addWeighted(panel, 0.85, frame, 0.15, 0, frame)
    
    # --- Gambar kotak warna ---
    for i, (nama, warna) in enumerate(DAFTAR_WARNA.items()):
        x_mulai = 10 + i * 85
        x_akhir = x_mulai + 75
        
        # Kotak warna
        cv2.rectangle(frame, (x_mulai, 8), (x_akhir, 52), warna, -1)
        
        # Border putih jika warna ini yang aktif
        if i == indeks_warna:
            cv2.rectangle(frame, (x_mulai - 3, 5), (x_akhir + 3, 55), (255,255,255), 3)
        
        # Nama warna (teks kecil)
        cv2.putText(frame, nama, (x_mulai + 2, 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)
    
    # --- Tombol HAPUS SEMUA ---
    cv2.rectangle(frame, (LEBAR_KAMERA - 160, 8), (LEBAR_KAMERA - 10, 52), (50, 50, 200), -1)
    cv2.putText(frame, "HAPUS SEMUA", (LEBAR_KAMERA - 155, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    
    # --- Indikator ukuran kuas ---
    cv2.circle(frame, (LEBAR_KAMERA - 200, 30), ukuran_aktif // 2, warna_aktif, -1)


def cek_klik_panel(x, y, indeks_warna_skrg):
    """
    Cek apakah ujung jari menyentuh area panel kontrol (y < 80).
    Jika ya, tentukan aksi: ganti warna atau hapus kanvas.
    
    Mengembalikan: (indeks_warna_baru, harus_hapus_kanvas?)
    """
    if y > 80:
        return indeks_warna_skrg, False  # Tidak menyentuh panel
    
    # Cek apakah menyentuh salah satu kotak warna
    for i in range(len(DAFTAR_WARNA)):
        x_mulai = 10 + i * 85
        x_akhir = x_mulai + 75
        if x_mulai <= x <= x_akhir:
            return i, False  # Ganti ke warna ke-i
    
    # Cek apakah menyentuh tombol Hapus Semua
    if LEBAR_KAMERA - 160 <= x <= LEBAR_KAMERA - 10:
        return indeks_warna_skrg, True  # Hapus kanvas!
    
    return indeks_warna_skrg, False


# ============================================================
# PROGRAM UTAMA
# ============================================================

def main():
    """
    Fungsi utama yang menjalankan seluruh program.
    Berisi loop (perulangan) yang terus berjalan
    selama kamera aktif.
    """
    
    # Buka kamera (angka 0 = kamera bawaan laptop)
    kamera = cv2.VideoCapture(0)
    kamera.set(cv2.CAP_PROP_FRAME_WIDTH,  LEBAR_KAMERA)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, TINGGI_KAMERA)
    
    if not kamera.isOpened():
        print("❌ Kamera tidak bisa dibuka! Pastikan kamera terhubung.")
        return
    
    print("✅ Kamera aktif!")
    print("📌 Kontrol:")
    print("   - Jari TELUNJUK saja  → Mode Menggambar")
    print("   - Jari TELUNJUK + TENGAH → Mode Hapus (eraser)")
    print("   - Sentuh kotak warna di atas → Ganti warna")
    print("   - Tombol HAPUS SEMUA → Bersihkan kanvas")
    print("   - Tombol [Q] → Keluar")
    print("   - Tombol [1-4] → Ganti ukuran kuas")
    
    # --- Variabel status program ---
    kanvas        = buat_kanvas(LEBAR_KAMERA, TINGGI_KAMERA)  # Kanvas gambar
    titik_sebelum = None   # Posisi ujung jari di frame sebelumnya
    indeks_warna  = 0      # Indeks warna aktif (default: Merah)
    indeks_ukuran = 1      # Indeks ukuran kuas (default: 10px)
    
    # --- LOOP UTAMA ---
    # Loop ini berjalan terus-menerus (setiap frame kamera)
    while True:
        
        # 1. Baca satu frame dari kamera
        sukses, frame = kamera.read()
        if not sukses:
            print("⚠️ Gagal membaca frame kamera.")
            break
        
        # 2. Balik frame secara horizontal (mirror) agar lebih natural
        frame = cv2.flip(frame, 1)
        
        # 3. Konversi warna dari BGR ke RGB untuk MediaPipe
        #    (OpenCV pakai BGR, MediaPipe pakai RGB)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # 4. Proses deteksi tangan
        hasil = hands.process(rgb_frame)
        
        # 5. Ambil posisi ujung jari
        warna_aktif  = NILAI_WARNA[indeks_warna]
        ukuran_aktif = UKURAN_KUAS[indeks_ukuran]
        
        pos_telunjuk, pos_tengah, landmark_tangan = dapatkan_ujung_jari(
            hasil, LEBAR_KAMERA, TINGGI_KAMERA
        )
        
        # 6. Gambar titik-titik tangan di frame (opsional, membantu debug)
        if landmark_tangan:
            mp_drawing.draw_landmarks(
                frame, landmark_tangan, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 200, 0), thickness=1, circle_radius=3),
                mp_drawing.DrawingSpec(color=(0, 150, 0), thickness=1)
            )
        
        # 7. Logika menggambar
        if pos_telunjuk:
            x, y = pos_telunjuk
            mode_hapus = cek_mode_hapus(pos_telunjuk, pos_tengah)
            
            # Cek apakah menyentuh panel kontrol
            if y < 80:
                indeks_warna, harus_hapus = cek_klik_panel(x, y, indeks_warna)
                if harus_hapus:
                    kanvas = buat_kanvas(LEBAR_KAMERA, TINGGI_KAMERA)
                titik_sebelum = None  # Reset agar tidak ada garis saat pindah panel
            
            else:
                # Area gambar (y >= 80)
                if mode_hapus:
                    # Mode hapus: gambar lingkaran hitam besar di kanvas
                    if titik_sebelum:
                        cv2.line(kanvas, titik_sebelum, (x, y), (0, 0, 0), 50)
                    cv2.circle(kanvas, (x, y), 25, (0, 0, 0), -1)
                    # Tampilkan indikator penghapus di frame
                    cv2.circle(frame, (x, y), 25, (100, 100, 100), 2)
                    cv2.putText(frame, "HAPUS", (x - 25, y - 35),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 255), 2)
                    titik_sebelum = (x, y)
                
                else:
                    # Mode menggambar: gambar garis dari titik sebelumnya ke sekarang
                    if titik_sebelum:
                        cv2.line(kanvas, titik_sebelum, (x, y), warna_aktif, ukuran_aktif)
                    
                    # Titik kursor di frame
                    cv2.circle(frame, (x, y), ukuran_aktif // 2 + 2, warna_aktif, -1)
                    titik_sebelum = (x, y)
        
        else:
            # Tidak ada tangan terdeteksi → reset titik sebelumnya
            titik_sebelum = None
        
        # 8. Gabungkan kanvas dengan frame kamera
        #    Hanya tampilkan piksel kanvas yang tidak hitam (sudah digambar)
        mask_gambar = kanvas.astype(bool)  # True di mana ada coretan
        frame[mask_gambar] = kanvas[mask_gambar]
        
        # 9. Gambar panel kontrol di atas frame
        gambar_panel_kontrol(frame, warna_aktif, ukuran_aktif, indeks_warna)
        
        # 10. Tampilkan info di pojok kiri bawah
        info = f"Warna: {NAMA_WARNA[indeks_warna]} | Kuas: {ukuran_aktif}px | [Q]=Keluar [1-4]=Ukuran"
        cv2.putText(frame, info, (10, TINGGI_KAMERA - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        
        # 11. Tampilkan hasil ke layar
        cv2.imshow("✋ Air Drawing - Gambar dengan Tanganmu!", frame)
        
        # 12. Cek input keyboard
        tombol = cv2.waitKey(1) & 0xFF
        
        if tombol == ord('q') or tombol == ord('Q'):
            print("👋 Keluar dari program.")
            break
        elif tombol == ord('1'):
            indeks_ukuran = 0   # Kuas terkecil
        elif tombol == ord('2'):
            indeks_ukuran = 1
        elif tombol == ord('3'):
            indeks_ukuran = 2
        elif tombol == ord('4'):
            indeks_ukuran = 3   # Kuas terbesar
        elif tombol == ord('c') or tombol == ord('C'):
            kanvas = buat_kanvas(LEBAR_KAMERA, TINGGI_KAMERA)  # Hapus kanvas
    
    # 13. Selesai: lepaskan resource
    kamera.release()        # Tutup kamera
    cv2.destroyAllWindows() # Tutup semua jendela OpenCV
    print("✅ Selesai.")


# ============================================================
# Entry Point
# Kode ini hanya dijalankan jika file ini dieksekusi langsung
# (bukan di-import oleh file lain)
# ============================================================
if __name__ == "__main__":
    main()