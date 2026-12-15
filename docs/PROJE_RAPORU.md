# Mikroişlemciler ve Bilgisayar Mimarisi — Dönem Projesi Raporu

## Proje Künyesi
- **Proje Adı:** `quake-edge-arm64` — Gömülü C ve ARM64 NEON / `SDOT` Assembly Tabanlı İki Aşamalı Deprem Erken Uyarı Prototipi
- **Öğrenci Adı Soyadı:** **Zehra Nur Bayav**
- **Öğrenci Numarası:** **434389**
- **Ders / Dönem:** Mikroişlemciler ve Bilgisayar Mimarisi — Güz Dönemi Projesi (*Term Project*)
- **Hedef Mimari (ISA):** ARM64 (`AArch64` — `ARMv8.2-A + dotprod`)
- **Çapraz Derleyici ve Emülatör:** `aarch64-linux-gnu-gcc` (`Ubuntu 24.04` Docker konteyneri içinde) + `qemu-aarch64 -cpu max`
- **GitHub Deposu:** https://github.com/Zehrnrbyv/quake-edge-arm64
- **Yazdırılabilir PDF Sürümü:** [`docs/PROJE_RAPORU.pdf`](PROJE_RAPORU.pdf)

> **Not:** Bu çalışma eğitim ve araştırma amaçlı bir sistem mühendisliği prototipidir; sertifikalı bir can güvenliği uyarı sistemi değildir.

---

## 1. Proje Özeti ve Hibrit (C + Assembly) Yaklaşım Gerekçesi

Deprem anında yer kabuğunda iki temel dalga yayılır: hızlı ancak zayıf **P (Birincil) dalgası** ve ardından gelen yıkıcı **S (İkincil) / yüzey dalgaları**. Deprem erken uyarı sistemlerinin amacı, ilk gelen P dalgasını saptayıp S dalgası ulaşmadan saniyeler önce alarm üretmektir. Ancak mikrodenetleyici tabanlı ucuz bir ivmeölçerde çalışan klasik enerji dedektörleri (**STA/LTA**), kapı çarpması, ayak sesi veya ağır taşıt geçişi gibi ani titreşimlerde sıkça yanlış alarm verir.

Bu projede ödev yönergesinde belirtilen **hibrit yazılım geliştirme yaklaşımı** gerçekçi bir gömülü problem üzerinde uygulanmıştır:
1. **Yüksek Seviyeli Dil (`C11`):** Dosya okuma, 3 eksenli (`Z, N, E`) akış yönetimi, dairesel halka tampon (*circular ring buffer*), IIR yüksek geçiren filtre, STA/LTA tetikleyicisi, Soft-AGC normalizasyonu ve katman akış kontrolü taşınabilirlik, okunabilirlik ve sürdürülebilirlik için C dilinde yazılmıştır.
2. **İzole, Performans Kritik Modül (`ARM64 Assembly`):** `GCC -O2 C` profillemesi sonucunda `1D-CNN` sinir ağının çalışma süresinin **%96.4'ünü** (`861.69 us` toplam sürenin `830.39 us`'sini) tükettiği ölçülen `INT8` matris-vektör çarpımı (`GEMV + ReLU + Q20 sabit nokta yeniden kuantalama`) çekirdeği, [`asm/qe_kernels_neon.S`](../asm/qe_kernels_neon.S) dosyasında elle optimize edilmiş **ARM64 NEON** (`ARMv8.0`) ve donanıma özgü **ARMv8.2-A `SDOT`** (*Signed Dot-Product*) Assembly buyruklarıyla kodlanmıştır.
3. **Neden `AArch64` ISA ve QEMU?** Geliştirme ortamı `x86_64` Windows olduğu için hedef mimari olarak modern gömülü sistemlerde (Cortex-A55/A76, Raspberry Pi, edge AI kartları) yaygın olan **ARM64 (`AArch64`)** seçilmiştir. Proje `aarch64-linux-gnu-gcc` ile gerçek anlamda **çapraz derlenip (cross-compilation)** `qemu-aarch64` emülatörü üzerinde çalıştırılarak test edilmiştir.

### 1.1. Dönem Projesi Ödev Gereksinimleri Karşılama Tablosu

| Ödev İsteri (`Term Project`) | Bu Projedeki Karşılığı |
|---|---|
| **Taşınabilir yüksek seviyeli dil** | `C11` (`src/main.c`, `src/qe_stalta.c`, `src/qe_cnn.c`, `src/qe_kernels_c.c`, `src/qe_io.c`) |
| **İzole, performans kritik / donanıma özgü Assembly** | `ARM64` (`asm/qe_kernels_neon.S` — `ARMv8.2-A SDOT` ve `ARMv8.0 NEON` çekirdekleri; `asm/hello_add.S`) |
| **Özgür ISA seçimi, çapraz derleme ve QEMU testi** | `x86_64` ana makineden `aarch64-linux-gnu-gcc` ile çapraz derleme + `qemu-aarch64 -cpu max` doğrulaması |
| **Kısa açıklama ve akış şemaları (Flow Charts)** | Bölüm 1 ve Bölüm 2 (iki aşamalı sistem akışı + `SDOT` çekirdeği iç döngü şeması) |
| **Yüksek seviyeli ve Assembly kaynak kodları** | Bölüm 4 ve yazdırılabilir PDF rapor eki ([`PROJE_RAPORU.pdf`](PROJE_RAPORU.pdf)) |
| **Derleme betikleri** | Bölüm 5 (`docker/Dockerfile`, `Makefile`, `scripts/dev.ps1`, `scripts/dev.sh`) |

---

## 2. Sistem Mimarisi ve Akış Şemaları (Flow Charts)

### 2.1. İki Aşamalı Gerçek Zamanlı Algılama Akış Şeması

```mermaid
flowchart TD
    S(["Başla: 100 Hz 3-Eksenli İvmeölçer Akışı (Z, N, E)"]) --> HP["1. Derece IIR Yüksek Geçiren Filtre (fc = 0.5 Hz, yerçekimini temizle)"]
    HP --> RB["256 Örneklik Dairesel Halka Tampona Yaz (3 KB sabit bellek)"]
    RB --> ST["Klasik STA/LTA Enerji Oranı Hesapla (0.5 sn / 10 sn)"]
    ST --> D1{"STA/LTA > 4.0?"}
    D1 -- Hayır --> S
    D1 -- Evet --> W["Tetik Sonrası 1.56 sn (156 örnek) Daha Topla"]
    W --> AGC["Soft-AGC Normalizasyonu + INT8 Kuantalama (256x4 bayt)"]
    AGC --> CNN["2. Aşama: INT8 1D-CNN İleri Besleme (ARM64 SDOT ASM Çekirdeği)"]
    CNN --> D2{"P-Dalgası Olasılığı > %50?"}
    D2 -- Evet --> AL["[ALERT] GERÇEK DEPREM P-DALGASI ONAYLANDI"]
    D2 -- Hayır --> RJ["[REJECTED] YANLIŞ ALARM BASTIRILDI"]
    AL --> S
    RJ --> S
```

### 2.2. ARM64 `SDOT` Assembly Çekirdeği Akış Şeması (`qe_qgemv_relu_i8_sdot_asm`)

```mermaid
flowchart TD
    A(["Giriş: x0=patch, x1=weights, x2=bias, x3=out, w4=c_out, w5=d_len, w6=mult"]) --> B["Sabitleri Yükle: v24=mult, v25=127, v26=0"]
    B --> C{"w4 >= 4?"}
    C -- Hayır --> Z(["ret (x30 ile dön)"])
    C -- Evet --> D["4 Çıkış Satırı İşaretçilerini Hazırla (x10..x13) ve v16..v19=0"]
    D --> E{"Kalan x14 >= 32?"}
    E -- Evet --> F["ldp q0, q1, [x9], #32 (Girdi yamasını 1 kez oku)"]
    F --> G["4 Satır x 2 SDOT = 128 INT8 MAC Hesapla, x14 -= 32"]
    G --> E
    E -- Hayır --> H{"Kalan x14 == 16?"}
    H -- Evet --> I["16 Baytlık Kuyruk: ldr + 4 x sdot"]
    H -- Hayır --> J["addp ile 4 Akümülatörü Tek Vektöre İndirge (v16.4s)"]
    I --> J
    J --> K["ldr q20, [x2], #16 -> Bias Ekle -> smax ile Dallanasız ReLU"]
    K --> L["smull / smull2 + rshrn / rshrn2 (Bit-Exact Q20 Yuvarlama)"]
    L --> M["smin [0..127] -> xtn (int32->int8) -> str s22, [x3], #4"]
    M --> N["w4 -= 4"]
    N --> C
```

---

## 3. Ders Notlarıyla (6–11. Bölümler) Mimari Eşleştirme

Projede kullanılan C ve ARM64 Assembly teknikleri, ders notlarında işlenen bilgisayar mimarisi kavramlarının doğrudan pratiğe dökülmüş halidir:

| Ders Bölümü | İşlenen Kavram | Projedeki Karşılığı (`quake-edge`) |
|---|---|---|
| **6. Bölüm** | Bellek Organizasyonu ve Veri Bütünlüğü | Sabit yığın/halka tampon mimarisi (`malloc` yok), `8,584 B` salt-okunur ağırlık tablosu (`qe_weights.h`) ve bit-bit altın vektör doğrulaması (`test_cnn.c`) |
| **7. & 8. Bölüm** | Register Transfer, ALU, Mikroişlemler | Tek çevrimde paralel `INT8` çarp-topla (`sdot`), `64-bit` genişletilmiş çarpma (`smull`) ve donanımsal doygunluk (`smax`, `smin`) |
| **9. Bölüm** | 3-Adresli Talimatlar | `add x11, x10, x5`, `sub x14, x14, #32` (ders notlarındaki `ADD R1, R2, R3` formatı) |
| **9. Bölüm** | Adresleme Modları | **Anlık (Immediate):** `#4, #16, #32, #127`<br>**Kayıt (Register):** `mov x9, x0`<br>**Kayıt Dolaylı / Post-Indexed:** `ldp q0, q1, [x9], #32`, `str s22, [x3], #4`<br>**Göreli Dallanma (Relative Branch):** `b.lt`, `b.ge`, `cbz`, `b.gt` |
| **9. Bölüm** | Kaydırma ve Bit Manipülasyonu | `rshrn v22.2s, v22.2d, #20` (yuvarlamalı 20 bit sağa kaydırma) ve `xtn` daraltma |
| **9. Bölüm** | Alt Rutin Çağrısı ve Stack | AAPCS64 çağrı kuralı (`x0..x6` argümanları, `x30` dönüş adresi, `ret`); sadece *caller-saved* register kullanımıyla yığın (`PUSH`/`POP`) yükünün sıfırlanması |
| **11. Bölüm** | Giriş/Çıkış Akışı ve Sensör Arayüzü | `100 Hz` seri sensör akışının örnek örnek işlenmesi (`qe_stalta_step`) ve kesintisiz `3 KB` dairesel halka tampon |

---

## 4. Kaynak Kodların Açıklaması

### 4.1. Yüksek Seviyeli (`C11`) Modüller

- **`src/qe_io.c` & `include/qe_io.h`:** `QEW1` ikili formatındaki 3 eksenli (`Z, N, E`) ivme kayıtlarını (`g` biriminde) okur.
- **`src/qe_stalta.c` & `include/qe_stalta.h`:** 1. aşama sensör ön işleyicisidir. 1. derece IIR yüksek geçiren filtre ile yerçekimini temizler, anlık enerjiyi (`cf = z² + n² + e²`) hesaplar ve özyinelemeli kısa/uzun pencere ortalamalarıyla (`STA = 0.5 sn`, `LTA = 10 sn`) `STA/LTA > 4.0` olduğunda tetik üretir.
- **`src/qe_cnn.c` & `include/qe_cnn.h`:**
  - `qe_cnn_quantize_window()`: Tetiklenen `256` örneklik (`2.56 sn`) pencereye **Soft-AGC** ($y = x / \sqrt{x^2 + (2.5 \cdot \text{RMS})^2}$) uygular ve `[Z, N, E, L1_zarf]` olarak `256 × 4` `int8_t` tensörüne dönüştürür.
  - `qe_cnn_infer_custom()`: `Conv1 (4→16, K=8, s=2)` → `MaxPool(2)` → `Conv2 (16→32, K=5)` → `MaxPool(2)` → `Conv3 (32→32, K=5)` → `GlobalAvgPool` → `Dense (32→2)` katmanlarını yığın üzerindeki sabit tamponlarla (`< 6 KB`) çalıştırır.
- **`src/qe_kernels_c.c`:** Taşınabilir skaler C (`-fno-tree-vectorize`) ve derleyici optimizasyonlu C (`-O2`) referans çekirdeklerini içerir.
- **`src/main.c`:** İki aşamalı ana döngüyü yürütür ve `--scalar`, `--opt`, `--neon`, `--sdot` bayraklarıyla çalışma zamanında backend seçilmesini sağlar.

### 4.2. ARM64 Assembly Modülleri

#### A. Başlangıç Test Modülü ([`asm/hello_add.S`](../asm/hello_add.S))
Çapraz derleme ve C–Assembly bağlantı kuralını doğrulayan en küçük modüldür:
```armasm
    .text
    .global asm_add
    .type   asm_add, %function
asm_add:
    add     x0, x0, x1      // x0 <- x0 + x1 (3-adresli register işlemi)
    ret                     // Bağlantı kaydındaki (x30) adrese geri dön
```

#### B. Kritik Performans Çekirdeği ([`asm/qe_kernels_neon.S`](../asm/qe_kernels_neon.S))
Toplam **393,280 INT8 MAC** işleminin >%95'ini yapan `qe_qgemv_relu_i8_sdot_asm` çekirdeğinin iç döngü ve epilog mantığı:
```armasm
.Lsdot_loop32:
    ldp     q0, q1, [x9], #32         // Girdi yamasından 32 baytı TEK SEFERDE oku
    ldp     q2, q3, [x10], #32        // 0. çıkış kanalının 32 ağırlığını oku
    sdot    v16.4s, v0.16b, v2.16b    // 16 paralel INT8 çarp-topla (lane 0..15)
    sdot    v16.4s, v1.16b, v3.16b    // 16 paralel INT8 çarp-topla (lane 16..31)
    // ... aynı girdi q0, q1 kullanılarak x11, x12, x13 satırları (v17, v18, v19) hesaplanır
    sub     x14, x14, #32
    cmp     x14, #32
    b.ge    .Lsdot_loop32

.Lsdot_epilogue:
    addp    v16.4s, v16.4s, v17.4s    // 4 satırın kısmi toplamlarını yatay indirge
    addp    v18.4s, v18.4s, v19.4s
    addp    v16.4s, v16.4s, v18.4s
    ldr     q20, [x2], #16            // 4 adet INT32 bias oku
    add     v16.4s, v16.4s, v20.4s    // Bias ekle
    smax    v16.4s, v16.4s, v26.4s    // Dallanmasız ReLU: max(acc, 0)
    smull   v22.2d, v16.2s, v24.2s    // 64-bit çarpım (acc * mult)
    smull2  v23.2d, v16.4s, v24.4s
    rshrn   v22.2s, v22.2d, #20       // Yuvarlamalı >> 20 sabit nokta ölçekleme
    rshrn2  v22.4s, v23.2d, #20
    smin    v22.4s, v22.4s, v25.4s    // [0..127] doygunluk sınırı
    xtn     v22.4h, v22.4s            // int32 -> int16 daraltma
    xtn     v22.8b, v22.8h            // int16 -> int8 daraltma
    str     s22, [x3], #4             // 4 adet INT8 sonucu belleğe yaz
```
Aynı dosyada ayrıca `dotprod` uzantısı olmayan eski ARMv8.0 işlemciler için `smull` + `sadalp` kullanan `qe_qgemv_relu_i8_neon_asm` ve son katman için `qe_dot_i8_sdot_asm` yer alır.

---

## 5. Derleme ve QEMU Çalıştırma Betikleri

### 5.1. Çapraz Derleme Konteyneri ([`docker/Dockerfile`](../docker/Dockerfile))
```dockerfile
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc-aarch64-linux-gnu libc6-dev-arm64-cross qemu-user make ca-certificates \
    && rm -rf /var/lib/apt/lists/*
ENV QEMU_LD_PREFIX=/usr/aarch64-linux-gnu
WORKDIR /work
```

### 5.2. `Makefile`
```makefile
# quake-edge build system
# Cross-compiles hybrid C + ARM64 NEON/SDOT assembly for AArch64 and runs under QEMU.

ifeq ($(origin CC),default)
CC := aarch64-linux-gnu-gcc
endif
QEMU       ?= qemu-aarch64
QEMU_FLAGS ?= -cpu max
CFLAGS     ?= -O2 -Wall -Wextra -std=c11 -march=armv8.2-a+dotprod
CFLAGS     += -Iinclude -D_DEFAULT_SOURCE
LDFLAGS    ?= -static
LDLIBS     := -lm

BUILD    := build
ASM_SRCS := asm/qe_kernels_neon.S
CNN_SRCS := src/qe_cnn.c src/qe_kernels_c.c $(ASM_SRCS)
APP_SRCS := src/main.c src/qe_io.c src/qe_stalta.c $(CNN_SRCS)
REC      ?= data/khmn.qew

.PHONY: all test bench demo hello run-hello run clean

all: $(BUILD)/quake-edge $(BUILD)/test_cnn $(BUILD)/bench_kernels

$(BUILD)/quake-edge: $(APP_SRCS) $(wildcard include/*.h) | $(BUILD)
	$(CC) $(CFLAGS) $(APP_SRCS) -o $@ $(LDFLAGS) $(LDLIBS)

$(BUILD)/test_cnn: tests/test_cnn.c $(CNN_SRCS) $(wildcard include/*.h) tests/golden_cnn.h | $(BUILD)
	$(CC) $(CFLAGS) tests/test_cnn.c $(CNN_SRCS) -o $@ $(LDFLAGS) $(LDLIBS)

$(BUILD)/bench_kernels: benchmarks/bench_kernels.c $(CNN_SRCS) $(wildcard include/*.h) tests/golden_cnn.h | $(BUILD)
	$(CC) $(CFLAGS) benchmarks/bench_kernels.c $(CNN_SRCS) -o $@ $(LDFLAGS) $(LDLIBS)

test: $(BUILD)/test_cnn
	$(QEMU) $(QEMU_FLAGS) $<

bench: $(BUILD)/bench_kernels
	$(QEMU) $(QEMU_FLAGS) $<

run: $(BUILD)/quake-edge
	$(QEMU) $(QEMU_FLAGS) $< $(REC) $(BUILD)/ratios.f32

demo: $(BUILD)/quake-edge
	$(QEMU) $(QEMU_FLAGS) $< data/khmn.qew
	$(QEMU) $(QEMU_FLAGS) $< data/kmrs.qew
	$(QEMU) $(QEMU_FLAGS) $< data/krts.qew
	$(QEMU) $(QEMU_FLAGS) $< data/false_alarms.qew

$(BUILD)/hello: tests/hello.c asm/hello_add.S | $(BUILD)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

hello: $(BUILD)/hello

run-hello: $(BUILD)/hello
	$(QEMU) $(QEMU_FLAGS) $<

$(BUILD):
	mkdir -p $(BUILD)

clean:
	rm -rf $(BUILD)
```

### 5.3. Windows & Linux/macOS Çalıştırma Betikleri

**Windows (`scripts/dev.ps1`):**
```powershell
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Target = @("all"))

$root = Split-Path -Parent $PSScriptRoot
$image = "quake-edge-dev"

docker image inspect $image *> $null
if ($LASTEXITCODE -ne 0) {
    docker build -t $image (Join-Path $root "docker")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

docker run --rm -v "${root}:/work" $image make @Target
exit $LASTEXITCODE
```

**Linux / macOS (`scripts/dev.sh`):**
```sh
#!/usr/bin/env sh
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE=quake-edge-dev
docker image inspect "$IMAGE" >/dev/null 2>&1 || docker build -t "$IMAGE" "$ROOT/docker"
docker run --rm -v "$ROOT:/work" "$IMAGE" make "${@:-all}"
```

---

## 6. Deneysel Sonuçlar ve Doğrulama

### 6.1. Model Eğitimi, Soft-AGC ve `INT8` Kuantalama
Kandilli (KOERI) ve USGS kataloglarından 2019–2024 arası **50 adet M≥4.4 Türkiye depremi** (256 istasyon taranarak `620` pencere; **6 Şubat 2023 haftası tamamen hariç**) çekilip deprem bazlı ayrılmıştır (`460` eğitim, `80` doğrulama, `80` görünmemiş deprem testi).

- İlk denemede pencereyi tepe değerine (`max`) böldüğümüzde, merkez üssüne yakın istasyonlarda P dalgasından hemen sonra gelen büyük S dalgası P dalgasını ezdiği için `INT8` test doğruluğu `%87.50`'de (Pazarcık olasılığı `%15.7`) kalmıştır.
- **Soft-AGC** normalizasyonuna geçildiğinde, hiç görülmemiş depremlerde doğruluk hem FP32'de hem INT8'de **`%93.75`**'e çıkmış ve 8-bit kuantalamada **`%0.00` doğruluk kaybı** elde edilmiştir (`TP=38, TN=37, FP=3, FN=2 | Precision=%92.7, Recall=%95.0`).

![INT8 1D-CNN Değerlendirme](img/cnn_eval.png)

### 6.2. Bit-Bit Doğrulama (`qemu-aarch64 -cpu max build/test_cnn`)
- **60/60 Çekirdek Stres Testi Geçti:** `d_len = 32, 80, 160` ve `-128 × -128` uç değerleri dahil tüm rastgele denemelerde `Scalar C`, `NEON ASM` ve `SDOT ASM` **birebir aynı (`0` fark)** sonuç üretmiştir.
- **16/16 Altın Vektör Testi Geçti:** Python referansı ile 4 AArch64 backend'inin ürettiği `int32_t` logitler bit düzeyinde özdeştir.

### 6.3. Hiç Görülmemiş 6 Şubat 2023 Kayıtları & Yanlış Alarm Testi (`SDOT ASM`)

| Kayıt | Uzaklık | 1. Aşama (`STA/LTA`) | 2. Aşama (`INT8 CNN`) | Erken Uyarı / Yanlış Alarm Analizi |
|---|---:|---|---|---|
| **KO.KHMN** (Pazarcık) | 22.3 km | `+3.68 sn` | **`+5.24 sn` (%62.1)** | PGA (`0.674 g`, `+8.07 sn`) öncesi `2.83 sn` *(merkez üssü kör bölgesi)*; kayıttaki 2 coda gürültüsü `%0.0` ile reddedildi |
| **KO.KMRS** (Kahramanmaraş) | 33.0 km | `+3.86 sn` | **`+5.42 sn` (%100.0)** | Tetiklemeden `1.56 sn` sonra doğrulandı |
| **KO.KRTS** (Karataş / Adana) | 163.1 km | `+32.68 sn` | **`+34.24 sn` (%99.3)** | S dalgası (`+52.26 sn`) öncesi **~18 sn**, şiddetli sarsıntı (`+78.04 sn`) öncesi **~43.8 sn**, PGA (`0.072 g`, `+98.02 sn`) öncesi **~63.8 sn** |
| **`false_alarms.qew`** (Kapı çarpması & kamyon) | — | 2 tetik (`+18.07 sn`, `+67.94 sn`) | **0 alarm — 2/2 red (%0.0)** | STA/LTA'yı yanıltan darbelerin tamamı bastırıldı |

| Pazarcık (`KO.KHMN`, 22.3 km) | Adana / Karataş (`KO.KRTS`, 163.1 km) |
|---|---|
| ![KHMN](img/stalta_khmn.png) | ![KRTS](img/stalta_krts.png) |

### 6.4. Darboğaz Profilleme ve Performans Karşılaştırması (`qemu-aarch64 -cpu max build/bench_kernels`)

Ödevde belirtilen *"yüksek seviyeli kodu analiz edip optimize edilmesi gereken darboğazı bulma"* adımı için, ilk olarak `GCC -O2 C` sürümü üzerinde `N=1500` tekrarlı katman bazlı süre profillemesi yapılmıştır:

| Aşama / Çekirdek (`GCC -O2 C`) | Süre (`us / çıkarım`) | Pay (%) |
|---|---:|---:|
| `Conv1 GEMV+ReLU+Q20` (`128 × 16×32`) | `141.18 us` | `%16.4` |
| `Conv2 GEMV+ReLU+Q20` (`64 × 32×80`) | `344.71 us` | `%40.0` |
| `Conv3 GEMV+ReLU+Q20` (`32 × 32×160`) | `344.50 us` | `%40.0` |
| **Toplam `GEMV+ReLU+Q20` Çekirdeği (Assembly Hedefi)** | **`830.39 us`** | **`%96.4`** |
| Diğer (Padding / Memcpy / MaxPool / GAP / Dense) | `31.31 us` | `%3.6` |

Toplam sürenin **%96.4'ünün** tek bir çekirdekte yoğunlaştığı ölçüldükten sonra 4 farklı yürütme arka ucu karşılaştırılmıştır:

| Backend | Tam CNN (`393,280` MAC, N=1500) | Throughput | Conv3 Çekirdeği (`32×160`, N=80000) | Hızlanma | Bit-Exact |
|---|---:|---:|---:|---:|:---:|
| **Scalar C** (`-O2 -fno-tree-vectorize`) | `864.1 us` | `910.3 MOPS` | `10.91 us/call` | `1.00x` | ✅ |
| **GCC `-O2` C** (otomatik vektörleştirme) | `861.7 us` | `912.8 MOPS` | `10.80 us/call` | `1.00x` *(1.01x çekirdek)* | ✅ |
| **ARMv8.0 NEON ASM** (`smull+sadalp`) | `607.8 us` | `1294.0 MOPS` | `7.68 us/call` | **`1.42x`** (`1.42x` çekirdek) | ✅ |
| **ARMv8.2 `SDOT` ASM** (4-kanal tiled) | **`305.0 us`** | **`2579.3 MOPS`** | **`3.42 us/call`** | **`2.83x`** (**`3.19x` çekirdek**) | ✅ |

> **Analiz:** GCC `-O2` otomatik vektörleştiricisi, iç çarpım sonrası `int64_t` Q20 yuvarlama yapısını vektörleştiremediği için skaler C ile neredeyse aynı performansta (`861.7 us`) kalmıştır. Buna karşın elle yazılmış `SDOT` Assembly çekirdeği, tam ağda **`2.83×`**, izole `Conv3` çekirdeğinde **`3.16×`** (skaler C'ye göre **`3.19×`**) hızlanma sağlamıştır. *(Not: Ölçümler QEMU TCG yazılım emülasyonu altında alınmıştır ve buyruk sayısı azalmasını yansıtır; gerçek ARMv8.2 donanımında paralel SIMD boru hatları sayesinde hızlanma daha da belirgin olacaktır.)*

![Benchmark Hız Karşılaştırması](img/benchmark_speedup.png)

---

## 7. Sonuç

Bu dönemde **Zehra Nur Bayav** tarafından `quake-edge-arm64` projesi kapsamında taşınabilir yüksek seviyeli **C11** kodu ve donanıma özgü **ARM64 NEON / `SDOT` Assembly** çekirdekleri tek bir gömülü sistemde birleştirilmiş; çapraz derleme, QEMU doğrulaması, sıfır dinamik bellekli `8.4 KB` yapay zekâ çıkarımı ve gerçek 6 Şubat 2023 sismik verileri üzerinde uçtan uca test edilmiştir. Tüm kaynak kodlar, akış şemaları ve derleme betikleri [`docs/PROJE_RAPORU.pdf`](PROJE_RAPORU.pdf) dosyasında bir arada sunulmuştur.
