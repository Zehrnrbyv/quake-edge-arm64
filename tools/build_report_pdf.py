"""Build the printable Turkish academic term project report docs/PROJE_RAPORU.pdf.

Generates a self-contained HTML report with:
  - Cover block for Zehra Nur Bayav (Mikroişlemciler / Bilgisayar Mimarisi Term Project)
  - Project summary, hybrid C + ARM64 rationale & requirements checklist
  - Two crisp inline-SVG Flow Charts (Two-stage pipeline + ARM64 SDOT ASM kernel)
  - Course chapter (6-11) architectural mapping table
  - Embedded experimental figures & verified QEMU results/benchmarks
  - Full verbatim source code & build script appendix read directly from disk

Uses headless Google Chrome (or Microsoft Edge) to print A4 PDF with zero extra dependencies.
Usage: python tools/build_report_pdf.py
"""
import base64
import html
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "docs" / "img"
OUT_PDF = ROOT / "docs" / "PROJE_RAPORU.pdf"

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]


def img_data_uri(name: str) -> str:
    raw = (IMG_DIR / name).read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def code_section(rel_path: str, desc: str) -> str:
    content = (ROOT / rel_path).read_text(encoding="utf-8")
    escaped = html.escape(content)
    return (
        f'<div class="code-block">'
        f'<div class="code-title"><span>{html.escape(rel_path)}</span>'
        f'<small>{html.escape(desc)}</small></div>'
        f'<pre><code>{escaped}</code></pre>'
        f'</div>'
    )


SVG_PIPELINE = """
<svg viewBox="0 0 760 270" xmlns="http://www.w3.org/2000/svg" style="width:100%;max-width:740px;height:auto;display:block;margin:8px auto;">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
    </marker>
  </defs>
  <!-- Stage 1 -->
  <rect x="12" y="25" width="140" height="58" rx="8" fill="#f1f5f9" stroke="#475569" stroke-width="1.5"/>
  <text x="82" y="48" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">3-Eksen İvmeölçer</text>
  <text x="82" y="65" text-anchor="middle" font-size="10" fill="#475569">100 Hz Akış (Z, N, E)</text>

  <line x1="152" y1="54" x2="180" y2="54" stroke="#334155" stroke-width="1.5" marker-end="url(#arr)"/>

  <rect x="182" y="25" width="150" height="58" rx="8" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="257" y="47" text-anchor="middle" font-size="11" font-weight="700" fill="#1e3a8a">IIR Yüksek Geçiren +</text>
  <text x="257" y="63" text-anchor="middle" font-size="10" fill="#1d4ed8">STA/LTA (0.5s / 10s, C)</text>

  <line x1="332" y1="54" x2="362" y2="54" stroke="#334155" stroke-width="1.5" marker-end="url(#arr)"/>

  <!-- Decision 1 -->
  <polygon points="432,16 502,54 432,92 362,54" fill="#fef9c3" stroke="#ca8a04" stroke-width="1.5"/>
  <text x="432" y="51" text-anchor="middle" font-size="10.5" font-weight="700" fill="#713f12">STA/LTA</text>
  <text x="432" y="65" text-anchor="middle" font-size="10" fill="#713f12">&gt; 4.0 ?</text>

  <!-- Loop back Hayir -->
  <path d="M 432 16 L 432 4 L 257 4 L 257 24" fill="none" stroke="#64748b" stroke-width="1.2" stroke-dasharray="4,3" marker-end="url(#arr)"/>
  <rect x="275" y="1" width="140" height="13" fill="#ffffff"/>
  <text x="345" y="11" font-size="9.2" fill="#475569" text-anchor="middle">Hayır (sonraki örneği bekle)</text>

  <!-- Evet down -->
  <line x1="502" y1="54" x2="538" y2="54" stroke="#334155" stroke-width="1.5" marker-end="url(#arr)"/>
  <text x="518" y="47" font-size="9.5" font-weight="700" fill="#15803d">Evet</text>

  <rect x="540" y="25" width="205" height="58" rx="8" fill="#f8fafc" stroke="#475569" stroke-width="1.5"/>
  <text x="642" y="47" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">Halka Tampon (3 KB)</text>
  <text x="642" y="64" text-anchor="middle" font-size="10" fill="#475569">1.00 s öncesi + 1.56 s sonrası</text>

  <!-- Connector down to row 2 -->
  <path d="M 642 83 L 642 115 L 112 115 L 112 138" fill="none" stroke="#334155" stroke-width="1.5" marker-end="url(#arr)"/>

  <!-- Row 2 -->
  <rect x="12" y="140" width="200" height="58" rx="8" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="112" y="162" text-anchor="middle" font-size="11" font-weight="700" fill="#1e3a8a">Soft-AGC + INT8 Kuantalama</text>
  <text x="112" y="179" text-anchor="middle" font-size="10" fill="#1d4ed8">256×4 bayt [Z, N, E, L1] (C)</text>

  <line x1="212" y1="169" x2="242" y2="169" stroke="#334155" stroke-width="1.5" marker-end="url(#arr)"/>

  <rect x="244" y="140" width="210" height="58" rx="8" fill="#ecfdf5" stroke="#059669" stroke-width="1.8"/>
  <text x="349" y="162" text-anchor="middle" font-size="11" font-weight="700" fill="#065f46">2. Aşama: INT8 1D-CNN</text>
  <text x="349" y="179" text-anchor="middle" font-size="10" fill="#047857">ARM64 SDOT ASM (393K MAC)</text>

  <line x1="454" y1="169" x2="482" y2="169" stroke="#334155" stroke-width="1.5" marker-end="url(#arr)"/>

  <polygon points="547,132 612,169 547,206 482,169" fill="#fef9c3" stroke="#ca8a04" stroke-width="1.5"/>
  <text x="547" y="166" text-anchor="middle" font-size="10.5" font-weight="700" fill="#713f12">P-Dalgası</text>
  <text x="547" y="180" text-anchor="middle" font-size="10" fill="#713f12">&gt; %50 ?</text>

  <!-- Evet -> Alert -->
  <line x1="612" y1="169" x2="640" y2="169" stroke="#16a34a" stroke-width="1.6" marker-end="url(#arr)"/>
  <text x="625" y="162" font-size="9" font-weight="700" fill="#15803d">Evet</text>
  <rect x="642" y="143" width="106" height="52" rx="8" fill="#dcfce7" stroke="#16a34a" stroke-width="1.8"/>
  <text x="695" y="165" text-anchor="middle" font-size="10.5" font-weight="700" fill="#14532d">[ALERT]</text>
  <text x="695" y="181" text-anchor="middle" font-size="9.5" fill="#166534">DEPREM UYARISI</text>

  <!-- Hayir -> Suppress -->
  <line x1="547" y1="206" x2="547" y2="225" stroke="#dc2626" stroke-width="1.5" marker-end="url(#arr)"/>
  <text x="556" y="218" font-size="9" font-weight="700" fill="#b91c1c">Hayır</text>
  <rect x="457" y="227" width="180" height="34" rx="6" fill="#fee2e2" stroke="#dc2626" stroke-width="1.4"/>
  <text x="547" y="248" text-anchor="middle" font-size="10" font-weight="700" fill="#7f1d1d">[REJECTED] Yanlış Alarm Bastır</text>
</svg>
"""

SVG_SDOT = """
<svg viewBox="0 0 760 220" xmlns="http://www.w3.org/2000/svg" style="width:100%;max-width:740px;height:auto;display:block;margin:8px auto;">
  <defs>
    <marker id="arr2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
    </marker>
  </defs>
  <rect x="10" y="25" width="138" height="58" rx="8" fill="#f1f5f9" stroke="#475569" stroke-width="1.4"/>
  <text x="79" y="47" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">AAPCS64 Giriş</text>
  <text x="79" y="63" text-anchor="middle" font-size="9.5" fill="#334155">x0..x3, w4..w6</text>
  <text x="79" y="75" text-anchor="middle" font-size="9" fill="#64748b">v24=mult, v25=127</text>

  <line x1="148" y1="54" x2="174" y2="54" stroke="#334155" stroke-width="1.4" marker-end="url(#arr2)"/>

  <polygon points="222,22 270,54 222,86 174,54" fill="#fef9c3" stroke="#ca8a04" stroke-width="1.4"/>
  <text x="222" y="51" text-anchor="middle" font-size="10" font-weight="700" fill="#713f12">w4 &gt;= 4?</text>
  <text x="222" y="64" text-anchor="middle" font-size="9" fill="#713f12">(4 satır)</text>

  <line x1="222" y1="86" x2="222" y2="122" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr2)"/>
  <text x="230" y="106" font-size="9" fill="#475569">Hayır</text>
  <rect x="172" y="124" width="100" height="32" rx="14" fill="#e2e8f0" stroke="#475569" stroke-width="1.4"/>
  <text x="222" y="144" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">ret (x30)</text>

  <line x1="270" y1="54" x2="300" y2="54" stroke="#334155" stroke-width="1.4" marker-end="url(#arr2)"/>
  <text x="284" y="47" font-size="9" font-weight="700" fill="#15803d">Evet</text>

  <rect x="302" y="20" width="212" height="68" rx="8" fill="#ecfdf5" stroke="#059669" stroke-width="1.6"/>
  <text x="408" y="40" text-anchor="middle" font-size="10.5" font-weight="700" fill="#065f46">32-Bayt İç Döngü (4-Row Tiled)</text>
  <text x="408" y="56" text-anchor="middle" font-size="9.5" fill="#047857">ldp q0, q1, [x9], #32 (1× girdi oku)</text>
  <text x="408" y="71" text-anchor="middle" font-size="9.5" fill="#047857">8× sdot v16..v19 (128 MAC / tur)</text>

  <line x1="514" y1="54" x2="542" y2="54" stroke="#334155" stroke-width="1.4" marker-end="url(#arr2)"/>

  <rect x="544" y="20" width="204" height="68" rx="8" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="646" y="40" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1e3a8a">Kuyruk (16 B) + Yatay İndirgeme</text>
  <text x="646" y="56" text-anchor="middle" font-size="9.5" fill="#1d4ed8">cbz x14 / 4× sdot (d=80 için)</text>
  <text x="646" y="71" text-anchor="middle" font-size="9.5" fill="#1d4ed8">3× addp → v16.4s = [s0,s1,s2,s3]</text>

  <path d="M 646 88 L 646 112 L 485 112 L 485 126" fill="none" stroke="#334155" stroke-width="1.4" marker-end="url(#arr2)"/>

  <rect x="315" y="128" width="433" height="62" rx="8" fill="#f8fafc" stroke="#334155" stroke-width="1.5"/>
  <text x="531" y="148" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">Vektörel Epilog (Dallanasız &amp; Bit-Exact Q20)</text>
  <text x="531" y="164" text-anchor="middle" font-size="9.5" fill="#334155">ldr q20, [x2], #16 → add → smax (ReLU) → smull/smull2 → rshrn/rshrn2 (#20)</text>
  <text x="531" y="179" text-anchor="middle" font-size="9.5" fill="#334155">smin (#127) → xtn → str s22, [x3], #4 (4× int8 yaz) → w4 -= 4</text>

  <path d="M 315 159 L 290 159 L 290 198 L 222 198 L 222 88" fill="none" stroke="#059669" stroke-width="1.3" stroke-dasharray="4,2" marker-end="url(#arr2)"/>
  <text x="292" y="211" font-size="9" fill="#065f46" text-anchor="middle">Sonraki 4 çıkış kanalı (subs w4, w4, #4; b.gt)</text>
</svg>
"""


def build_html() -> str:
    img_cnn = img_data_uri("cnn_eval.png")
    img_khmn = img_data_uri("stalta_khmn.png")
    img_krts = img_data_uri("stalta_krts.png")
    img_bench = img_data_uri("benchmark_speedup.png")

    appendix = "\n".join([
        code_section("asm/hello_add.S", "AAPCS64 C -> ARM64 Assembly Smoke Testi"),
        code_section("asm/qe_kernels_neon.S", "ARMv8.2 SDOT & ARMv8.0 NEON SIMD Çekirdekleri"),
        code_section("include/qe_io.h", "QEW1 Kayıt Veri Yapısı ve Okuyucu Arayüzü (C Header)"),
        code_section("include/qe_stalta.h", "STA/LTA Tetikleyici Yapısı ve Fonksiyon Bildirimi (C Header)"),
        code_section("include/qe_kernels.h", "C ve ARM64 Assembly Çekirdek Arayüzleri (C Header)"),
        code_section("include/qe_cnn.h", "INT8 1D-CNN Sabitleri, Backend Seçimi ve Arayüz (C Header)"),
        code_section("src/main.c", "Ana Program: İki Aşamalı Sensör Akış Motoru (C11)"),
        code_section("src/qe_stalta.c", "1. Aşama: IIR Yüksek Geçiren Filtre + STA/LTA Tetikleyicisi (C11)"),
        code_section("src/qe_cnn.c", "2. Aşama: Soft-AGC + Sıfır Malloc INT8 1D-CNN Motoru (C11)"),
        code_section("src/qe_kernels_c.c", "Referans Skaler C ve GCC -O2 Çekirdekleri (C11)"),
        code_section("src/qe_io.c", "QEW1 İvme Kaydı Okuyucu (C11)"),
        code_section("Makefile", "ARM64 Çapraz Derleme, Test, Benchmark ve QEMU Demo Betiği"),
        code_section("docker/Dockerfile", "Ubuntu 24.04 + aarch64-linux-gnu-gcc + qemu-user Ortamı"),
        code_section("scripts/dev.ps1", "Windows PowerShell Tek Komutluk Derleme ve QEMU Çalıştırma Betiği"),
        code_section("scripts/dev.sh", "Linux/macOS Shell Derleme ve QEMU Çalıştırma Betiği"),
    ])

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<title>quake-edge-arm64 — Dönem Projesi Raporu (Zehra Nur Bayav)</title>
<style>
  @page {{
    size: A4;
    margin: 15mm 15mm 16mm 15mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", "DejaVu Sans", Arial, sans-serif;
    font-size: 9.8pt;
    line-height: 1.48;
    color: #1e293b;
    margin: 0;
  }}
  .cover-card {{
    border: 1.5px solid #cbd5e1;
    border-left: 6px solid #059669;
    background: #f8fafc;
    border-radius: 6px;
    padding: 14px 18px;
    margin-bottom: 14px;
  }}
  .cover-card h1 {{
    margin: 0 0 6px 0;
    font-size: 16.5pt;
    color: #0f172a;
  }}
  .cover-sub {{
    font-size: 10.2pt;
    color: #334155;
    margin-bottom: 10px;
  }}
  .meta-grid {{
    width: 100%;
    border-collapse: collapse;
    font-size: 9.2pt;
  }}
  .meta-grid td {{
    padding: 3px 6px;
    border-top: 1px solid #e2e8f0;
  }}
  .meta-grid td:first-child {{
    width: 210px;
    font-weight: 700;
    color: #0f172a;
  }}
  h2 {{
    font-size: 12.2pt;
    color: #0f172a;
    border-bottom: 1.5px solid #cbd5e1;
    padding-bottom: 3px;
    margin: 16px 0 8px 0;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.5pt;
    color: #1e3a8a;
    margin: 11px 0 5px 0;
    page-break-after: avoid;
  }}
  p {{ margin: 5px 0 7px 0; text-align: justify; }}
  ul, ol {{ margin: 4px 0 8px 18px; padding: 0; }}
  li {{ margin-bottom: 3px; }}
  table.data {{
    width: 100%;
    border-collapse: collapse;
    margin: 7px 0 11px 0;
    font-size: 8.8pt;
    page-break-inside: avoid;
  }}
  table.data th {{
    background: #f1f5f9;
    color: #0f172a;
    text-align: left;
    padding: 5px 7px;
    border: 1px solid #cbd5e1;
    font-weight: 700;
  }}
  table.data td {{
    padding: 4.5px 7px;
    border: 1px solid #cbd5e1;
    vertical-align: top;
  }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .note {{
    background: #fefce8;
    border-left: 4px solid #eab308;
    padding: 7px 10px;
    font-size: 9pt;
    margin: 8px 0;
  }}
  .fig-box {{
    text-align: center;
    margin: 8px 0 10px 0;
    page-break-inside: avoid;
  }}
  .fig-box img {{
    max-width: 100%;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
  }}
  .fig-pair {{
    display: flex;
    gap: 8px;
    page-break-inside: avoid;
    margin: 6px 0 10px 0;
  }}
  .fig-pair div {{ flex: 1; text-align: center; }}
  .fig-pair img {{
    width: 100%;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
  }}
  .cap {{ font-size: 8.3pt; color: #475569; margin-top: 3px; }}
  code {{
    font-family: "Cascadia Code", "Consolas", "DejaVu Sans Mono", monospace;
    font-size: 8.5pt;
    background: #f1f5f9;
    padding: 1px 3px;
    border-radius: 3px;
  }}
  .page-break {{ page-break-before: always; }}
  .code-block {{
    margin: 8px 0 12px 0;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    overflow: hidden;
  }}
  .code-title {{
    background: #0f172a;
    color: #f8fafc;
    padding: 4px 9px;
    font-size: 8.8pt;
    font-weight: 700;
    display: flex;
    justify-content: space-between;
    page-break-after: avoid;
  }}
  .code-title small {{ font-weight: 400; color: #cbd5e1; }}
  pre {{
    margin: 0;
    padding: 7px 9px;
    background: #f8fafc;
    font-family: "Cascadia Code", "Consolas", "DejaVu Sans Mono", monospace;
    font-size: 7.4pt;
    line-height: 1.32;
    white-space: pre-wrap;
    word-break: break-word;
  }}
  pre code {{ background: none; padding: 0; font-size: inherit; }}
</style>
</head>
<body>

<div class="cover-card">
  <h1>quake-edge-arm64 — Dönem Projesi Raporu</h1>
  <div class="cover-sub">
    Gömülü <b>C11</b> ve Elle Optimize Edilmiş <b>ARM64 NEON / SDOT Assembly</b> ile İki Aşamalı Deprem Erken Uyarı Prototipi
  </div>
  <table class="meta-grid">
    <tr><td>Öğrenci Adı Soyadı</td><td><b>Zehra Nur Bayav</b></td></tr>
    <tr><td>Öğrenci Numarası</td><td><b>434389</b></td></tr>
    <tr><td>Ders ve Dönem</td><td>Mikroişlemciler ve Bilgisayar Mimarisi — Güz Dönemi Projesi (<i>Term Project</i>)</td></tr>
    <tr><td>Hedef Mimari (ISA)</td><td>ARM64 (<code>AArch64</code> — <code>ARMv8.2-A + dotprod</code>)</td></tr>
    <tr><td>Çapraz Derleme ve Emülatör</td><td><code>aarch64-linux-gnu-gcc</code> (Ubuntu 24.04 Docker) + <code>qemu-aarch64 -cpu max</code></td></tr>
    <tr><td>GitHub Deposu</td><td>https://github.com/Zehrnrbyv/quake-edge-arm64</td></tr>
  </table>
</div>

<div class="note">
  <b>Kapsam Notu:</b> Bu proje, Mikroişlemciler dersi dönem ödevi kapsamında geliştirilmiş bir sistem mühendisliği ve donanım optimizasyonu prototipidir; sertifikalı bir can güvenliği erken uyarı sistemi değildir.
</div>

<h2>1. Proje Özeti ve Hibrit (C + Assembly) Yaklaşım Gerekçesi</h2>
<p>
  Depremlerde hızlı ancak zayıf <b>P (Birincil) dalgası</b>, yıkıcı <b>S (İkincil) ve yüzey dalgalarından</b> saniyeler önce ulaşır. Mikrodenetleyici tabanlı ucuz bir ivmeölçer üzerinde çalışan klasik enerji tetikleyicileri (<b>STA/LTA</b>) P dalgasını hızla yakalar; ancak kapı çarpması, ayak sesi veya kamyon geçişi gibi ani titreşimlerde sıkça yanlış alarm üretir.
</p>
<p>
  Dönem ödevi yönergesine uygun olarak <b>hibrit yazılım yaklaşımı</b> uygulanmıştır: sensör okuma, IIR yüksek geçiren filtre, STA/LTA tetikleyicisi, halka tampon yönetimi, Soft-AGC normalizasyonu ve sinir ağı katman akışı taşınabilirlik ve okunabilirlik için <b>C11</b> ile; <code>GCC -O2 C</code> profillemesinde çıkarım süresinin <b>%96.4</b>'ünü (<code>830.39 us / 861.69 us</code>) tükettiği ölçülen <code>INT8</code> matris-vektör çarpımı + ReLU + sabit nokta yeniden kuantalama çekirdeği ise izole edilmiş <b>ARM64 NEON / SDOT Assembly</b> modülü ile yazılmıştır. Ana geliştirme ortamı <code>x86_64</code> Windows olduğundan, gerçek <b>çapraz derleme (cross-compilation)</b> deneyimi için hedef ISA olarak <b>ARM64 (AArch64)</b> seçilmiş ve çıktılar <b>QEMU</b> üzerinde doğrulanmıştır.
</p>

<table class="data">
  <thead><tr><th>Dönem Ödevi İsteri (Term Project)</th><th>Projedeki Karşılığı</th></tr></thead>
  <tbody>
    <tr><td>Taşınabilir yüksek seviyeli dil</td><td><code>C11</code> (<code>src/main.c</code>, <code>src/qe_stalta.c</code>, <code>src/qe_cnn.c</code>, <code>src/qe_kernels_c.c</code>, <code>src/qe_io.c</code>)</td></tr>
    <tr><td>İzole, performans kritik / donanıma özgü Assembly</td><td><code>ARM64</code> (<code>asm/qe_kernels_neon.S</code> — donanımsal <code>SDOT</code> ve taşınabilir <code>NEON</code>; <code>asm/hello_add.S</code>)</td></tr>
    <tr><td>Özgür ISA seçimi, çapraz derleme ve QEMU testi</td><td><code>aarch64-linux-gnu-gcc</code> ile çapraz derleme + <code>qemu-aarch64 -cpu max</code> doğrulama &amp; benchmark</td></tr>
    <tr><td>Kısa açıklama, akış şemaları, kaynak kodlar ve betikler</td><td>Bu raporun tüm bölümleri ve Ek bölümündeki tam kaynak kod + betik listeleri</td></tr>
  </tbody>
</table>

<h2>2. Sistem Mimarisi ve Akış Şemaları (Flow Charts)</h2>
<h3>2.1. İki Aşamalı Gerçek Zamanlı Algılama Akış Şeması</h3>
{SVG_PIPELINE}
<h3>2.2. ARM64 <code>SDOT</code> Assembly Çekirdeği Akış Şeması (<code>qe_qgemv_relu_i8_sdot_asm</code>)</h3>
{SVG_SDOT}

<h2>3. Ders Notlarıyla (6–11. Bölümler) Mimari Eşleştirme</h2>
<table class="data">
  <thead><tr><th>Ders Bölümü</th><th>İşlenen Konu</th><th>Projede Uygulanışı (<code>quake-edge-arm64</code>)</th></tr></thead>
  <tbody>
    <tr><td><b>6. Bölüm</b></td><td>Bellek Organizasyonu ve Doğrulama</td><td>Sıfır dinamik bellekli (<code>malloc</code> yok) sabit yığın/halka tampon yapısı, <code>8,584 B</code> salt-okunur ağırlık dizisi (<code>qe_weights.h</code>) ve bit-bit testler (<code>test_cnn.c</code>)</td></tr>
    <tr><td><b>7. &amp; 8. Bölüm</b></td><td>Register Transfer, ALU, Kontrol</td><td>Paralel <code>INT8</code> çarp-topla (<code>sdot</code>), 64-bit çarpma (<code>smull</code>) ve dallanmasız doygunluk (<code>smax</code>, <code>smin</code>)</td></tr>
    <tr><td><b>9. Bölüm</b></td><td>3-Adresli Talimatlar ve Adresleme Modları</td><td><code>add x11, x10, x5</code>; Anlık: <code>#32, #127</code>; Kayıt Dolaylı / Post-Indexed: <code>ldp q0, q1, [x9], #32</code>, <code>str s22, [x3], #4</code>; Göreli dallanma: <code>b.ge</code>, <code>cbz</code></td></tr>
    <tr><td><b>9. Bölüm</b></td><td>Kaydırma, Alt Rutin ve Yığın</td><td><code>rshrn #20</code> yuvarlamalı sağa kaydırma, <code>xtn</code> daraltma; AAPCS64 çağrı kuralı (<code>x0..x6</code>, <code>ret</code>) ile sıfır <code>PUSH/POP</code> yığın maliyeti</td></tr>
    <tr><td><b>11. Bölüm</b></td><td>G/Ç Akışı ve Seri Tamponlama</td><td><code>100 Hz</code> sensör akışının örnek örnek okunması (<code>qe_stalta_step</code>) ve <code>3 KB</code> dairesel halka tampon</td></tr>
  </tbody>
</table>

<h2>4. Deneysel Sonuçlar, Doğrulama ve Hız Ölçümleri</h2>

<h3>4.1. Türkiye Deprem Verisiyle Eğitim ve Soft-AGC Bulgusu</h3>
<p>
  Kandilli (KOERI) ve USGS kataloglarından 2019–2024 arası <b>50 adet M≥4.4 Türkiye depremi</b> (256 istasyon taranarak <code>620</code> pencere; <b>6 Şubat 2023 haftası tamamen hariç</b>) çekilmiş ve deprem bazlı olarak <code>460</code> eğitim / <code>80</code> doğrulama / <code>80</code> görünmemiş deprem testine ayrılmıştır.
  İlk denemede pencereyi tepe değerine bölmek, yakın istasyonlarda dev S dalgası yüzünden baştaki P dalgasını sıfıra ezdiği için <code>INT8</code> test doğruluğu <code>%87.50</code>'de kalmıştır. <b>Soft-AGC</b> normalizasyonu (<code>y = x / √(x² + (2.5 · RMS)²)</code>) ile görünmemiş depremlerde hem FP32 hem INT8 doğruluğu <b>%93.75</b>'e yükselmiş ve 8-bit kuantalamada <b>%0.00 kayıp</b> elde edilmiştir (Precision: <code>%92.7</code>, Recall: <code>%95.0</code>, Val: <code>%96.25</code>).
</p>
<div class="fig-box">
  <img src="{img_cnn}" alt="INT8 CNN Evaluation">
  <div class="cap">Şekil 1: Görünmemiş 80 Türkiye deprem penceresinde INT8 1D-CNN karmaşıklık matrisi ve sınıf ayrımı.</div>
</div>

<h3>4.2. Bit-Bit Doğrulama ve 6 Şubat 2023 Test Çıktıları (<code>qemu-aarch64</code>)</h3>
<ul>
  <li><b>Birim Testleri (<code>build/test_cnn</code>):</b> <code>d_len = 32, 80, 160</code> ve en uç <code>-128 × -128</code> taşma senaryoları dahil <b>60/60 stres testi</b> ile <b>16/16 altın vektör testi</b> (4 backend × 4 vektör) <code>0</code> farkla geçti.</li>
</ul>
<table class="data">
  <thead><tr><th>Kayıt (Görünmemiş)</th><th class="num">Uzaklık</th><th>1. Aşama (STA/LTA)</th><th>2. Aşama (INT8 CNN)</th><th>Erken Uyarı / Yanlış Alarm Sonucu</th></tr></thead>
  <tbody>
    <tr><td><b>KO.KHMN</b> (Pazarcık)</td><td class="num">22.3 km</td><td><code>+3.68 sn</code></td><td><b><code>+5.24 sn</code> (%62.1)</b></td><td>PGA (<code>0.674 g</code>, <code>+8.07 sn</code>) öncesi <code>2.83 sn</code> (kör bölge); 2 coda gürültüsü <code>%0.0</code> ile reddedildi</td></tr>
    <tr><td><b>KO.KMRS</b> (Kahramanmaraş)</td><td class="num">33.0 km</td><td><code>+3.86 sn</code></td><td><b><code>+5.42 sn</code> (%100.0)</b></td><td>Tetiklemeden <code>1.56 sn</code> sonra doğrulandı</td></tr>
    <tr><td><b>KO.KRTS</b> (Karataş / Adana)</td><td class="num">163.1 km</td><td><code>+32.68 sn</code></td><td><b><code>+34.24 sn</code> (%99.3)</b></td><td>S dalgası (<code>+52.26 sn</code>) öncesi <b>~18 sn</b>, şiddetli sarsıntı (<code>+78.04 sn</code>) öncesi <b>~43.8 sn</b>, PGA öncesi <b>~63.8 sn</b></td></tr>
    <tr><td><b><code>false_alarms.qew</code></b> (Darbe &amp; Kamyon)</td><td class="num">—</td><td>2 tetik (<code>+18.07s</code>, <code>+67.94s</code>)</td><td><b>0 alarm — 2/2 red (%0.0)</b></td><td>STA/LTA'yı tetikleyen tüm yapay darbeler bastırıldı</td></tr>
  </tbody>
</table>
<div class="fig-pair">
  <div><img src="{img_khmn}" alt="KHMN"><div class="cap">Şekil 2a: Pazarcık (22.3 km) — Merkez üssü kör bölgesi.</div></div>
  <div><img src="{img_krts}" alt="KRTS"><div class="cap">Şekil 2b: Adana / Karataş (163.1 km) — Geniş uyarı penceresi.</div></div>
</div>

<h3>4.3. Darboğaz Profilleme ve C vs Assembly Hız Karşılaştırması (<code>qemu-aarch64 -cpu max</code>)</h3>
<p>
  Ödev yaklaşımına uygun olarak önce yüksek seviyeli <code>GCC -O2 C</code> sürümü üzerinde katman bazlı süre profillemesi (<code>N=1500</code>) yapılmış ve toplam çıkarım süresinin <b>%96.4'ünün</b> tek bir çekirdekte toplandığı ölçülerek Assembly optimizasyonu bu çekirdeğe odaklanmıştır:
</p>
<table class="data">
  <thead><tr><th>Profilleme Aşaması (<code>GCC -O2 C</code> Baseline, N=1500)</th><th class="num">Süre (us / çıkarım)</th><th class="num">Pay (%)</th></tr></thead>
  <tbody>
    <tr><td><code>Conv1 GEMV+ReLU+Q20</code> (<code>128 × 16×32</code>)</td><td class="num">141.18 us</td><td class="num">16.4%</td></tr>
    <tr><td><code>Conv2 GEMV+ReLU+Q20</code> (<code>64 × 32×80</code>)</td><td class="num">344.71 us</td><td class="num">40.0%</td></tr>
    <tr><td><code>Conv3 GEMV+ReLU+Q20</code> (<code>32 × 32×160</code>)</td><td class="num">344.50 us</td><td class="num">40.0%</td></tr>
    <tr><td><b>Toplam <code>GEMV+ReLU+Q20</code> Çekirdeği (Assembly Hedefi)</b></td><td class="num"><b>830.39 us</b></td><td class="num"><b>96.4%</b></td></tr>
    <tr><td>Diğer (Padding / Memcpy / MaxPool / GAP / Dense)</td><td class="num">31.31 us</td><td class="num">3.6%</td></tr>
  </tbody>
</table>
<table class="data">
  <thead><tr><th>Backend</th><th class="num">Tam CNN (393K MAC, N=1500)</th><th class="num">Throughput</th><th class="num">Conv3 (32×160, N=80000)</th><th class="num">Hızlanma</th><th>Bit-Exact</th></tr></thead>
  <tbody>
    <tr><td>Scalar C (<code>-O2 -fno-tree-vectorize</code>)</td><td class="num">864.1 us</td><td class="num">910.3 MOPS</td><td class="num">10.91 us/call</td><td class="num">1.00x</td><td>Evet (0 fark)</td></tr>
    <tr><td>GCC <code>-O2</code> C (otomatik vektörleştirme)</td><td class="num">861.7 us</td><td class="num">912.8 MOPS</td><td class="num">10.80 us/call</td><td class="num">1.00x (1.01x çek.)</td><td>Evet (0 fark)</td></tr>
    <tr><td>ARMv8.0 NEON ASM (<code>smull+sadalp</code>)</td><td class="num">607.8 us</td><td class="num">1294.0 MOPS</td><td class="num">7.68 us/call</td><td class="num"><b>1.42x</b> (1.42x çek.)</td><td>Evet (0 fark)</td></tr>
    <tr><td><b>ARMv8.2 SDOT ASM (4-satır tiled)</b></td><td class="num"><b>305.0 us</b></td><td class="num"><b>2579.3 MOPS</b></td><td class="num"><b>3.42 us/call</b></td><td class="num"><b>2.83x (3.19x çek.)</b></td><td><b>Evet (0 fark)</b></td></tr>
  </tbody>
</table>
<p>
  GCC <code>-O2</code> otomatik vektörleştiricisi 64-bit Q20 yuvarlamalı iç çarpım döngüsünü vektörleştiremediği için skaler C ile neredeyse aynı sürede (<code>861.7 us</code>) kalırken, elle yazılmış <code>SDOT</code> Assembly çekirdeği tam ağda <b>2.83×</b>, izole <code>Conv3</code> çekirdeğinde <b>3.16×</b> (skaler C'ye göre <b>3.19×</b>) hızlanma sağlamıştır. <i>(Not: Ölçümler QEMU TCG emülasyonu altında alınmıştır ve buyruk sayısı azalmasını yansıtır; gerçek ARMv8.2 donanımında paralel SIMD boru hatlarıyla kazanç daha da yüksektir.)</i>
</p>
<div class="fig-box">
  <img src="{img_bench}" alt="Benchmark Chart">
  <div class="cap">Şekil 3: QEMU AArch64 üzerinde 4 backend'in tam ağ ve izole çekirdek gecikme karşılaştırması.</div>
</div>

<div class="page-break"></div>
<h2>Ek: Kaynak Kodlar ve Derleme Betikleri</h2>
<p>Ödev yönergesi gereğince yüksek seviyeli C kaynak kodları (<code>.h</code> başlıkları ve <code>.c</code> modülleri), ARM64 Assembly modülleri, Makefile ve çapraz derleme/QEMU betikleri aşağıda tam metin olarak sunulmuştur (<code>include/qe_weights.h</code> 8,584 baytlık sayısal model tablosu olduğundan depo içinde yer almaktadır).</p>
{appendix}

</body>
</html>
"""


def find_browser() -> str:
    for p in CHROME_CANDIDATES:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("Chrome or Edge executable not found for headless PDF generation.")


def main() -> None:
    html_str = build_html()
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tmp:
        tmp.write(html_str)
        tmp_path = Path(tmp.name)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    browser = find_browser()
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={OUT_PDF}",
        tmp_path.as_uri(),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not OUT_PDF.exists() or OUT_PDF.stat().st_size == 0:
            raise RuntimeError(f"PDF export failed (rc={res.returncode}): {res.stderr}")
    finally:
        tmp_path.unlink(missing_ok=True)

    print(f"Generated {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
