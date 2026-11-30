# ANOR-D-26-02352 — Makale ↔ Kod ↔ Sonuç İncelemesi

Bu rapor üç işi kapsar:

1. Makaledeki sayıların repodaki JSON sonuçlarıyla tutarlılık denetimi.
2. Tablo ve şekillerin hazır sonuçlardan yeniden üretilmesi.
3. Kodun hata ve metodoloji açısından incelenmesi.

Ayrıca bazı bulgular küçük deneylerle doğrulandı (Bölüm 4). Bu deneylerin betikleri `inceleme/kontroller/` klasöründe. Kodda hiçbir değişiklik yapılmadı.

---

## Özet: önem sırasına göre bulgular

| # | Bulgu | Önem | Nerede |
|---|-------|------|--------|
| A1 | Açıklama metrikleri (fidelity, stabilite, sparsity) öğrenilen politikayı değil, ortamın sabit tahsis haritasını ölçüyor. **Eğitilmemiş** ajan bile 0,89 fidelity, 1,00 stabilite ve 0,19 sparsity alıyor; eğitilmiş ajan 0,65 alıyor. | **Kritik** (RQ3'ün temeli) | `agent_mappo.py:452-506`, `experiments.py:90-107` |
| A2 | `n_workers=1` iken her güncellemede ortam yeniden kuruluyor ve RNG sıfırlanıyor. Sonuç: tüm eğitim, **aynı 16 senaryo** üzerinde yapılıyor; 10 tohumda da senaryolar aynı. | **Kritik** (yöntem tanımıyla çelişiyor) | `agent_mappo.py:540-551` |
| A3 | κ (kıtlık) çarpanı patlamaları (burst) hesaba katmıyor. "κ = 1,0 orta kıtlık" fiilen arz/talep ≈ **0,69**. Scarce/abundant rejimler de fiilen 0,41 ve 0,97. | Yüksek (yorumu değiştiriyor) | `disaster_env.py:217-224` |
| A4 | Tablo 6'nın 1:1 satırı iki farklı değerlendirme bankasının sayılarını karıştırıyor: maliyetler master bankasından (6798/7251), δ sweep bankasından (−0,34). Oysa metin "tüm satırlar sweep bankasında" diyor. | Yüksek (sayısal tutarsızlık) | Makale s.19 ↔ `cost_ratio_sweep.json` |
| A5 | "Sparsity 0,194, atıfın birkaç bölgede yoğunlaştığını gösterir" yorumu yanlış. 12 elemanlı rastgele U(0,1) vektörünün Gini'si ≈ 0,31; yani 0,19 rastgele gürültüden **daha dağınık**. | Yüksek | Makale s.18, s.20 |
| A6 | Müdahale maliyeti (%0,12) yalnızca t=0 adımında ve herkesi "mesafe" şemasına zorlayarak ölçülüyor. t=0'da yoksunluk süresi her yerde 0 olduğu için bu ölçüm açıklamanın işaret ettiği önceliği test etmiyor. Ayrıca 30 senaryolu ayrı bir banka kullanılıyor (ajan maliyeti 6828; master'da 6798). | Orta-Yüksek | `cell_explanation_extension.py:463-525` |
| A7 | Makale ajan ve kurallar için "aynı counterfactual yöntem" diyor. Kodda ise ajan için olasılık ağırlıklı `explain_expected`, kurallar için argmax-sabit `explain_cf_any` kullanılıyor. "Random baseline 0,012" da counterfactual değil, düz rastgele sayı vektörü. | Orta | `experiments.py:66-124`, Makale s.11, s.18 |
| A8 | Öğrenilmiş koordinasyon değerinin GA'sı [6,37; 6,64] **tohumlar üzerinden** bootstrap. Makale ise "paired scenario-bootstrap" diyor. | Orta | `paper_pipeline.py:152-160`, Makale s.17 |
| A9 | Tahsis haritası Φ, kurumun gürültülü gözlemini değil, **gerçek** talebi ve yoksunluğu kullanıyor. Bu, Dec-POMDP iddiasını zayıflatıyor. | Orta | `disaster_env.py:318-328` |
| A10 | "OOD: high demand" rejiminde arz da talep ile orantılı ölçekleniyor. Bu yüzden bu rejim kıtlığı artırmıyor, sadece dünyayı büyütüyor. | Orta | `disaster_env.py:160-166, 217-224` |
| A11 | `deletion_rank_score` kodu faithfulness ile birebir aynı (kopya). README bunu bir "deletion" testi gibi sunuyor. | Düşük (makalede yok) | `cell_explanation_extension.py:418-426` |
| A12 | Wilcoxon p = 8,15×10⁻¹² "testin döndürebileceği taban" diye anlatılıyor. Bu, normal yaklaşımın tabanı; kesin test tabanı 8,7×10⁻¹⁹. | Düşük | Makale s.15 |
| A13 | Şekil etiketlerinde yuvarlama ve çakışma sorunları var: 4,5→"4%", 2,8→"3%"; başlıkla üst üste binen etiketler. | Düşük | `make_figures.py:339, 355, 378` |
| A14 | "Data and Code Availability: upon reasonable request" deniyor, oysa bir yeniden üretilebilirlik paketi (bu repo) mevcut. | Düşük | Makale s.22 |

---

## 1. Tutarlılık denetimi: makale ↔ JSON

### 1.1 Uyuşan sayılar (✓)

| Makale | İddia | JSON değeri |
|--------|-------|-------------|
| Özet / Tablo 2 | Ajan 6798 ± 15, CVaR 7946 ± 27 | 6797,8 ± 15,1 (ddof=0); 7946,2 ± 26,6 |
| Tablo 2 | Kurallar 7556 / 7251 / 7588 / 9532 | 7555,6 / 7250,5 / 7587,9 / 9532,2 |
| Tablo 2 | Gini 0,094 / 0,089 / 0,090 / 0,091 / 0,091 | ✓ |
| Tablo 2 | Service 0,68 / 0,63 / 0,66 / 0,62 / 0,55 | ✓ |
| Tablo 2 | Fidelity 0,65 / 0,98 / 0,97 / — / 0,83 | 0,650 / 0,979 / 0,969 / NaN / 0,830 |
| Özet | %6,2 avantaj | 6,244 |
| Tablo 3 | p = 8,15×10⁻¹², δ = −0,63 / −0,42 / −0,64, GA'lar | `wilcoxon_table2_MASTER.json` ile birebir |
| §5.2 | 9586 → 6799, kuyruk %0,14 | 9585,5 → 6798,6; 0,137 % |
| Şekil 4 | %2,8 / 6,2 / 4,6; 285 / 453 / 291 | ✓ |
| Tablo 4 | OOD 9049/9652 %6,2; 9823/10285 %4,5; 11440/11855 %3,5 | ✓ |
| Tablo 5 | 7251/7556 %4,0 [3,77; 4,29]; 6798/7271 %6,5 [6,37; 6,64] | ✓ (GA yöntemi için A8'e bakın) |
| §5.7 | Stabilite 0,999, sparsity 0,194, müdahale %0,12, random floor 0,012 | ✓ |
| Tablo 6 | 2:1 ve 1:2 satırları | ✓ (4895/5192/%5,7/−0,43/0,67/0,59 ve 10892/11689/%6,8/−0,30/0,68/0,72) |

Heuristik sonuçlarını 9000–9059 bankasında **yeniden çalıştırdım**; dört kural da JSON'daki değerleri ondalığına kadar verdi.

### 1.2 Uyuşmayan veya yanıltıcı noktalar (✗)

- **Tablo 6, 1:1 satırı (A4).** `cost_ratio_sweep.json` ve `make_ratio_table()` çıktısı: **6905 / 7357 / %6,2 / −0,34 / 0,67 / 0,65**. Makalede ise 6798 / 7251 / %6,2 / −0,34 / **0,68** / 0,65 var. Maliyetler ve service master bankasından gelmiş, δ sweep bankasından. Satır, sweep değerleriyle düzeltilmeli. Alternatif olarak metin "1:1 satırı master bankasından alınmıştır" diye değiştirilebilir, ama o zaman δ −0,42 olmalı.
- **Özet ve §6'daki δ aralığı.** "Cliff's δ = −0,42 ile −0,64" doğru, ancak Tablo 6'daki δ'lar (−0,30 ile −0,43) "orta-büyük" sınıflamasının dışında kalıyor (−0,30 küçük). Metinde "edge statistically significant in all calibrations" doğru, ama effect size yorumu eklenmeli.
- **§5.7 "same counterfactual method".** Bkz. A7.
- **Tablo 5 GA tanımı.** Bkz. A8.
- **"Fidelity 0,65 ± 0,01".** Tohumlar arası std 0,015 (ddof=0) veya 0,016 (ddof=1). "± 0,02" yazmak daha doğru.
- **Bootstrap tekrar sayısı.** §4.8'de "2000-resample bootstrapping" yazıyor. Tablo 3 için doğru, ama koordinasyon GA'sı 10 000 (senaryo) ve 5 000 (tohum) tekrarla hesaplanmış.
- **Tablo 1'de eksik parametreler.** β (kapasite katsayısı, 1,3), transfer seviyesi sayısı (3), μ_d = 6 ve σ_d = 2 yok.

---

## 2. Tabloların ve şekillerin yeniden üretimi

```
python make_tables.py  master_results.json inceleme/tables
python make_figures.py master_results.json inceleme/figures
python -c "from exp_cost_ratio_sweep import make_ratio_table; make_ratio_table('cost_ratio_sweep.json','inceleme/tables/tab5_cost_ratio.tex')"
```

- **Tablolar 1–4.** Makaledeki Tablo 2–5 ile birebir aynı.
- **Maliyet oranı tablosu.** 1:1 satırı makaledekinden farklı çıkıyor (A4).
- **Şekiller 1–5.** Makaledeki Şekil 2–6 ile aynı. Aynı görsel kusurlar burada da var (A13):
  - Şekil 4(a)'da "6%" etiketi eksenin dışında.
  - Şekil 4(b)'de "453" başlığa biniyor.
  - Şekil 5'te "6%" etiketleri başlıkla çakışıyor, 4,5 ve 3,5 ikisi de "4%" görünüyor.
  - Öneri: `f"{a:.1f}%"` kullanmak ve sabit ofset yerine `ax.bar_label` / `ylim` ile göreli ofset vermek.
- **Docstring hatası.** `make_figures.py:321-325`'teki açıklama "proportional advantage RISES toward abundance" diyor, ama veride bu artmıyor; docstring eskimiş.

Not: `requirements.txt` yok ve README sürüm sabitlemiyor (numpy/scipy/torch). Yeniden üretilebilirlik paketi için sürümler sabitlenmeli.

---

## 3. Kod incelemesi

### A1 — Açıklama metrikleri politikayı ölçmüyor (kritik)

`explain_expected` / `explain_cf_any` iki adımda çalışıyor. Önce ajanın aksiyon dağılımını (deploy, priority) **sabit tutuyor**. Sonra ortamdaki `deprivation_time[j]`'yi artırıp **ortamın el yapımı tahsis haritası** Φ'nin (`_structured_to_allocation`) j'ye verdiği payın değişimini ölçüyor. Φ'de yoksunluğa bakan şemalar (1 ve 3) şu ağırlığı kullanıyor:

`w_j = (1+τ_j)(0,5+d_j)[/(1+dist)]`

Ground truth ise şu:

`m_j = u_j·w_max(1−e^{−gτ_j}) + c_u·u_j`

İkisi de aynı ortam durumu (τ_j, d_j) ile monoton artıyor. Bu yüzden yüksek Spearman korelasyonu **yapısal olarak** ortaya çıkıyor; ajanın katkısı yalnızca şemaları hangi oranda karıştırdığı.

Doğrulama (`kontroller/xai_checks.py`), aynı `explain_expected` ve aynı 25 fidelity senaryosuyla:

| Politika | Fidelity | Stabilite | Sparsity |
|----------|----------|-----------|----------|
| **Eğitilmemiş** ajan (rastgele başlatma) | **0,886** | **1,000** | 0,191 |
| Eğitilmiş ajan (makale) | 0,650 | 0,999 | 0,194 |
| Random politika (makale, Tablo 2) | 0,830 | – | – |
| Rastgele atıf vektörü ("floor") | 0,012 | – | – |

Sonuç şu: eğitilmiş ajanın fidelity'si, açıklamanın üretildiği mekanizmanın "boş" referansının **altında**. 0,012'lik random floor ise anlamlı bir karşılaştırma değil, çünkü atıf yöntemi zaten ortam durumundan türetiliyor. Stabilitenin 0,999 çıkması da aynı nedenden: gözlem gürültüsü yalnızca aksiyon olasılıklarını etkiliyor; atıf, gürültüsüz gerçek ortam durumundan hesaplanıyor.

Makalede 0,65 < 0,98 farkı "rule-based kurallar totolojik olarak yüksek" diye açıklanıyor. Aynı totoloji ajan için de geçerli. RQ3 iddiaları ("validated explanations") bu haliyle hakem tarafından kolayca çürütülebilir.

**Öneri:**

- (i) Baseline olarak "eğitilmemiş/uniform politika + aynı açıklama yöntemi" raporlanmalı.
- (ii) Açıklama ağın kendisinden türetilmeli. Örneğin gözlemdeki yoksunluk özniteliğini bozup aksiyon *olasılıklarındaki* değişimi ölçmek, ya da Integrated Gradients/SHAP ile kıyaslamak.
- (iii) Bir silme (deletion/insertion) testi yeniden simülasyonla gerçekten yapılmalı.

### A2 — Eğitim aynı 16 senaryoda yapılıyor (kritik)

`_collect_sequential` her çağrıda `DisasterAllocationEnv(self.env_cfg)` kuruyor. RNG `default_rng(cfg.seed)` ile, yani `default_env()` için her zaman 0 ile başlatılıyor. Ardından `env.reset()` tohum almadan çağrılıyor. Gözlem gürültüsü dahil RNG tüketimi aksiyondan bağımsız olduğu için:

- Her güncellemede **aynı 16 talep senaryosu** üretiliyor.
- 10 eğitim tohumunun hepsi **aynı 16 senaryoyu** görüyor. Tohumlar yalnızca torch örneklemesinde farklılaşıyor.

Doğrulama (`kontroller/checks.py`): güncelleme 1 ile 2 arasında ve tohum 0 ile 7 arasında talep gözlemleri birebir aynı (`True`, `True`).

Etkileri:

- Makalenin Algoritma 1'i ("her işçiye deterministik tohum", taze bölümler) ile çelişiyor.
- Tohumlar arası std'nin çok küçük (±15) olmasının olası nedeni bu.
- master JSON'daki "learned-OFF ablation is seed-degenerate" notu muhtemelen bu sorunun belirtisi.

Paralel yol (`n_workers>1`, `_worker_collect`) doğru tohumlama yapıyor; makale sonuçları `n_workers=1` ile üretildiği için sorun bunlara yansıyor. Düzeltilmiş varyantın sonucu için Bölüm 4'e bakın.

**Düzeltme önerisi:** Eğitim ortamını ajan başına bir kez kurmak ve RNG'yi ajan tohumundan türetmek.

```python
# agent_mappo.py, _collect_sequential
if not hasattr(self, "_train_env"):
    self._train_env = DisasterAllocationEnv(self.env_cfg)
    self._train_env.rng = np.random.default_rng(1_000_003 * self.acfg.seed + 17)
env = self._train_env
```

### A3 — κ tanımı patlamaları dışarıda bırakıyor (yüksek)

`_calibrate_supply` beklenen talebi `demand_base_mean · N · H` olarak hesaplıyor. Ama gerçek beklenen talep, patlamalar nedeniyle `μ_d(1 + p_b(m_b−1)) = 6 · 1,45 = 8,7`. Ölçülen arz/talep oranları (30 senaryo):

| Rejim | Nominal κ | Fiili arz / gerçekleşen talep | Ajanın service oranı |
|-------|-----------|-------------------------------|----------------------|
| Scarce | 0,6 | **0,415** | 0,41 |
| Moderate (ana) | 1,0 | **0,692** | 0,68 |
| Abundant | 1,4 | **0,969** | 0,80 |

Makaledeki şu denklem bu haliyle yanlış: `Σ I + Σ R = κ·E[Σ d]` (s.8). "κ ≈ 1 orta kıtlık", "κ > 1 bolluk" sınıflaması da fiilen geçerli değil: ana rejim belirgin biçimde kıt, "abundant" ise ancak dengeye yakın. Ya denklem `μ_d` yerine `E[d]` ile yeniden yazılmalı (bu yeniden eğitim gerektirir), ya da makalede κ "patlamasız temel talebe göre" diye açıkça tanımlanıp rejim adları düzeltilmeli.

### A4–A8: Bölüm 1'e ve özet tablosuna bakın

A6 hakkında ek bilgi: kodda müdahale yalnızca `first` adımında (t=0) uygulanıyor ve şemayı 2'ye ("mesafe") zorluyor. "En kritik bölgeyi bastırıp en az kritik bölgeye aktarma" senaryosu kodun docstring'inde tarif ediliyor ama uygulanmıyor. Makaledeki şu tanım kodla uyuşmuyor: "overriding the prioritization the explanation points to".

### A9 — Gizli tam gözlemlenebilirlik (orta)

`_structured_to_allocation`, `self.demand` ve `self.deprivation_time` (gerçek durum) ile çalışıyor. Ajan yalnızca (deploy, şema) seçiyor; dağıtım gerçek talebe göre yapılıyor. Kurallar da aynı haritayı kullandığı için karşılaştırma adil. Ancak "her kurum yalnızca kendi gürültülü gözlemiyle karar verir" ifadesi pratikte tahsisin yalnızca küçük bir kısmı için geçerli. Bu durum Varsayımlar bölümünde açıkça yazılmalı.

### A10 — "Higher demand" OOD (orta)

`EnvConfig.resolved()` kaydırmayı `demand_base_mean`'e katlıyor; ardından `_calibrate_supply` arzı yeni ortalamaya göre ölçekliyor. Yani 6→8 talep artışında arz da %33 artıyor. Makaledeki "under higher demand the advantage stays..." cümlesi "arz da orantılı ölçeklendiğinde" diye düzeltilmeli, ya da arz sabit tutularak test tekrarlanmalı.

### Diğer küçük kod notları

- **İstatistiksel tutarsızlık.** `cliffs_delta` eşleştirilmemiş bir etki büyüklüğü, ama tasarım eşleştirilmiş. Tüm 60 farkın aynı yönde olduğu bir durumda δ = −0,42 okuru şaşırtabilir. Eşleştirilmiş bir etki büyüklüğü (örn. matched-pairs rank-biserial = 1,0, ya da farkların ortalaması/std'si) eklenmeli.
- **Ajan maliyetinin tohumlar üzerinden ortalanması.** Wilcoxon testinde ajanın maliyeti önce 10 tohumun ortalaması alınarak senaryo başına tek değere indiriliyor. Bu, tohum değişkenliğini gizliyor; bu durum belirtilmeli.
- **Bitiş cezası.** Son periyodun ikmali stok kalıntısı olarak cezalandırılıyor (`disaster_env.py:423-432`). Bu, tüm politikalara eklenen sabit bir maliyet; sonuçları etkilemiyor ama terminal cezayı şişiriyor.
- **Eski docstring'ler.** "Target journal: Omega", "Superlinear (exponential) deprivation", "quantile critic", "sample-CVaR re-weighting" gibi ifadeler artık geçerli değil (`disaster_env.py:4, 30`; `agent_mappo.py:219-230, 289-292, 342-346`). `disaster_env.py:443-448`'deki ground-truth yorumu da eski üstel formülü anlatıyor. Hakem kodu okursa kafa karıştırır.
- **Eksik `.gitignore`.** `__pycache__/` için bir `.gitignore` yok.
- **Eksik `requirements.txt`.** Bkz. Bölüm 2.

---

## 4. Doğrulama deneyleri (yeniden eğitim)

Kurulum: `default_env()`, 2500 güncelleme, 16 bölüm/güncelleme, `n_workers=1`. Değerlendirme 9000–9059 bankasında yapıldı.

| Koşu | Ort. maliyet | CVaR₉₀ | Service | Fidelity | Makaledeki karşılığı |
|------|--------------|--------|---------|----------|----------------------|
| Tohum 0, makaledeki kod | 6774,5 | 7906,1 | 0,681 | 0,656 | 6813,9 / 7950,6 / 0,677 / 0,623 |
| Tohum 1, makaledeki kod | 6819,4 | 7982,7 | 0,677 | 0,638 | 6804,5 / 7972,2 / 0,679 / 0,683 |
| Tohum 0, **taze senaryolarla** eğitim (A2 düzeltmesi) | **7048,5** | 8092,4 | 0,675 | 0,580 | – |
| En iyi kural (balancing transfer) | 7250,5 | 8385,3 | 0,659 | 0,969 | 7251 |

**Tekrar üretilebilirlik.** Sonuçlar bit düzeyinde aynı değil (fark ±40). Muhtemel neden farklı torch sürümü veya platform. Yine de master'daki tohum aralığının (6772–6824) içinde kalıyorlar; ana sonuç istatistiksel olarak tekrar üretiliyor. Makaleye kullanılan torch/numpy sürümleri yazılmalı.

**A2'nin etkisi (tek tohum, ihtiyatlı okunmalı).** Eğitim her güncellemede yeni senaryolarla yapıldığında ajan maliyeti 6775'ten **7049**'a çıkıyor. En iyi kurala göre avantaj **%6,2'den yaklaşık %2,8'e** düşüyor; fidelity de 0,58'e iniyor. Ajan kurallardan hâlâ iyi, ama ana avantajın bir kısmı sabit 16 eğitim senaryosundan kaynaklanıyor olabilir. 10 tohumla ve düzeltilmiş kodla yeniden koşmak (2500 güncelleme, tohum başına yaklaşık 25 dakika) makalenin ana sayılarını güncellemek için şart.

**Ajan ne öğreniyor?** 9000–9059 bankasında (deploy, şema) seçim sıklıkları:

- **Tohum 0:** (4,2) %49, (3,3) %28, (4,3) %15, (3,2) %6, diğer %1.
- **Tohum 1:** (4,2) %65, (4,3) %30, (1,3) %4, diğer %1.

Ajan çoğunlukla tam dağıtım yapıyor ve zamanın yaklaşık yarısından fazlasında **yoksunluğu hiç okumayan "mesafe" şemasını (2)** seçiyor. Saf yoksunluk şemasını (1) hiç kullanmıyor. Bu iki sonuç doğuruyor:

1. Ajanın açıklaması, büyük ölçüde "mesafe" ve "dengeli" şemalarının hangi oranda karıştırıldığını yansıtıyor (bkz. A1).
2. Öğrenilen politika yorumlanabilir, basit bir kurala yakın: "her şeyi dağıt, çoğunlukla yakına". Bu kuralın kendisi bir baseline olarak denenmeli. Örneğin "deploy=4, şema=2/3 karışımı" sabit kuralı, ajanın avantajının ne kadarının basit bir kuraldan geldiğini gösterir.

---

## 5. Makale için öncelikli düzeltme listesi

1. **A1.** Eğitilmemiş/uniform politika baseline'ını ekleyin ve RQ3 iddialarını yeniden çerçeveleyin, ya da açıklama yöntemini ağın kendi çıktısından türetin.
2. **A2.** Eğitim senaryosu hatasını düzeltip ana sonuçları yeniden üretin. En azından Algoritma 1'deki tarifi, kodun gerçekte yaptığıyla uyumlu hale getirin.
3. **A3.** κ tanımını ve rejim adlarını düzeltin.
4. **A4.** Tablo 6'nın 1:1 satırını sweep bankası değerleriyle yazın.
5. **A5–A8.** Sparsity yorumunu, müdahale maliyeti tanımını, "aynı counterfactual yöntem" ifadesini ve Tablo 5 GA tanımını düzeltin.
6. **A9–A14.** Varsayımlar bölümünü, OOD açıklamasını, şekil etiketlerini ve veri/kod erişilebilirlik beyanını güncelleyin.
