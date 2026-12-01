# ANOR-D-26-02352: Düzeltilmiş kodla yeniden çalıştırma ve makaleyle karşılaştırma

Bu rapor bu oturumda yapılan her şeyi tek yerde topluyor:

- makalenin ve deneylerin başlangıç durumu;
- bulduğumuz sorunlar;
- koddaki hatayı nasıl düzelttiğimiz;
- hangi deneyleri yeniden koşturduğumuz;
- eski ve yeni sonuçların karşılaştırması;
- makalede nelerin değişmesi gerektiği.

Ayrıntılı kod incelemesi ayrı dosyada: `inceleme/INCELEME_RAPORU.md` (bulgular A1–A14). Bu rapordaki "A" numaraları o dosyaya atıftır.

**Bir cümlelik özet:** Eğitim kodundaki bir hata yüzünden ajanlar hep aynı 16 senaryoda eğitilmişti. Hatayı düzeltip 10 tohumla her şeyi yeniden koşturduk. Ajan hâlâ tüm kurallardan istatistiksel olarak anlamlı biçimde daha iyi. Ancak en iyi kurala karşı avantaj **%6,2'den %3,6'ya** düşüyor. Öğrenilmiş koordinasyon değeri **%6,5'ten %4,1'e** iniyor. Kıtlık spektrumundaki örüntü de **tersine dönüyor**: avantaj artık bolluğa doğru monoton artıyor. Açıklama (XAI) metriklerine dair kritik sorun (A1) bu düzeltmeden bağımsız ve hâlâ geçerli.

---

## 1. Başlangıç durumu: makalede ve repoda ne vardı?

**Makale.** "A Decentralized Multi-Agent Reinforcement Learning Framework with Validated Counterfactual Explanations for Humanitarian Resource Allocation" (Annals of OR, ANOR-D-26-02352).

- **Ortam.** 3 kurum, 12 bölge, 12 periyot (Dec-POMDP).
- **Aksiyon.** Her kurum bir dağıtım seviyesi (5) ve bir öncelik şeması (4: ihtiyaç / yoksunluk / mesafe / dengeli) seçiyor, ayrıca kurumlar arası transfer kararı veriyor.
- **Maliyet.** Doygunlaşan yoksunluk maliyeti, karşılanmayan talep cezası ve dönem sonu stok cezası.
- **Yöntem.** Ortak aktör ve merkezi kritik ile MAPPO (CTDE). 10 tohum, 2500 güncelleme, güncelleme başına 16 bölüm.
- **Değerlendirme.**
  - 60 senaryoluk değerlendirme bankası (9000–9059) ve 25 senaryoluk açıklama bankası (9100–9124).
  - Rakipler: üç kural tabanlı politika (deprivation priority, balancing transfer, greedy proportional) ve rastgele politika.
- **Açıklama.** Counterfactual: bir bölgenin yoksunluk süresi artırılıyor ve tahsisteki değişim ölçülüyor. Fidelity, stabilite, sparsity ve müdahale maliyeti raporlanıyor.

**Makalenin ana iddiaları (eski sayılar):**

| İddia | Makaledeki değer |
|-------|------------------|
| Ajan maliyeti / en iyi kural (balancing transfer) | 6798 ± 15 / 7251 → **%6,2 avantaj** |
| Wilcoxon (üç kurala karşı) | p = 8,15×10⁻¹² (hepsi taban değerde), δ = −0,42 ile −0,64 |
| Öğrenilmiş koordinasyon değeri (transfer açık/kapalı) | **%6,5** [6,37; 6,64] |
| Mekanizma koordinasyon değeri (kural, transfer açık/kapalı) | %4,0 [3,77; 4,29] |
| OOD (yüksek talep / daha çok patlama / şiddetli patlama) | %6,2 / %4,5 / %3,5 |
| Kıtlık spektrumu (kıt / orta / bol) | %2,8 / %6,2 / %4,6 (mutlak 285 / 453 / 291) |
| Fidelity / stabilite / sparsity | 0,65 ± 0,01 / 0,999 / 0,194; rastgele taban 0,012 |
| Müdahale maliyeti | %0,12 |
| Maliyet oranı duyarlılığı (2:1 / 1:1 / 1:2) | %5,7 / %6,2 / %6,8 |
| Yakınsama | 9586 → 6799; kuyruk iyileşmesi %0,14 |

**Repo.**

- Kod: `disaster_env.py`, `agent_mappo.py`, `experiments.py`, `paper_pipeline.py`, `exp_cost_ratio_sweep.py`, `cell_explanation_extension.py`, `make_tables.py`, `make_figures.py`.
- Hazır sonuçlar: `master_results.json`, `wilcoxon_table2_MASTER.json`, `cost_ratio_sweep.json`, `explanation_extension.json`.

## 2. Ne kontrol ettik, hangi tutarsızlıkları bulduk?

Ayrıntılar `INCELEME_RAPORU.md`'de. Kısaca:

1. **Makale ↔ JSON tutarlılığı.** Makaledeki sayıların neredeyse tamamı JSON'larla birebir tuttu. Kural politikalarını yeniden koşturduk; değerler ondalığına kadar aynı çıktı.
   - **Tutarsızlık (A4):** Tablo 6'nın 1:1 satırı iki ayrı bankayı karıştırıyor. Maliyetler master bankasından, δ ise sweep bankasından alınmış.
2. **Tablo ve şekil üretimi.** Orijinal betiklerle makaledeki Tablo 2–6 ve Şekil 2–6 yeniden üretildi (`inceleme/tables`, `inceleme/figures`). Şekillerde yuvarlama ve etiket çakışması sorunları var (A13).
3. **Kod incelemesi.** 14 bulgu çıktı. En önemlileri:
   - **A1 (kritik).** Açıklama metrikleri öğrenilen politikayı değil, ortamın sabit tahsis haritasını ölçüyor. **Eğitilmemiş** bir ajan bile fidelity 0,886, stabilite 1,000 alıyor.
   - **A2 (kritik).** Eğitim tek bir sabit 16 senaryoluk küme üzerinde yapılıyor (aşağıda ayrıntı var).
   - **A3.** κ patlamaları hesaba katmıyor. "Orta kıtlık" (κ = 1) fiilen arz/talep ≈ 0,69.
   - **A5.** Sparsity yorumu yanlış.
   - **A6.** Müdahale yalnızca t = 0'da uygulanıyor.
   - **A7.** "Aynı counterfactual yöntem" ifadesi yanlış.
   - **A8.** Koordinasyon güven aralığı (GA) senaryolar değil, tohumlar üzerinden.

## 3. Hata, neden önemli ve koddaki değişiklik

**Hata (A2).** `n_workers = 1` olduğunda `agent_mappo.py` içindeki `_collect_sequential` her güncellemede ortamı yeniden kuruyordu. Ortam RNG'si her seferinde `default_rng(cfg.seed = 0)` ile başlatılıyordu. Talep ve gözlem gürültüsü aksiyondan bağımsız RNG tükettiği için iki sonuç doğuyordu:

- 2500 güncellemenin **hepsi aynı 16 senaryoyu** görüyordu;
- 10 tohumun **hepsi aynı 16 senaryoyu** görüyordu.

Tohumlar yalnızca ağ başlatma ve aksiyon örneklemesinde farklılaşıyordu.

**Neden önemli?**

- Makalenin Algoritma 1'i her bölümün taze senaryo olduğunu söylüyor.
- Ajan aslında 16 senaryoya aşırı uyum sağlayabiliyordu. Bu, yakınsamanın "kusursuz" görünmesini ve tohumlar arası std'nin çok küçük çıkmasını (±15) açıklıyor.
- master JSON'daki "learned-OFF ablation is seed-degenerate" notu da bunun belirtisiydi.

**Değişiklik** (`agent_mappo.py`, sadece eğitim veri akışı):

```python
# AgentConfig'e yeni alan
train_env_seed: Optional[int] = None

# _collect_sequential başı: ortam ajan başına bir kez kuruluyor, RNG ajan tohumundan
if getattr(self, "_train_env", None) is None:
    self._train_env = DisasterAllocationEnv(self.env_cfg)
    s = self.acfg.seed if self.acfg.train_env_seed is None else self.acfg.train_env_seed
    self._train_env.rng = np.random.default_rng([int(s), 20_260_001])
env = self._train_env
```

- Her güncelleme yeni senaryolar görüyor, her tohum farklı bir senaryo akışı görüyor.
- `experiments.py` içindeki transfer-kapalı (OFF) kolu `train_env_seed = sd` ile eğitiliyor. Böylece aynı tohumun ON ve OFF ajanları **birebir aynı senaryo akışını** görüyor (eşleştirilmiş ablasyon).
- Doğrulama: güncelleme 1 ≠ güncelleme 2, tohum 0 ≠ tohum 7, ve aynı tohumda ON/OFF akışları aynı.

Ortam, ödül, ağ mimarisi, hiperparametreler ve değerlendirme kodu **değişmedi**. Değerlendirme bankaları da aynı. Yani fark yalnızca ajanların eğitildiği veri.

## 4. Hangi deneyleri yeniden koşturduk ve neden?

Eğitilmiş ajana dayanan **her** sonuç değişebileceği için hepsini yeniden ürettik. Toplam **40 eğitim** yapıldı, her biri 2500 güncelleme ve 16 bölüm/güncelleme ile, tohum başına yaklaşık 22–28 dakika sürdü:

| Grup | Ayar | Tohum | Kullanıldığı yer |
|------|------|-------|------------------|
| Ana ajanlar | transfer açık, oran 1:1 | 0–9 | Tablo 2, 3, 4, yakınsama, açıklama paneli |
| Ablasyon | transfer kapalı, oran 1:1 | 0–9 | Tablo 5 (öğrenilmiş koordinasyon değeri) |
| Oran 2:1 | lojistik baskın (r = 0,5) | 0–9 | Tablo 6 |
| Oran 1:2 | yoksunluk baskın (r = 2,0) | 0–9 | Tablo 6 |

Değerlendirme orijinal kodla yapıldı (`rerun_fixed/build_results.py`, orijinal `experiments.py` ve diğer fonksiyonları çağırıyor). Yalnızca iki ek yapıldı:

1. **Tablo 5 için eşleştirilmiş senaryo-bootstrap GA.** Makale metni bunu tarif ediyor (A8), ama orijinal kod tohumlar üzerinden bootstrap yapıyordu. İkisini de raporluyoruz.
2. **Eğitilmemiş ajan referansı.** Açıklama paneline, aynı açıklama yöntemiyle eğitilmemiş bir ajanın skorlarını ekledik (A1).

Kural politikalarının sonuçları değişmedi, çünkü eğitim içermiyorlar.

**Kesinti notu.** Koşu sırasında konteyner bir kez yeniden başladı. 36 ajan diske yazılmış ve push edilmişti. Eksik 4 eğitim (r = 2,0, tohum 6–9) aynı kodla tamamlandı; sonuçları etkilemiyor.

Dosyalar:

- Ajan ağırlıkları: `rerun_fixed/agents/*.pkl`.
- Bölüm çıktıları: `rerun_fixed/out/*.json`.
- Birleştirilmiş sonuçlar: `rerun_fixed/master_results_fixed.json`, `wilcoxon_table2_FIXED.json`, `cost_ratio_sweep_fixed.json`, `explanation_extension_fixed.json`.
- Yeni tablolar ve şekiller: `inceleme/sonuc_tables/`, `inceleme/sonuc_figures/`.

## 5. Eski ve yeni sonuçlar

### 5.1 Tablo 2: ana performans (bank 9000–9059, 10 tohum)

| Yöntem | Maliyet (eski) | Maliyet (yeni) | CVaR₉₀ (eski → yeni) | Gini (eski → yeni) | Service (eski → yeni) | Fidelity (eski → yeni) |
|--------|----------------|----------------|----------------------|--------------------|-----------------------|------------------------|
| **Koordineli MARL** | 6798 ± 15 | **6993 ± 77** | 7946 → **8066** | 0,094 → 0,095 | 0,68 → 0,68 | 0,65 → **0,69** |
| Deprivation priority | 7556 | 7556 | 8747 | 0,089 | 0,63 | 0,98 |
| Balancing transfer | 7251 | 7251 | 8385 | 0,090 | 0,66 | 0,97 |
| Greedy proportional | 7588 | 7588 | 8775 | 0,091 | 0,62 | – |
| Rastgele | 9532 | 9532 | 11384 | 0,091 | 0,55 | 0,83 |

- Tohum bazında maliyetler: eski 6772–6824, **yeni 6866–7125**. Tohumlar arası yayılım yaklaşık 5 kat büyüdü; bu, A2'nin beklenen sonucu.
- **En iyi kurala avantaj: %6,2 → %3,6** (258 birim).
- Tek tohumla yapılan ön deneyde (taze senaryolarla) %2,8 bulmuştuk. 10 tohum ortalaması biraz daha yüksek çıktı.
- Ajan CVaR'da da en iyi kuraldan 319 birim daha iyi.

### 5.2 Tablo 3: istatistiksel testler (eşleştirilmiş tek yönlü Wilcoxon, 60 senaryo)

| Karşılaştırma | p (eski) | p (yeni) | Cliff's δ (eski → yeni) | %95 GA avantaj (eski → yeni) | Ajanın daha iyi olduğu senaryo sayısı (yeni) |
|---------------|----------|----------|-------------------------|------------------------------|---------------------------------------------|
| vs deprivation priority | 8,15×10⁻¹² | 8,15×10⁻¹² | −0,63 → **−0,51** | [730; 787] → [520; 606] | 60/60 |
| vs balancing transfer | 8,15×10⁻¹² | **4,64×10⁻¹¹** | −0,42 → **−0,25** | [421; 484] → [217; 300] | **56/60** |
| vs greedy proportional | 8,15×10⁻¹² | 8,15×10⁻¹² | −0,64 → **−0,54** | [762; 820] → [553; 638] | 60/60 |

- Bütün farklar hâlâ çok anlamlı.
- Balancing transfer'e karşı p artık taban değerde değil: 4 senaryoda kural daha iyi.
- Cliff's δ = −0,25 Romano eşiklerine göre **küçük** etki. Makaledeki "orta-büyük etki" ifadesi bu karşılaştırma için artık geçerli değil.
- δ eşleştirilmemiş bir ölçüt. Eşleştirilmiş bakışta ajan 56/60 senaryoda daha iyi.

### 5.3 Şekil 3: yakınsama

| | Eski | Yeni |
|---|------|------|
| Başlangıç → bitiş eğitim maliyeti | 9586 → 6799 | 9473 → 6923 |
| Kuyruk iyileşmesi (son bölüm) | %0,14 | **%4,4** |
| "Converged" (eşik < %5) | Evet | Evet (sınırda) |

- Eski eğri neredeyse düzdü, çünkü ajan aynı 16 senaryoyu ezberliyordu.
- Yeni eğri hâlâ hafifçe iniyor: kuyrukta 111 birim iyileşme var. 2500 güncelleme yeterli ama sınırda.
- Daha uzun eğitim (örn. 4000 güncelleme) avantajı biraz artırabilir. Bunu test etmedik.
- Yeni eğitim maliyeti (taze senaryolar) değerlendirme maliyetiyle uyumlu (6923 ↔ 6993). Eskiden eğitimdeki 6799 ile değerlendirmedeki 6798 ancak sabit kümenin tesadüfen temsilî olmasıyla örtüşüyordu.

### 5.4 Tablo 4 / Şekil 4–5: genelleme ve kıtlık

| Rejim | Ajan (eski → yeni) | En iyi kural | Avantaj (eski → yeni) |
|-------|--------------------|--------------|-----------------------|
| Dağılım içi | 6798 → 6993 | 7251 | %6,2 → **%3,6** |
| OOD: yüksek talep | 9049 → 9297 | 9652 | %6,2 → **%3,7** |
| OOD: daha çok patlama | 9823 → 9890 | 10285 | %4,5 → **%3,8** |
| OOD: şiddetli patlama | 11440 → 11457 | 11855 | %3,5 → **%3,4** |
| Stres: aşırı kıtlık | 11885 → 11963 | 12197 | %2,6 → **%1,9** |
| Stres: aşırı patlama | 11469 → 11486 | 11911 | %3,7 → **%3,6** |
| **Kıt** (κ = 0,6) | 10072 → 10206 | 10357 | %2,8 → **%1,5** (mutlak 285 → 151) |
| **Orta** (κ = 1,0) | 6798 → 6993 | 7251 | %6,2 → **%3,6** (453 → 258) |
| **Bol** (κ = 1,4) | 6020 → **5770** | 6311 | %4,6 → **%8,6** (291 → **541**) |

İki önemli değişiklik var.

1. **OOD sonuçları düzleşti.** Eskiden "dağılım içinde %6,2, OOD'da %3,5'e kadar düşüyor" deseni vardı. Bu desen sabit eğitim kümesine aşırı uyumun izi olabilir. Yeni ajan bütün OOD rejimlerinde dağılım içiyle aynı düzeyde kalıyor (%3,4–3,8). Bu, makale için **olumlu** bir sonuç: genelleme iddiası daha güçlü. Ama mutlak avantaj daha küçük.
2. **Kıtlık deseni tersine döndü.**
   - Eskiden avantaj ortada zirve yapıyordu (ters-U, %2,8 / %6,2 / %4,6). Makalenin anlatısı da buna dayanıyordu: "koordinasyon orta kıtlıkta en değerli".
   - Yeni sonuçta hem oransal hem mutlak avantaj **bolluğa doğru monoton artıyor**: %1,5 / %3,6 / %8,6 ve 151 / 258 / 541.
   - Bol rejimde ajanın service oranı 0,80'den 0,85'e çıktı.
   - Bu sonuç eski kodun `make_figures.py` docstring'iyle ("proportional advantage RISES toward abundance") tesadüfen uyumlu.
   - Makaledeki "ters-U / orta kıtlıkta tepe" anlatısı **yeniden yazılmalı**.
   - Ayrıca A3 hâlâ geçerli: "bol" rejim fiilen arz/talep ≈ 0,97, yani dengeye yakın.

### 5.5 Tablo 5: koordinasyon değeri

| | Eski | Yeni |
|---|------|------|
| Mekanizma (kural, transfer açık/kapalı) | 7251 / 7556 → %4,0 [3,77; 4,29] | aynı (kural) |
| Öğrenilmiş: transfer açık | 6798 | 6993 |
| Öğrenilmiş: transfer kapalı | 7271 (tohumlar 7264–7298) | 7294 (tohumlar 7284–7315) |
| **Öğrenilmiş koordinasyon değeri** | **%6,5** [6,37; 6,64] (tohum-bootstrap) | **%4,1** |
| GA, tohumlar üzerinden (orijinal yöntem) | [6,37; 6,64] | [3,51; 4,74] |
| GA, eşleştirilmiş senaryo-bootstrap (makalenin tarif ettiği) | — | [3,65; 4,58] |

- Öğrenilmiş koordinasyon değeri **%4,1**'e düştü ve artık mekanizma değeriyle (%4,0) neredeyse aynı.
- Yani ajan transferden, basit dengeleme kuralının elde ettiğinden fazlasını **çıkarmıyor**. Makaledeki "öğrenilmiş politika koordinasyondan kuralın ötesinde değer çıkarıyor" yorumu desteklenmiyor. Doğru yorum: "öğrenme, transfer mekanizmasının değerini korur".
- Transfer kapalı ajan (7294) en iyi transfersiz kuraldan (7556) %3,5 daha iyi. Ajanın kazancının bir kısmı transferden değil, dağıtım ve şema seçiminden geliyor.
- OFF ajanları hâlâ tohumlar arasında dar bir aralıkta (std ≈ 9). Bu "seed-degenerate" değil; ON/OFF akışları artık eşleştirilmiş ve ablasyon geçerli.

### 5.6 Tablo 6: maliyet oranı duyarlılığı (sweep bankası 1000–1059)

| Oran | Ajan (eski → yeni) | En iyi kural | Avantaj (eski → yeni) | δ (eski → yeni) | Service | Fidelity (eski → yeni) |
|------|--------------------|--------------|-----------------------|-----------------|---------|------------------------|
| 2:1 (lojistik) | 4895 → 4978 | 5192 | %5,7 → **%4,1** | −0,43 → −0,34 | 0,67 | 0,59 → 0,59 |
| 1:1 (ana) | 6905* → 7096 | 7357 | %6,2 → **%3,5** | −0,34 → −0,22 | 0,67 | 0,65 → 0,66 |
| 1:2 (yoksunluk) | 10892 → 11246 | 11689 | %6,8 → **%3,8** | −0,30 → −0,19 | 0,67 | 0,72 → 0,69 |

\* Makaledeki 1:1 satırı 6798 / 7251 yazıyordu, oysa sweep dosyasında 6905 / 7357 var (A4). Yeni tabloda tüm satırlar tutarlı biçimde sweep bankasından.

- Ajan her üç oranda da anlamlı biçimde daha iyi (p ≤ 8,3×10⁻¹¹).
- Eski "avantaj yoksunluk ağırlığı arttıkça büyüyor" (%5,7 → %6,8) deseni **kayboldu**. Yeni değerler %3,5–4,1 arasında, belirgin bir eğilim yok.
- δ değerleri artık küçük-orta aralıkta (−0,19 ile −0,34).

### 5.7 Açıklama paneli (§5.7, Şekil 6)

| Metrik | Eski ajan | Yeni ajan | **Eğitilmemiş ajan (aynı yöntem)** |
|--------|-----------|-----------|------------------------------------|
| Fidelity | 0,650 ± 0,015 | **0,686 ± 0,065** | **0,886** |
| Stabilite | 0,9989 | 0,9997 | 0,9999 |
| Sparsity (Gini) | 0,194 | 0,191 | 0,191 |
| Rastgele atıf tabanı | 0,012 | 0,012 | — |
| Müdahale maliyeti | %0,12 (ajan 6828) | **%0,06** (ajan 7024) | — |

- Yeni ajanların fidelity'si biraz arttı ama tohumlar arasında çok değişken (0,59–0,77).
- **A1 tamamen geçerli.** Rastgele başlatılmış, hiç eğitilmemiş bir ajan aynı açıklama yöntemiyle 0,886 fidelity ve 0,9999 stabilite alıyor. Bu, eğitilmiş ajandan **daha yüksek**. Dolayısıyla bu metrikler politikanın açıklanabilirliğini değil, ortamın tahsis haritası Φ'nin yapısını ölçüyor. Tablodaki 0,012 rastgele taban anlamlı bir karşılaştırma değil.
- Sparsity 0,19, 12 elemanlı rastgele bir vektörün Gini'sinden (≈ 0,31) daha düşük. Yani "atıf birkaç bölgede yoğunlaşıyor" yorumu yanlış (A5).
- Müdahale maliyeti daha da küçüldü (%0,06). A6 nedeniyle (yalnızca t = 0, sabit şema) bu ölçüm açıklamayı test etmiyor.

## 6. Makaleye etkisi

### 6.1 Ayakta kalan iddialar

- **Ajan tüm kural tabanlı politikalardan daha iyi.** Bu, 60 senaryonun 56–60'ında, Wilcoxon p ≤ 5×10⁻¹¹ ile geçerli; tüm OOD, stres ve maliyet oranı rejimlerinde de geçerli.
- **Genelleme.** OOD'da avantaj korunuyor; hatta eskisinden daha istikrarlı (%3,4–3,8).
- **Koordinasyon (transfer) değeri.** Mekanizma değeri %4,0, öğrenilmiş değer %4,1 ve GA sıfırdan uzak.
- **Eşitlik ve kuyruk riski.** Gini kurallara yakın, CVaR₉₀ en iyi kuraldan 319 birim düşük.

### 6.2 Değişmesi gereken sayılar ve ifadeler

| Yer | Eski metin/sayı | Yeni metin/sayı |
|-----|-----------------|-----------------|
| Özet, §1, §6 | "%6,2 lower social cost than the strongest heuristic" | **%3,6** (6993 vs 7251) |
| Özet, Tablo 3 | Cliff's δ −0,42 ile −0,64 | **−0,25 ile −0,54**; balancing transfer'e karşı etki *küçük*. Ek olarak "56/60 senaryoda daha iyi" yazılmalı |
| Tablo 3 | p = 8,15×10⁻¹² (üç karşılaştırma) | deprivation / greedy: 8,15×10⁻¹²; **balancing: 4,6×10⁻¹¹**. "Taban" ifadesi düzeltilmeli (A12) |
| Tablo 2 | 6798 ± 15; CVaR 7946 ± 27; fidelity 0,65 | **6993 ± 77**; CVaR **8066 ± 72**; fidelity **0,69 ± 0,06** |
| §5.2 / Şekil 3 | 9586 → 6799, kuyruk %0,14 | **9473 → 6923, kuyruk %4,4** |
| Tablo 4 | %6,2 / %4,5 / %3,5 | **%3,7 / %3,8 / %3,4**. Anlatı "OOD'da avantaj azalıyor" yerine "avantaj korunuyor" olmalı |
| Şekil 4 ve §5.4 anlatısı | Ters-U: orta kıtlıkta tepe (%2,8 / %6,2 / %4,6; 285 / 453 / 291) | **Monoton artış: %1,5 / %3,6 / %8,6; 151 / 258 / 541**. "Koordinasyon orta kıtlıkta en değerli" iddiası **kaldırılmalı/yeniden yazılmalı** |
| Tablo 5 | Öğrenilmiş %6,5 [6,37; 6,64] | **%4,1 [3,65; 4,58]** (eşleştirilmiş senaryo-bootstrap). "Öğrenme koordinasyondan kuralın ötesinde değer çıkarıyor" yorumu kaldırılmalı |
| Tablo 6 | %5,7 / %6,2 / %6,8; 1:1 satırı karışık banka | **%4,1 / %3,5 / %3,8**, 1:1 satırı **7096 / 7357**, δ −0,34 / −0,22 / −0,19. "Avantaj yoksunluk ağırlığıyla artıyor" iddiası kaldırılmalı |
| §5.7 | Fidelity 0,65, müdahale %0,12 | 0,69 ± 0,06; %0,06. **Ek olarak** eğitilmemiş ajan referansı (0,886) raporlanmalı ve RQ3 yeniden çerçevelenmeli (A1) |
| Algoritma 1 / §4 | Her bölüm taze senaryo | Artık kodla uyumlu. Eğitim RNG'sinin tohumdan türetildiği yazılabilir |

### 6.3 Bu yeniden koşudan bağımsız, hâlâ yapılması gerekenler

1. **A1, en kritik konu.**
   - Açıklama yöntemi, eğitilmemiş bir ajana bile yüksek fidelity veriyor. "Validated counterfactual explanations" başlık iddiası bu haliyle hakem tarafından kolayca çürütülebilir.
   - Seçenekler:
     - (i) Eğitilmemiş/uniform politika referansını raporlayıp iddiayı "açıklamalar ortam mekanizmasıyla tutarlı" düzeyine indirmek.
     - (ii) Açıklamayı ağın kendisinden türetmek: gözlemdeki yoksunluk özniteliğini bozup aksiyon *olasılıklarının* değişimini ölçmek, ya da Integrated Gradients/SHAP kullanmak.
     - (iii) Gerçek bir silme/ekleme testi yapmak.
2. **A3:** κ tanımı ve rejim adları ("orta" ≈ 0,69, "bol" ≈ 0,97).
3. **A5–A7:** sparsity yorumu, müdahale maliyeti tanımı, "aynı counterfactual yöntem" ifadesi.
4. **A9–A10:** Φ'nin gerçek durumu kullanması (varsayımlar bölümünde belirtilmeli); OOD yüksek talepte arzın da ölçeklenmesi.
5. **A13–A14:** şekil etiketleri ve veri/kod beyanı.
   - Yeni şekillerde de yuvarlama sorunu var: Şekil 4(a)'da 1,5 → "1%", 3,6 → "4%"; etiketler başlıkla çakışıyor.
   - `make_figures.py`'de `f"{a:.1f}%"` kullanılması önerilir.
6. **Önerilen ek baseline.** Ajan çoğunlukla "tam dağıt + mesafe/dengeli şema" seçiyordu. Sabit "deploy = 4, şema 2/3 karışımı" kuralı, avantajın ne kadarının basit bir kurala indirgenebileceğini gösterir.
7. **Yeniden üretilebilirlik.** `requirements.txt` ile sürümler sabitlenmeli. Bu koşu torch 2.15.0 (CPU) ile yapıldı.

### 6.4 Genel değerlendirme

Hata düzeltildiğinde makalenin **yönü** korunuyor: ajan, güçlü kural tabanlı politikalardan istatistiksel olarak anlamlı ve tutarlı biçimde iyi; OOD'da da sağlam. Ancak **büyüklükler** yaklaşık %40 küçülüyor (%6,2 → %3,6). Bazı yorumlayıcı anlatılar da (orta kıtlıkta tepe, öğrenilmiş koordinasyonun kuralı aşması, yoksunluk ağırlığıyla artan avantaj) artık verilerle desteklenmiyor. Revizyonda:

- tüm sayılar `rerun_fixed/` altındaki yeni sonuçlarla güncellenmeli;
- bu anlatılar yeniden yazılmalı;
- A1 ayrıca ele alınmalı.

---

### Ek: yeniden üretim

```bash
sh rerun_fixed/run_all.sh          # 40 eğitim + tüm değerlendirmeler + merge (4 çekirdekte ~4,5 saat)
```

Tablolar ve şekiller:

```bash
mkdir -p /tmp/fx && cp rerun_fixed/master_results_fixed.json /tmp/fx/master_results.json && cp rerun_fixed/wilcoxon_table2_FIXED.json /tmp/fx/wilcoxon_table2_MASTER.json
```

```bash
python make_tables.py /tmp/fx/master_results.json inceleme/sonuc_tables
```

```bash
python make_figures.py /tmp/fx/master_results.json inceleme/sonuc_figures
```

```bash
python -c "from exp_cost_ratio_sweep import make_ratio_table; make_ratio_table('rerun_fixed/cost_ratio_sweep_fixed.json','inceleme/sonuc_tables/tab5_cost_ratio.tex')"
```
