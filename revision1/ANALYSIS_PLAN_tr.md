# SCoRe — Revizyon 1 analiz planı

**Makale no:** ESWA-D-26-43421
**Yazıldığı gün:** 24 Kasım 2026
**Durum:** Bu dosya, aşağıdaki analizlerin hiçbirinin sonucu görülmeden
yazıldı. Yeni koşu yapılmadı; kayıtlı modeller bu sorular için
değerlendirilmedi.

Her madde bir hakem isteğine bağlıdır. Burada yazmayan bir analiz yapılmaz;
yapılması gerekirse önce bu dosyaya, tarihiyle ve gerekçesiyle "sapma" olarak
eklenir. `REVISION_PLAN.md` §6'daki sayılar (omurgaya karşı eşli testler, ek
metriklerin hızlı hesabı) bu plandan önce görüldü; onlar §9'da ayrıca
işaretlidir.

---

## 1. Ortak kurallar

**Birim.** İstatistiksel birim tohumdur. Koşullar, örnekler ve epok
geçişleri bağımsız tekrar sayılmaz. Tanısal oranlar önce tohum başına
hesaplanır, sonra tohumlar üzerinden ortalama ve %95 güven aralığı verilir.

**Tohumlar.** 0–9, makaledeki on tohum. Kollar tohum üzerinden eşlenir.

**Birincil ölçüt.** 58 bozulmuş koşul üzerinde ortalama test MAE. Koşullar
`metrics.csv`'den adla seçilir: `corrupt::` (36), `missing::` (6), `mixed::`
(16). `clean` ve iki `mcdropout::` satırı ortalamaya girmez. Dosyada 61 satır
vardır; sayım tutmazsa analiz durur.

**Test.** Tohumda eşli t-testi, iki yönlü, %95 güven aralığı ve d_z. Her
bölüm kendi karşılaştırma ailesini aşağıda adlandırır; aile içinde Holm
düzeltmesi uygulanır ve düzeltilmiş ile düzeltilmemiş p birlikte yazılır.
Aile tanımı sonuçtan sonra değiştirilmez.

**İşaret.** Fark her yerde A − B yazılır; hata ölçütlerinde pozitif fark
B'nin daha düşük hatalı olduğunu gösterir.

**Eşitlik toleransı.** İki katkı değeri, farkları ε = 0.001'den küçükse eşit
sayılır. Bu değer dondurulmuş konfigürasyondaki `rank_epsilon`'dır; yeni bir
ayar değildir. Kesin eşitlik (ε = 0) duyarlılık olarak ayrıca verilir.

**Veri bölmesi.** Model ve ayar seçimi yalnız doğrulama bölmesindedir ve
değişmez. Aşağıdaki tanılar seçim yapmaz; raporlanan sayılarla aynı örnekler
üzerinde olsun diye test bölmesinde ölçülür. Eğitim sırasındaki izleme
(§4, §6) doğrulama bölmesinde ve izlenen eğitim örneklerinde yapılır.

**Dondurulmuş modellere dokunulmaz.** Kayıt eklemek eğitim akışını
değiştirmemelidir. İki ön koşul:

1. M3 tohum 0 kayıtsız yeniden eğitilir; koşul başına MAE kayıtlı
   `results/stage3/runs/mosei/M3_loo_ema_kl_rank/seed0/metrics.csv` ile dört
   ondalıkta aynı olmalıdır.
2. Aynı koşu kayıt açıkken yinelenir; sonuç yine aynı olmalıdır. Kayıt,
   eğitim akışının rastgele sayı üretecinden çekmez.

Biri tutmazsa durulur ve yazara bildirilir; yeni koşuların makaledeki
modellerle aynı olduğu gösterilemeden hiçbir analiz yazılmaz.

**Olumsuz sonuç.** Sayı ölçüldüğü gibi tabloya girer. Hakemin sorduğu etki
çıkmazsa metinde sınırlılık olarak yazılır ve onunla çelişen cümle tabloyla
uyumlu hâle getirilir.

## 2. Yeni koşularda ortak kayıt

Her yeni koşu şunları yazar:

- **Öğretmen ağırlıkları**, öğrencinin en iyi epokunda (EMA öğretmeni olan
  kollarda).
- **İzlenen eğitim örnekleri** (mevcut 512 indis, epoktaki ilk görülüş): her
  örnek–epok için kullanılabilir modalite kümesi, işaretli katkı c, kırpılmış
  katkı c⁺ ve kolun kendi hedefi.
- **Sabit yeniden oynatma kümesi R**, her epok sonunda, değerlendirme
  kipinde, artırımsız: doğrulama bölmesi; `clean`, `missing::text`,
  `missing::audio`, `missing::visual`,
  `corrupt::text::embedding_noise::0.4`,
  `corrupt::audio::gaussian_noise::0.4`,
  `corrupt::visual::feature_noise::0.4`, `mixed::all_corrupt::0.4`. Bu sekiz
  koşulda öğrenci ağırlıklarıyla ve (varsa) öğretmen ağırlıklarıyla işaretli
  katkılar, kapı ağırlıkları ve tek-modalite başlık hataları yazılır.

## 3. Koşu listesi

| Küme | Kollar | Corpus | Tohum | Koşu | Madde |
|---|---|---|---|---|---|
| A | M3 (dondurulmuş SCoRe), kayıtla | 2 | 10 | 20 | R1.1a, R1.2, R2.1, R2.4 |
| B | M0, M1, kayıtla | 2 | 10 | 40 | R1.2, R2.3 |
| C | KL × toplam, MSE × softmax | 2 | 10 | 40 | R2.2, R3.4 |
| D | M2 − L_rel, M3 − L_rel | 2 | 10 | 40 | R2.4 |
| E | Omurga, M0, M3; üç epok | 2 | 1 | 6 | R1 küçük |

A ve B kümeleri mevcut kolları aynı tohumla yeniden üretir; başarım sayıları
kayıttaki dondurulmuş koşulardan alınmaya devam eder, bu koşular yalnız tanı
kaydı içindir.

Mevcut kollar, yeniden eğitilmeden kullanılanlar: kapılı omurga (`radf_v2`),
M1, M2, M3. CMU-MOSEI'de M2'nin on tohumu
`results/stage2/runs/mosei/D_B_loo/` altındadır;
`results/stage3/runs/mosei/M2_loo_ema_kl/` beş tohumluk izleme yinelemesidir.

Kodda hedef normalizasyonu eşleme kuralına bağlıdır (`matching: mse` toplam
normalizasyonunu, `kl` softmax'ı getirir). C kümesi için ikisini ayıran bir
alan eklenir; varsayılanı mevcut davranışı verir, böylece eski
konfigürasyonlar değişmez.

---

## 4. R1.1 — kapı–hedef uyumu, kapı kararları, şiddet

**R1.1a. Eşleşme hatası.** A kümesi. Test bölmesi, 59 koşul, en az iki
modalitesi kullanılabilir örnekler. Hedef q, kaydedilen öğretmenden (8) ile;
kapı g, öğrenciden.

- KL(q ‖ g), (13)'teki biçimiyle.
- Modalite başına ortalama mutlak fark |q − g|.
- Tepe uyumu: q'nun tepesi tek olan örneklerde (ε), kapının en yüksek
  ağırlığı aynı modaliteye verme oranı. Elenen örnek oranı yazılır.

Kırılım: temiz, eksik, bozulmuş, karışık; bozulmuş ve karışıkta şiddete göre.
Karşılaştırma için aynı tohumun kapılı omurgası aynı öğretmen hedefine karşı
ölçülür; omurga bu hedefle eğitilmemiştir, sayı "denetimsiz kapı bu hedefe ne
kadar uzak" sorusunun yanıtıdır. Test: SCoRe − omurga, üç ölçü, iki corpus
(aile: altı karşılaştırma).

**R1.1b. Kapı kararlarının doğruluğu.** Hangi modalitenin bozulduğu
protokolden bilinir; doğruluk buna karşı tanımlanır. Tek modalitenin
bozulduğu koşullarda:

- bozulan modalitenin ağırlığının, aynı örneğin temiz koşuldaki ağırlığına
  göre düşme oranı (`weight_drop_rate`),
- ağırlık düşüşünün bozulmayı ayırt etme AUROC'u (`auroc_weight_drop`),
- en düşük ağırlığın bozulan modaliteye verilme oranı
  (`lowest_weight_is_corrupted`).

Bu sütunlar `counterfactual.csv`'de altı koşul için hazırdır. 36 `corrupt::`
koşulunun tamamı için kayıtlı modellerden (eğitim yok) aynı betikle yeniden
üretilir. Kollar: SCoRe, kapılı omurga, M0. Şiddete göre kırılım verilir.
Test: SCoRe − omurga ve SCoRe − M0, üç ölçü (aile: corpus başına altı).

**R1.1c. Şiddete göre başarım.** Kayıttan, eğitim yok. Şiddet taşıyan 52
koşul (36 bozulmuş, 16 karışık) dört şiddette ayrı ayrı ortalanır. Ana
tablodaki bütün yöntemler için MAE. Test: her tohumda SCoRe − omurga farkının
dört şiddet üzerindeki doğrusal eğimi; eğimlerin sıfırdan farkı tek örneklem
t-testiyle (corpus başına bir test). Dört şiddetteki farklar güven
aralığıyla verilir.

## 5. R2.1 — üçüncü modalite değişince ikili sıralama

A kümesi, kaydedilen öğretmen. Test bölmesi, temiz hâlde üç modalitesi de
bulunan örnekler. Her modalite çifti (a, b) için a ve b temiz ve sabit
tutulur; üçüncü modalite c on dört bağlamdan geçirilir: temiz, üç operatör ×
dört şiddet, ve eksik.

- **Ön kontrol.** Kapının log-oranı ℓ_a − ℓ_b bütün bağlamlarda aynı kalıyor
  mu (sayısal tolerans 1e-5). Kalmıyorsa hakemin öncülü uygulamada geçerli
  değildir; bu olduğu gibi raporlanır ve aşağıdaki oranlar yine verilir.
- **Birincil oran.** Temiz bağlam ile her bir değişmiş bağlam arasında, iki
  bağlamda da |c⁺_a − c⁺_b| > ε olup işaretin değiştiği karşılaştırmaların,
  geçerli karşılaştırmalara oranı. Kapıya öğretilen kırpılmış katkıdır;
  işaretli katkı c için aynı oran ayrıca verilir.
- Payda (geçerli karşılaştırma sayısı) ve elenenlerin oranı yazılır.
- Kırılım: çift, üçüncü modalitenin şiddeti, eksik bağlam ayrı.
- Terslenen karşılaştırmalarda katkı marjının ortancası.
- En az bir terslenme yaşayan örnek oranı, bağlam sayısıyla birlikte; tek
  başına verilmez.

Test yoktur; oranlar tohumlar üzerinden ortalama ve güven aralığıyla verilir.
Bu ölçüm kapının temsil edemediği hedeflerin sıklığını verir, her
terslenmenin tahmin hatasına etkisini vermez; metin bunu söyler.

## 6. R2.3 — eşitlik kuralı ve sıra değişimi

B kümesi (Tablo 7'nin iki kolu: M0 öğrenci hedefi, M1 EMA hedefi; ikisi de
(9)'daki toplam normalizasyonu).

**Kural.** Koddan: `argmax` eşitlikte ilk indeksi, yani metni seçer. Bütün
kullanılabilir katkılar sıfıra kırpılınca (9) tekdüze hedef verir ve tepe bu
kuralla belirlenir. Metne bu yazılır.

**Sıklık.** Her kol için, izlenen örnek–epoklar üzerinde: (i) bütün
kullanılabilir katkıların sıfıra kırpıldığı oran, (ii) tepede eşitlik
bulunan oran (ε ve kesin eşitlik), (iii) tek modalitesi kalan örneklerin
oranı. Üçü ayrı olaylardır, ayrı raporlanır.

**Yeniden hesap.** Üç ölçüm yan yana:

1. Makaledeki tanım, bütün geçişler (Tablo 7'yi yeniden üretmeli; üretmezse
   durulur).
2. Hakemin istediği ortak alt küme: aynı tohum, aynı örnek, aynı epok
   geçişi; iki kolda da, iki epokta da en az iki modalite kullanılabilir ve
   tepe tek. İki kol aynı artırımı gördüğü için küme iki kolda ortaktır.
3. 2'ye ek olarak kullanılabilir modalite kümesi iki epokta aynı.

Her biri için kalan geçiş oranı yazılır. Aynı üç ölçüm sürüklenme (11) için
de verilir. Sabit yeniden oynatma kümesi R üzerinde artırımsız sıra değişimi
ve sürüklenme ek olarak raporlanır; makale bunu ölçmediğini kendisi söylüyor.

Test: M0 − M1 sıra değişimi oranı, eşli, üç ölçümün her birinde (aile:
corpus başına üç). Birincil olan 2'dir.

**Karar kuralı.** 2'de fark iki corpus'ta da sıfırdan ayrılıyorsa makaledeki
sav alt kümedeki sayıyla birlikte kalır. Ayrılmıyorsa ya da küçülüyorsa
özetteki ve katkı listesindeki sıra değişimi sayısı alt kümedeki sayıyla
değiştirilir ve azalmanın ne kadarının eşitliklerden geldiği yazılır.

## 7. R2.2, R3.4 — eşleme kaybı × hedef normalizasyonu

EMA açık, sıralama terimi kapalı, λ_match ve bütün öbür ayarlar sabit.

| Hedef | MSE | KL |
|---|---|---|
| Toplam normalizasyonu (9) | M1 (mevcut) | yeni |
| Sıcaklıklı softmax (8) | yeni | M2 (mevcut) |

KL × toplam hücresinde hedefin sıfır girdileri 0 · log 0 = 0 olarak
toplanır; hedefe kütle eklenmez.

Ölçüt: birincil MAE; ayrıca temiz MAE ve dört aile ayrı.

Kontrastlar, corpus başına beş (aile):

1. Toplam altında KL − MSE.
2. Softmax altında KL − MSE.
3. MSE altında softmax − toplam.
4. KL altında softmax − toplam.
5. Etkileşim: (2) − (1).

İkincil, test edilmez: sıfır katkılı modalitelere hedefin ve kapının verdiği
ortalama ağırlık (hakemin işaret ettiği fark), hedef entropisi.

Yorum sınırı: aynı λ_match ile MSE ve KL'nin gradyan ölçekleri farklıdır.
Deney makaledeki tarifte neyin değiştiğini ayırır; bir kaybın öbüründen
genel olarak iyi olduğunu göstermez.

R3.4 için: KL kısmını bu tablo yanıtlar. Sıralama terimi için yeni koşu
yoktur; A kümesinden, corpus başına, (15)'teki P kümesine giren çiftlerin
oranı ve bütün katkıları kırpılan örneklerin oranı verilir. İki corpus
arasındaki fark bu iki sayıyla betimlenir, nedensel açıklama olarak
sunulmaz.

## 8. R2.4 — katkı ve yeterlik hedeflerinin ayrışması

**Ayrışma oranı.** A kümesi. Test bölmesi, 59 koşul, en az iki modalite.
Katkı hedefi q öğretmenden (8), yeterlik hedefi π öğrencinin tek-modalite
başlıklarından (18). İki hedefin de tepesi tek olan örneklerde (ε) tepelerin
farklı olma oranı; elenen oran; aile ve şiddete göre kırılım.

**Üç denetim biçimi.** İki düzeyde, çünkü hakem (13) ile (18)'i
karşılaştırıyor, yayımlanan model ise sıralama terimini de taşıyor:

| | Yalnız katkı | Yalnız yeterlik | Birleşim |
|---|---|---|---|
| (13) düzeyi | M2 − L_rel (yeni) | kapılı omurga | M2 |
| Tam model | M3 − L_rel (yeni) | kapılı omurga | M3 |

Görev kaybı, modalite başlıkları ve bozulma denetimi bütün kollarda aynıdır.

**Ortak alt küme.** Kolların kendi sonuçlarına göre ayrı ayrı seçilmez. On
M3 tohumunun ortalaması referans alınır: öğretmenlerin işaretli katkılarının
ortalaması ve tek-modalite başlık hatalarının ortalaması. Alt küme, bu iki
referansın tepesi tek ve birbirinden farklı olan örnek–koşul çiftleridir;
bütün kollar ve tohumlar aynı küme üzerinde ölçülür. Referans seçimi bir
varsayımdır ve metinde böyle yazılır. Duyarlılık: alt kümenin her tohumun
kendi M3 koşusundan tanımlanması.

Alt kümede ölçülenler:

- Kapının en yüksek ağırlığı katkı tepesine, yeterlik tepesine, üçüncü
  modaliteye verme oranları.
- İki tepeye verilen ortalama ağırlık.
- MAE.

Aynı üç ölçü uyuşma kümesinde ve bütün veride de verilir. Test: her düzeyde
birleşim − yalnız katkı, birleşim − yalnız yeterlik, yalnız katkı − yalnız
yeterlik; alt küme MAE'si ve birincil ölçüt için (aile: corpus ve düzey
başına altı).

## 9. R1.2, R3.1 — EMA yalnız yumuşatıyor mu

Hakem, öğretmenin modalite kestirimini daha güvenilir kıldığının
gösterilmesini istiyor. Kararlılık bunu göstermez; ortak bir referansa
uzaklık ölçülür.

**Referans.** Tohum s için, öbür dokuz tohumun yakınsamış M3 modellerinin
(en iyi epok, öğrenci ağırlıkları) R kümesindeki işaretli katkılarının
ortalaması. Bu, gerçek modalite güvenilirliği değildir; bağımsız eğitilmiş
modellerin modele bağlı katkı uzlaşısıdır ve metinde böyle adlandırılır.

**Karşılaştırma.** Aynı koşunun içinde, aynı epokta, aynı girdilerde:
öğrenci ağırlıklarından hesaplanan katkı ile EMA ağırlıklarından hesaplanan
katkı (A kümesi). İki kestirim yalnız ağırlıkların ortalanmış olup
olmamasıyla ayrılır. Ek olarak kollar arası: M0'ın öğrenci hedefi ile M1'in
öğretmen hedefi (B kümesi).

**Ölçüler**, referansa karşı, epoklar üzerinden ortalanarak:

- İkili sıralama uyumu: referans marjı ε'u aşan çiftlerde doğru yön oranı
  (birincil).
- Tepe uyumu: referans tepesi tek olan örneklerde.
- Kırpılmış katkının ortalama mutlak hatası.

Epok eğrisi ek şekil olarak verilir. Test: öğretmen − öğrenci, eşli, üç
ölçü, iki karşılaştırma (aile: corpus başına altı).

**Karar kuralı.** Birincil ölçüde koşu-içi fark iki corpus'ta da pozitif ve
güven aralığı sıfırı dışlıyorsa "öğretmenin katkı sıralaması yakınsamış
modellerin uzlaşısına daha yakındır" yazılır; "güvenilirlik" sözcüğü bu
işlemsel tanımla sınırlanır. Aksi hâlde sav zamansal kararlılıkla
sınırlanır, hakeme bunun gösterilemediği yazılır ve sınırlılıklara eklenir.

Yenilik anlatımı (R1.2, R3.1) metin işidir; "ilk katkı-denetimli kapı" türü
ifade geri gelmez, MRUF en yakın öncül olarak kalır.

## 10. Kayıttan çıkan tablolar

Bu bölümdeki sayıların bir kısmı bu plandan önce görüldü
(`REVISION_PLAN.md` §6). Tanımları sonuçtan sonra değiştirilmez.

**R1.3a.** Kapılı omurga − SCoRe, eşli t-testi, %95 güven aralığı, d_z,
iki corpus. Yanına aynı biçimde M0 − SCoRe ve MRUF portu − SCoRe. Keşifsel
olarak etiketlenir; çoklu karşılaştırma düzeltmesi uygulanmadığı tablo
notunda yazar. Sonuç ana metne girer.

**R1.4.** MAE, Corr, Acc2 ve F1 (sıfır hariç ve dahil), Acc7; §1'deki 58
koşul, adla eşlenmiş; ana tablodaki bütün yöntemler; ortalama ve standart
sapma, yöntemin tohum sayısıyla. Bir yöntemin koşul kümesi 58'le adla
örtüşmüyorsa satır eksik koşullarıyla birlikte işaretlenir, sessizce
ortalanmaz. Yeni test yapılmaz.

## 11. R1 küçük — eğitim belleği

E kümesi. Batch 128, üç epok, `torch.cuda.max_memory_allocated` ve
`max_memory_reserved` tepe değerleri; kapılı omurga, M0, M3; iki corpus.
Tablo 9'a eğitim tepe belleği sütunu eklenir; mevcut değer çıkarım belleği
olarak etiketlenir.

## 12. Açıklamalar ve sapmalar

**24 Kasım 2026, koşular başlarken, hiçbir analiz sonucu görülmeden.**
Aşağıdakiler planın bıraktığı boşlukları kapatır; ölçülen nicelikleri
değiştirmez.

1. **Ön koşul tuttu.** M3 tohum 0 kayıtsız ve kayıt açıkken yeniden
   eğitildi; 61 satırın hepsinde MAE kayıtlı koşuyla aynı (en büyük fark 0).
2. **M2 de kayıtla yeniden üretilir** (A kümesine eklenir, 20 koşu). Sebep:
   §7'deki ikincil sayılar (sıfır katkılı modalitelere verilen hedef ve kapı
   ağırlığı) dört hücrenin dördünde de öğretmen ağırlıklarını ister; kayıtlı
   M2'nin öğretmeni diskte yok. Başarım sayıları yine dondurulmuş koşulardan
   alınır.
3. **R2.1 bağlamları** protokolün kendi koşullarıdır: üçüncü modalite c için
   on iki `corrupt::c::…` koşulu ve `missing::c`. Bu koşullarda öbür iki
   modalitenin girdisi temiz koşulla aynıdır; ayrı bir müdahale kodu
   gerekmez.
4. **R2.3 alt küme oranları** makaledeki kurala göre toplanır: önce epok
   içinde oran, sonra epoklar üzerinden ortalama. Alt küme iki kolun ortak
   epoklarıyla sınırlıdır (erken durma kollar arasında farklı olabilir).
   Eşitlik, kırpılmış katkının en büyük iki değeri arasındaki farktan
   tanımlanır.
5. **R1.2 ikili sıralama uyumu** işaretli katkılar üzerinde ölçülür (referans
   işaretli katkıların ortalamasıdır); aynı ölçünün kırpılmış katkılarla
   hesabı duyarlılık olarak verilir. Tahminde eşit kalan çift yanlış sayılır.
6. **R1.2 için bilinen bir yapı.** β = 0.999 ortalamasının ufku yaklaşık
   1000 adımdır. CMU-MOSEI'de epok 128 adım, CH-SIMS v2.0'da 22 adımdır;
   CH-SIMS koşuları erken durduğunda öğretmen ağırlıklarında başlangıç
   değerlerinin payı hâlâ büyüktür. Ölçü değişmez (bütün epoklar üzerinden
   ortalama); epok eğrisi bu yüzden birlikte verilir.
7. **Betimsel ek sayılar**, test edilmez: R3.2 için kırpılan modalitelere
   kapının verdiği ortalama ağırlık; R3.4 için kırpılmış katkının ortalaması
   ve tepe marjı. Hakemlerin bu iki maddede sorduğu yorumu sayıya bağlamak
   içindir.

**24 Kasım 2026, akşam, ilk analiz sonuçlarından sonra.**

8. **M2 yolu düzeltildi (CMU-MOSEI).** Makaledeki M2 satırı (0.6568) 0–4
   tohumlarını Stage 3 koşularından (`results/stage3/runs/mosei/M2_loo_ema_kl`),
   5–9 tohumlarını Stage 2'den (`D_B_loo`) alıyor; analiz yolu on tohumun
   hepsini Stage 2'den okuyordu (ortalama 0.6570). Yol makaledeki kümeye
   çevrildi; kayıtlı yeniden koşular on tohumun onunda bu kümeyle birebir
   aynı. Ölçü ve test değişmedi.

## 13. Yazar kararıyla eklenen iki deney (24 Kasım 2026, koşulardan önce)

Yazar 24 Kasım akşamı ikisinin de yapılmasına karar verdi. Aşağıdaki tasarım
bu deneylerden hiçbir sonuç görülmeden yazıldı.

### 13.1 R3.3 — MRUF'un doğrulama araması

- **Ön-kayıt:** `results/registry/MRUF_SEARCH_SPACE_PREREGISTRATION.json`
  (36 noktalı ızgara, en çok 12 doğrulama koşusu, seçim en düşük doğrulama
  kaybı, test kümesi okunmaz, mimari ve kayıplar değişmez; en iyi ayar
  yayımlanan varsayılandan kötüyse varsayılan raporlanır).
- **Hangi on iki nokta.** Ön-kayıt bunu belirtmiyor; eski sürücü ızgaranın ilk
  on ikisini alıyordu, bu da yalnız en küçük iki öğrenme oranını kapsar ve
  varsayılanı içermez. On iki nokta koşulardan önce sabitlendi: yayımlanan
  varsayılan (1e-4, 32, 0.3) ve kalan 35 noktadan sabit tohumla (20261124)
  çekilen on bir nokta. Liste:
  `results/registry/MRUF_SEARCH_TRIALS_REVISION1.json`. Bu, ön-kayıttan
  MRUF lehine bir açıklamadır.
- **Arama koşuları** tohum 0 ile, makaledeki MRUF koşularıyla aynı eşlenmiş
  bozulma maruziyetiyle yapılır. Seçim ölçütü: en iyi doğrulama epoğuna geri
  yüklenen modelin temiz doğrulama kümesindeki MAE'si (yazarların `KeyEval`
  ölçütüyle aynı nicelik).
- **Sürücüde bulunan kusur (koşulardan önce, kod okunurken görüldü).**
  `experiments/mruf_matched_umcb.py` eğitimden sonra en iyi doğrulama
  epoğunun ağırlıklarını geri yüklemiyor; yazarların `run.py` dosyası
  yüklüyor. Makaledeki resmî MRUF satırı bu yüzden son epoğun modeliyle
  (en iyi epoktan `early_stop` = 10 epok sonra) ölçülmüş. Yeni koşularda her
  model iki kez değerlendirilir: en iyi epok (`_best`, yazarların kendi
  usulü) ve son epok (`_last`, makaledeki sayıların üretildiği usul).
  Denetim kayıtları koşular arasında karışmasın diye her koşu kendi
  klasörüne yazar.
- **Bellek için tek satırlık değişiklik (24 Kasım 19:00, hiçbir deneme
  bitmeden).** Yazarların eğitim döngüsü, epok sonu günlük metriği için
  biriktirdiği tahminleri türev grafından ayırmıyordu; batch 16'da süreç
  başına 9 GB bellek tutuyor ve koşular bellekten düşüyordu.
  `trains/singleTask/MRUF.py` içinde o satıra `.detach()` eklendi. Tahminler
  yalnız günlüğe yazılan metrikte kullanılır; kayıp, gradyan, eniyileyici ve
  seçim değişmez. Varsayılanın `_last` değerlendirmesinin kayıtlı koşularla
  karşılaştırılması bunun da denetimidir.
- **Kesin koşular:** seçilen ayar on tohumla (0–9); seçilen ayar varsayılandan
  farklıysa varsayılan da on tohumla yeniden koşulur ki makaledeki satır en
  iyi epokla düzeltilebilsin. Çıktı:
  `results/revision1/runs/mosei/MRUF_{tuned,default}_{best,last}/`.
- **Yeniden üretim denetimi:** varsayılanın `_last` değerlendirmesi kayıtlı
  `results/stage7/runs/mosei/MRUF_matched_availability` ile karşılaştırılır
  ve en büyük |ΔMAE| raporlanır (bu kod yolu bit düzeyinde belirlenimci
  olmayabilir; fark neyse o yazılır).
- **Birincil karşıtlık:** MRUF (seçilen ayar, en iyi epok) − SCoRe, avg_all,
  on tohum, eşli t; §1'deki kurallar. İkincil: varsayılan-en iyi epok −
  SCoRe; en iyi epok − son epok (geri yüklemenin etkisi); seçilen −
  varsayılan (aramanın etkisi). Dört karşıtlık tek aile, Holm.
- **Karar kuralı yok;** sonuç ne çıkarsa Bölüm 4.1'deki MRUF paragrafı ve
  Tablo 4–5 ona göre yazılır. Fark kapanırsa dayanak omurga içi karşıtlıktır
  (MRUF yeniden uygulaması − SCoRe, kayıtta hazır).

### 13.2 R1.3b — ikinci omurga

- **Değişen tek şey** modalite kodlayıcısı: iki katmanlı Transformer yerine
  iki katmanlı çift yönlü GRU (`model.encoder: gru`, kodda hazır seçenek;
  d_model 128). Kapı, kayıplar, eniyileyici, takvim, artırma ve bütün
  hiperparametreler dondurulmuş yapılandırmadan ayarlanmadan taşınır.
- **Kollar:** kapılı omurga, M0, M1, SCoRe (M3); on tohum; iki corpus;
  kayıt açık. 80 koşu. Yapılandırma: `configs/revision1/gru.yaml`.
- **Birincil sonuç: hedef kararlılığı.** M0 − M1 için makaledeki tanımla
  kayma (11) ve sıra değişimi (12), eşli t, corpus başına; §6'daki sabit
  doğrulama kümesi sürümü ikincil olarak.
- **İkincil sonuç: tahmin hatası (avg_all).** Omurga − SCoRe, M0 − SCoRe,
  M0 − M1; eşli t, corpus içinde Holm.
- **Okuma kuralı:** kararlılık etkisi iki corpus'ta da aynı yönde ve
  çözülüyorsa "mekanizma ikinci omurgada tekrarlandı" yazılır. Tahmin
  hatasındaki karşıtlıklar çözülmezse Transformer omurgasındaki sınırlılığın
  aynısı olarak yazılır. Kararlılık etkisi tekrarlanmazsa bu açıkça
  raporlanır ve iddia Transformer omurgasıyla sınırlanır.

## 14. Bu planın kapsamadıkları

- **R2.5, R3.2, R3.5, R3.6**: metin işi. R3.2 için A kümesinden iki sayı
  alınır: en az bir modalitesi sıfıra kırpılan örneklerin ve bütün
  modaliteleri kırpılan örneklerin oranı, şiddete göre.
- Hakemlerin istemediği analiz yapılmaz: yeni tohum kohortu, yeni veri
  kümesi, yeni dış yöntem, bağlamı gören yeni kapı.
