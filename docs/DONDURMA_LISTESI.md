# Dondurma öncesi onay listesi (sade Türkçe, 10 Aralık 2026)

"Dondurma", planı sonuçları görmeden sabitlemek demektir. Dondurduktan sonra test koşulur ve plan değiştirilmez.
Resmî metin: `docs/PREREGISTRATION.md` (İngilizce). Bu dosya yalnızca sizin karar vermeniz için özettir.

## 1. Planın özü (okuyup "evet" ya da "değiştir" deyin)

- [ ] **Soru:** 200, 1.000, 3.000 etiketli örnekle, küçük ayarlı model (Qwen3-4B) mi, örnek gösterilen ucuz API (GPT-6 Luna) mi daha iyi?
- [ ] **Beş karşılaştırma:** BANKING77'de 200, 1.000, 3.000; BillSum'da 200, 1.000.
- [ ] **H1:** BANKING77, 1.000 ve 3.000'de küçük model API'yi geçer.
- [ ] **H2:** BANKING77, 200'de API küçük modelden iyidir.
- [ ] **H3:** BillSum, 1.000'de küçük model API'den iyi özet puanı alır.
- [ ] **H4:** 1.000 örnekte küçük model, en geç 10 milyon sorguda API'den ucuza gelir.
- [ ] **Kural:** test verisi bir kez okunur. Sonuç beğenilmedi diye koşu tekrarlanmaz.

## 2. Sizin vermeniz gereken kararlar

- [ ] **BillSum'da API koşusu (H3).** Tahmini maliyet (toplu istek fiyatı, tek koşu):

  | Seçenek | Tahmini toplam API harcaması |
  |---|---|
  | Yalnız BANKING77 (iki API) | yaklaşık 7,5 dolar |
  | + BillSum'da yalnız Luna | yaklaşık 14,5 dolar |
  | + BillSum'da Haiku da | yaklaşık 21 dolar |

  Elde yaklaşık 17 dolar var. Luna, `temperature=0` ayarını kabul etmezse BillSum iki kez koşulmalı ve sığmaz.
  BillSum için API kodu da henüz yazılmadı (özet istemi ve TF-IDF örnek seçimi).
  **Önerim:** önce API ayar betiğini çalıştırın, `temperature` sonucuna göre karar verelim.
- [ ] **Yazar adı, kurum, finansman bilgisi** (ortak yazar var mı, danışman adı yazılacak mı?).
- [ ] **Veri ve model paylaşımı:** sağlayıcı koşulları ve veri lisansları yayımdan önce onaylanacak.
- [ ] **OSF hesabı** (osf.io, ücretsiz). Kaydı siz yaparsınız, adımları ben veririm.
- [ ] **Danışmanınız planı görecek mi?** Dondurmadan önce görmesi iyi olur.

## 3. Dondurmadan önce bende kalanlar

- Planın bağımsız son okuması.
- Son test kodunun gerçek veride kısa denemesi (GPU gerekir).
- Paket sürümlerinin sabitlenmesi ve dondurma etiketleri.

## 4. Sıra

1. Siz: `bash scripts/api_stage_b.sh` (API ayarı, yaklaşık 2 dolar).
2. Birlikte: BillSum API kararı.
3. GPU boşalınca: BillSum modelleri ve kısa deneme.
4. Siz: bu listeyi onaylayın; OSF kaydı.
5. Test koşuları, analiz, yazım.
