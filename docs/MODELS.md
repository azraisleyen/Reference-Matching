# Model kaynakları, erişim ve lisanslar

Kontrol tarihi: 6 Kasım 2026. Bu belge üçüncü taraf lisanslarının yerine geçmez; kullanmadan/yayımlamadan önce bağlantıdaki lisans metnini okuyun.

- Florence-2 large-ft/base-ft: Microsoft model kartında MIT. Kaynak: https://huggingface.co/microsoft/Florence-2-large-ft . Orijinal checkpoint/processor ve sabit commit ile remote code. Aday üretimi yapılandırmaya göre region proposal, nesne tespiti veya referanstan üretilen metinle grounding kullanır.
- DINOv3 LVD/SAT: Meta'nın özel **DINOv3 License** koşulları; model sayfasında gated erişim. Hugging Face hesabı, koşulların kabulü ve token gerekir. Erişim koşulları ayrı her model için kontrol edilir. LVD: https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m ; SAT: https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m . Lisans: https://ai.meta.com/resources/models-and-libraries/dinov3/license/ . Her checkpoint'in kendi processor'ı kullanılır.
- EfficientLoFTR: resmî kaynak https://github.com/zju3dv/EfficientLoFTR ; lisans https://github.com/zju3dv/EfficientLoFTR/blob/main/LICENSE . Resmî README outdoor ağırlıklarını Google Drive üzerinden sunar. Bu projede kaynak repo `full_default_cfg` ve `reparameter` yolu kullanılır. Hugging Face dönüşümü resmî README'de ayrıca belirtilse de bu baseline sessizce o uygulamaya geçmez.

Resmî API kaynakları:

- https://huggingface.co/docs/transformers/model_doc/florence2
- https://huggingface.co/docs/transformers/model_doc/dinov3
- https://github.com/zju3dv/EfficientLoFTR/blob/main/README.md

Yeni native Transformers Florence örnekleri `florence-community` checkpoint'leri kullanır. Kullanıcının istediği `microsoft/Florence-2-large-ft` kimliğini korumak için kendi remote sınıfı kullanılır. `attn_implementation=eager` ve instance-local legacy-cache adaptörü, sabitlenmiş Transformers sürümüyle uyumluluğu sağlar.

Model erişim araçları token değerlerini yazdırmaz. `GatedRepoError` erişim iznini, HTTP/ağ hataları aktarımı, eksik EfficientLoFTR kaynağı/ckpt dosyası kurulum eksikliğini belirtir. Hiçbir hata sahte çıktı veya başka modelle örtülmez.

## Sabitlenen EfficientLoFTR commit'inin lisansı

`07e9c1401e71e9c556b1fda9d86d060af36ba176` commit'indeki LICENSE dosyası **Project Registration License (PRL) v1.0, © 2026 ZJU3DV** olarak okunmuştur; bu kaynak için Apache/MIT varsayılmamalıdır. Metin, yalnız akademik araştırma/eğitim/değerlendirme/kişisel kullanım ile kurumların “Project Use” kapsamını ayırır. İkinci kapsam için kullanımdan önce proje kaydı koşulu tanımlar; yeniden dağıtımda lisansın korunmasını ister. Kapsam ve koşulların tamamı [sabit commit lisansında](https://github.com/zju3dv/EfficientLoFTR/blob/07e9c1401e71e9c556b1fda9d86d060af36ba176/LICENSE) incelenebilir. Bu geliştirmede kullanıcı adına kayıt formu gönderilmemiştir.


## İsteğe bağlı EdgeTAM görüntü segmentasyonu

27 Kasım 2026 tarihinde doğrulanan Transformers dönüşümü:
[yonigozlan/EdgeTAM-hf](https://huggingface.co/yonigozlan/EdgeTAM-hf/tree/c266ce53b3fc00f0f495b583f6a116c4e57f53bb),
commit `c266ce53b3fc00f0f495b583f6a116c4e57f53bb`. Model kartındaki lisans alanı
`apache-2.0` olarak kayıtlıdır. Kaynak proje
[facebookresearch/EdgeTAM](https://github.com/facebookresearch/EdgeTAM).

`prepare-mask` ve isteğe bağlı `object_support` kontrolü yalnız Transformers
`EdgeTamModel` görüntü modelini kullanır;
video modeli/temporal bellek başlatılmaz. Dönüşümün backbone yapılandırması
checkpoint içinden alınır; eksik görüntü ağırlıklarıyla çalışmaya devam edilmez.
Mevcut `transformers==4.57.6` ve `timm==1.0.22` yeterlidir. Ağırlıklar ilk kullanımda
Hugging Face önbelleğine indirilir. Kaynak/sürüm, maske hazırlığı manifestine yazılır.
Kalite skoru kimlik doğrulaması değildir; maskeler kullanım öncesi gözden geçirilmelidir.

`object_support.mode` değeri `audit` veya `filter` olduğunda model çalışma başında
yüklenir; yalnız seçilen aday crop'ları kodlanır. DINOv3 patch özellikleri mevcut
önbellekten paylaşılabilir. Aday başına maske özellikleri işlem sonunda bırakılır;
model ağırlıkları çalışma boyunca kalır. Referans ve aday maskelerinin kullanımı
ile bütçelerin anlamı README'de açıklanmıştır. Bu kullanım EdgeTAM'in video
segmentasyonu veya temporal bellek modeli değildir.
