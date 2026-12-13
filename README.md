# UAV Reference Object Matching

Her çalıştırmada **tek referans fotoğrafıyla** UAV videosunda eşleşen nesneleri arayan Python uygulaması. Aynı karede birden fazla nesne bağımsız doğrulanıp raporlanabilir. Kare için en az bir kabul varsa `FOUND`, yoksa `NOT_FOUND`; çalışma hatasında `ERROR` üretilir. Komut satırı ve Gradio arayüzü aynı işlem hattını kullanır. Görsel eşleşme, benzer nesnelerin fiziksel kimliğini kesin olarak ayırt etme garantisi değildir.

## İşlem hattı

```text
Video / PTS → kare örnekleme → Florence-2 aday kutuları
→ DINOv3 temsilleri / cosine benzerliği → EfficientLoFTR
→ RANSAC geometrik doğrulama → isteğe bağlı nesne/arka plan kontrolü
→ karar → referans belleği / kayıtlar
```

- **Static:** yalnız başlangıç referansı (`R0`) kullanılır.
- **Dynamic:** güvenilir yeni görünümler sınırlı bir referans belleğine eklenir; `R0` korunur.
- Aday üretimi, eşikler, döndürme denemeleri ve toplam geometrik doğrulama bütçesi YAML ile ayarlanır.
- Yeni bellek kaydı yalnız sonraki karelerde kullanılabilir.

## Gereksinimler

- Python **3.11 veya 3.12**, Git, FFmpeg ve ffprobe.
- Modelleri ilk kez indirmek için internet ve yeterli disk alanı.
- DINOv3 için Hugging Face hesabı ve kullanılacak modelin erişim onayı.
- CPU, NVIDIA CUDA veya açıkça seçilen Apple Silicon MPS cihazı.

`configs/default.yaml` cihaz olarak `mps` seçer. Apple Silicon dışındaki sistemlerde `models.device` değerini `cpu` veya `cuda` yapın. `auto`, CUDA varsa CUDA'yı; yoksa CPU'yu seçer. CPU kullanırken `models.florence_precision: fp32` seçin. CUDA kurulumunda [PyTorch kurulum seçicisini](https://pytorch.org/get-started/locally/) kullanın.

`target_fps` giriş örnekleme sıklığıdır; uygulamanın saniyede aynı sayıda kare işleyeceği anlamına gelmez. Bellek ihtiyacı model, görüntü boyutu ve eşleştirme bütçesine bağlıdır.

## Kurulum

### 1. Depoyu klonlayın

```bash
git clone https://github.com/azraisleyen/Reference-Matching.git
cd Reference-Matching
```

### 2. Python ortamını hazırlayın

macOS / Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

FFmpeg ve ffprobe'u sistem paket yöneticinizle veya [FFmpeg indirme sayfasından](https://ffmpeg.org/download.html) kurup PATH'e ekleyin. Ortamı kontrol edin:

```bash
ffmpeg -version
ffprobe -version
uav-refmatch doctor
python -m pip check
```

`pyproject.toml` doğrudan bağımlılıkları sabitler. `requirements-lock-macos-arm64.txt`, macOS ARM64 ortamının bağımlılık kaydıdır; diğer platformlar için kurulum listesi olarak kullanılmamalıdır.

### 3. Model erişimini hazırlayın

| Bileşen | Model / kaynak |
|---|---|
| Florence-2 | [Microsoft Florence-2-large-ft](https://huggingface.co/microsoft/Florence-2-large-ft) |
| Varsayılan DINOv3 | [Meta ViT-B/16 LVD](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) |
| Alternatif DINOv3 | [Meta ViT-L/16 SAT](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m) |
| EfficientLoFTR | [Resmî kaynak ve ağırlık bağlantıları](https://github.com/zju3dv/EfficientLoFTR) |

Kullanacağınız DINOv3 modelinin koşullarını model sayfasında kabul edin. Erişim onayından sonra:

```bash
hf auth login
python scripts/check_model_access.py
```

Erişim aracı alternatif modelleri de kontrol eder; kullanmadığınız SAT modelinin erişim hatası LVD kullanımını engellemez. Tokenı YAML'a veya Git'e yazmayın. `.env.example` ortam değişkenlerini açıklar; uygulama `.env` dosyasını otomatik yüklemez.

Florence ve DINOv3 dosyaları ilk kullanımda Hugging Face cache'ine indirilir. EfficientLoFTR kaynağını ve checkpoint'ini ayrıca hazırlayın:

```bash
git clone https://github.com/zju3dv/EfficientLoFTR.git /yerel/modeller/EfficientLoFTR
git -C /yerel/modeller/EfficientLoFTR checkout 07e9c1401e71e9c556b1fda9d86d060af36ba176
```

`/yerel/modeller` örnek yoldur; kendi klasörünüzle değiştirin. `eloftr_outdoor.ckpt` dosyasını [resmî ağırlık klasöründen](https://drive.google.com/drive/folders/1GOw6iVqsB-f1vmG6rNmdCcgwfB4VZ7_Q) indirin. `configs/default.yaml` içindeki ilgili alanları düzenleyin:

```yaml
models:
  eloftr_repo: /yerel/modeller/EfficientLoFTR
  eloftr_checkpoint: /yerel/modeller/eloftr_outdoor.ckpt
```

Bu alanları mevcut `models` bölümüne uygulayın; bölümün diğer alanlarını silmeyin. Alternatif olarak `ELOFTR_REPO` ve `ELOFTR_CHECKPOINT` ortam değişkenlerini kullanabilirsiniz. Alanlar boşsa `~/.cache/uav-refmatch/EfficientLoFTR` ve `~/.cache/uav-refmatch/eloftr_outdoor.ckpt` aranır (`XDG_CACHE_HOME` desteklenir).

Kaynak ve checkpoint dosyaları repoya dahil değildir. Kaynak commit'i ve model revision'ları doğrulanır; eksik model yerine başka model kullanılmaz. Model lisansları ve erişim ayrıntıları: [docs/MODELS.md](docs/MODELS.md).

## Kullanım

### Gradio arayüzü

VS Code'da proje kökünü açın. Kurulumdan sonra macOS veya Linux terminalinde
sanal ortamın çalıştırıcısını doğrudan kullanabilirsiniz.

```bash
.venv/bin/uav-refmatch ui --config configs/default.yaml
```

1. Terminalde gösterilen yerel adresi açın; varsayılan `http://127.0.0.1:7860`.
2. Video ve referans fotoğrafını seçin veya tam dosya yollarını girin.
3. Modu, cihazı ve çalışma adını kontrol edip başlatın.
4. Sonuç bölümünde kayıtları ve kareleri inceleyin; **Video Oluştur** ile etiketli videoyu üretin.

İptal, devam eden model çağrısı tamamlandığında uygulanır. Aynı anda tek model çalıştırması desteklenir. Büyük dosyalarda yerel dosya yolu kullanmak yükleme kopyası oluşturmayı önler.

### Komut satırı

```bash
uav-refmatch run --video "/veri/input_video.mp4" --reference "/veri/ref.jpg" \
  --config configs/default.yaml --mode dynamic --name "ucus01_dynamic"

# Sabit referansla çalıştırma:
uav-refmatch run --video "/veri/input_video.mp4" --reference "/veri/ref.jpg" \
  --config configs/default.yaml --mode static --name "ucus01_static"

# Kısa kurulum kontrolü için run komutuna --max-frames 3 ekleyin.
uav-refmatch report --run "runs/CALISMA_KLASORU"
uav-refmatch render --run "runs/CALISMA_KLASORU"

# Yalnız gerçekten işlenen kareleri, özgün zamanlarıyla gösteren inceleme videosu
uav-refmatch render --run "runs/CALISMA_KLASORU" --sampled-only

# Kaynak video taşındıysa aynı dosyanın yeni yolunu belirtin:
uav-refmatch render --run "runs/CALISMA_KLASORU" --video "/yeni/yol/video.mp4"
```

**Tek kullanım yapılandırması `configs/default.yaml` dosyasıdır.** CLI ve arayüz `--config` verilmediğinde çalışma dizinindeki bu dosyayı okur. Başka bir dizinden çalıştırırken `--config` ile tam yolu belirtin. Dosya bulunamazsa sessizce başka ayarlara geçilmez. YAML dosyaları birbirinden miras almaz; eksik alanlar şema varsayılanlarından tamamlanır. Arayüzde değiştirilen mod/cihaz gibi seçimler çalıştırmanın `resolved_config.yaml` dosyasında kaydedilir. YAML değişiklikleri için arayüzü yeniden başlatın.

### VS Code

Proje klasörünü açın, Python yorumlayıcısı olarak `.venv` ortamını seçin ve bütünleşik terminalde yukarıdaki komutları çalıştırın. Terminalin çalışma dizini repo kökü olmalıdır.

## Tek referansla çoklu tespit

Günlük yapılandırmada `detections.multiple: true` seçilidir. Yeni bir referans listesi
gerekmez: aynı sorguyla eşleşen farklı kutular bağımsız doğrulanır. İlk başarılı
aday diğer adayların kontrolünü durdurmaz. Aynı adayın farklı bellek kayıtlarıyla
eşleşmesi tek nesne olarak sayılır; örtüşen tekrar kutuları `detections.nms_iou`
eşiğiyle birleştirilir. Eşik bir kimlik veya doğruluk olasılığı değildir.

- Önce farklı adaylara doğrulama hakkı verilir, sonra alternatif bellek görünümleri
  değerlendirilir. `retrieval.max_geometry_pairs` tüm nesnelerin LoFTR, patch,
  döndürme ve ek bellek kontrollerinin paylaştığı **kare başına** sınırdır.
- `top_k_candidates`, aday üretim sınırı ve doğrulama bütçesi hâlâ geçerlidir.
  `proposal_diagnostics.unverified_candidate_indices` hiç doğrulama denenmeyen
  adayları gösterir; bunlar geometri tarafından reddedilmiş sayılmaz.
- Çoklu modda her işlenen karede arama ve doğrulama yapılır. `tracking.mode: propagate`
  verilse bile etkin mod `verify` olur; mevcut takip yeni nesnelerin aranmasını durdurmaz.
- Her kabul edilen nesnenin konum/görünüş ilişkisi ve bekleyen bellek onayı ayrıdır.
  `instance_id`, kabul edilen gözlemleri bağlar; kaybolduktan sonra kalıcı
  kimlik garantisi vermez. Bir nesnenin onayı başka nesnenin bekleyen kaydını tamamlamaz.
- Uzun süreli görünüş bankası bu tek sorguya aittir ve paylaşılır. `memory.capacity`
  bankanın toplam sınırıdır; `memory.max_pending: 1` çoklu modda nesne başına uygulanır.
  Yeni kayıtlar yine yalnız sonraki karelerde kullanılabilir.
- `detections.multiple: false` eski tek kutu davranışını seçer. Doğrudan `Config()`
  kullanan eski kodlarda da bu uyum varsayılanı korunur; CLI/UI günlük YAML'ı okur.

Geometri ve kimlik kabul koşulları her nesne için uygulanır. Çoklu sonuç desteği,
görünür bütün nesnelerin mutlaka bulunacağı veya geniş/yanlış adayların her zaman
eleneceği anlamına gelmez.

## Kısa süreli bağlam

Çoklu modda isteğe bağlı olarak son doğrulanmış kutu, DINOv3 görünüş vektörü,
zaman ve nesne kimliği kısa süre saklanabilir. Bu bağlam hem `static` hem `dynamic`
modda kullanılabilir; uzun süreli referans bankasından ayrıdır.

- `tracking.context_retention_sec`: son bağımsız doğrulamadan itibaren saklama
  süresi, saniye cinsinden. Günlük ayarlarda `0.5` saniyedir. `0.0` özelliği kapatır.
- `tracking.context_byte_budget`: tüm bekleyen kimliklerin toplam sayısal veri
  sınırı. Varsayılan `131072` byte (128 KiB); Python nesne/ayırıcı giderleri ve
  etkin takipçi belleği bu sayıya dahil değildir. Sınır aşılırsa en eski kayıt silinir.
- Nesne yeniden **mevcut görsel ve geometrik koşullarla kabul edildikten sonra**,
  kutu örtüşmesi ve görünüş benzerliği uygunsa eski `instance_id` kullanılabilir.
  Etkin nesnelerin ilişkileri önce korunur; eşleştirme bire birdir.
- Kayıp sırasında takipçinin görüntü ve hareket durumu bırakılır. Saklanan kutu
  aday, `FOUND` veya `TRACKED` olarak çizilmez; görünüş vektörü kimlik kapısını açmaz.
  Başarısız gözlemler saklama süresini uzatmaz. Çalıştırma hatası bağlamı temizler.
- Eksik gözlem, uzun süreli belleğin bekleyen ardışık onayını sıfırlar. Eski kimliğin
  geri gelmesi bu onayı tamamlamaz; saklanan bağlam bankaya yeni referans eklemez.

Bu özellik ilk tespiti veya reddedilen bir adayın kabulünü sağlamaz; amaç kısa
kopmalar sonrası **kimlik sürekliliğidir**. Hareket takipçisi kapalıyken de çoklu
modun kutu/görünüş ilişkisi kullanılabilir. Eski tek kutu modunda etkisi yoktur.
Benzer nesneler veya hatalı geniş kutular kalıcı fiziksel kimlik garantisi taşımaz.

`predictions.jsonl` içindeki `tracking.temporal_context`, saklama, süre dolması,
bütçe nedeniyle silme ve yeniden ilişkilendirme nedenlerini kaydeder. `summary.json`
olay sayılarını ve en yüksek sayısal veri miktarını içerir. Ek model ağırlığı veya
ek doğrulama çağrısı gerektirmez.

## Doğrulama ve bellek ayarları

- `retrieval.max_geometry_pairs`: normal eşleştirme ve döndürmelerin paylaştığı toplam LoFTR çağrı sınırı.
- `geometry.reserved_rotation_calls`: normal çiftlerin bütün bütçeyi tüketmesini önleyen döndürme payı. Yeni bir ek bütçe değildir.
- `geometry.rotation_retry_policy`: `cosine` en benzer doğrulanmamış çifte, `evidence` geometrik desteğe öncelik verir; `legacy` eski sıralamayı korur.
- `models.loftr_min_long_side`: yalnız küçük crop'ların uzun kenarı için alt çözünürlük sınırı; `0` büyütmeyi kapatır. Üst sınır `loftr_max_side` ile korunur.
- `memory.capacity`: R0 dışındaki ek kayıt kapasitesi; LoFTR çağrı sayısını artırmaz.
- `memory.use_verified_anchor`: kazanan adayın zaten hesaplanmış R0 geometrisini bellek kabulünde kullanır. Başka adayın kanıtı kullanılmaz; ek model çağrısı yapılmaz.

Geometrik kabul eşikleri ve belleğin benzerlik, kalite, tekrar ve ardışık onay kontrolleri korunur. Kayıtlardaki `anchor_geometry` bellek kararının R0 desteğini, `geometry.diagnostics` ise dönüşüm, ölçek, eşleşme sayıları ve başarısız koşulları açıklar. Ayarlar tüm nesnelerde aynı doğruluğu garanti etmez.

Normal video tüm kaynak karelerini korur; kutu çizilmeyen ara kareler işlenmemiştir.
`--sampled-only` seçeneği ara kareleri videodan çıkarır; tahmin uydurmaz veya kutu
enterpolasyonu yapmaz. Çıktısı `annotated_sampled.mp4` ve ayrı render manifestidir.
Arayüzde aynı seçenek “Yalnız işlenen karelerle inceleme videosu” kutusundadır.

## Yerel patch doğrulaması

DINOv3 CLS temsili tüm video karesinden değil, her aday crop'undan çıkarılır.
`patch_verification.enabled` açıldığında, mevcut DINOv3 ağırlıkları yerel patch
özellikleri için de kullanılır. CLS sıralaması korunur; patch ortalamasıyla değiştirilmez.

- Önce EfficientLoFTR ve affine RANSAC çalışır. Kabul edilen eşleşme yoksa kalan
  bütçede karşılıklı en yakın patch eşleşmeleri ve ölçeğe göre normalize edilmiş
  geometrik kontrol denenir. Kalan bütçe varsa döndürme denemeleri sürer.
- `retrieval.max_geometry_pairs` tüm yöntemlerin **ortak** deneme sınırıdır.
  `geometry.reserved_rotation_calls` yeniden denemelere alan ayırır; patch kontrolü
  açıldığında bu alan patch ve döndürme denemeleri arasında paylaşılır.
- `image_size` uzamsal çözünürlüğü; `min_cosine` yerel patch filtresini;
  `reprojection_fraction` aday crop köşegenine göre geometrik toleransı belirler.
  Bunlar CLS veya LoFTR güven olasılığıyla aynı ölçek değildir.
- `cache_entries` içerik anahtarlı CPU özellik önbelleğini sınırlar. Yeni model
  ağırlığı indirilmez. Her koşu kendi önbelleğiyle başlar.
- Patch doğrulaması ayrı bir kabul yoludur; CLS'nin R0 kapısına takılan bir görünüşü
  uzamsal kanıtla kabul edebilir. Semantik benzerlik aynı fiziksel nesne garantisi değildir.
- Bellek görünüşüyle patch eşleşmesi, `verified_bank_min_cosine` kimlik kapısını yine
  geçmelidir. Yalnız zamansal benzerlik bu kapıyı açmaz.
- Yalnız patch kanıtı uzun süreli belleğe alınmaz; ince yerel eşleşme kanıtı ve
  mevcut kalite/ardışıklık kontrolleri gerekir.
- `verified_pairs[].method`, `geometry.diagnostics.backend` ve `dense_matching_ms`
  hangi yöntemin ne kadar maliyetle kullanıldığını kaydeder. `dense_matching_ms`
  patch özellik çıkarımı, eşleştirme ve patch geometrisinin toplamını içerir.

## Referans belleği ve kabul kanıtı

Bellek, referans sorgusuyla doğrulanmış nesnelerin farklı görünüşlerini saklar. R0 değişmez; `memory.capacity`
R0 dışındaki kayıtların üst sınırıdır. Bu sayı, nesne sayısı veya kare başına
model çağrısı sayısı değildir. Günlük ayarlarda `admission_policy: anchor` korunur.

Günlük ayarlarda patch ile bulunan görünüşler için ek doğrulama açıktır.
Yalnız geçmiş görünüşü dayanak alan `trusted_views` seçeneği kapalıdır.

- `admission_policy: trusted_views`: kabul edilmiş bir geçmiş görünüşün **aynı
  aday üzerindeki ince LoFTR kanıtını** kullanabilir. `trusted_parent_min_cosine`,
  mevcut inlier/kalite/ardışıklık koşulları ve `max_lineage_depth` geçerlidir.
  Ebeveyni veya güvenilir kökeni olmayan bir kayıt bu yolu açamaz.
- `confirm_patch_admission: true`: R0 ile patch üzerinden doğrulanmış görünüşü
  hemen bankaya almaz. Bekleyen crop aramaya katılmaz; ardışık gözlemler arasında
  `confirmation_min_iou`, görünüş benzerliği ve ince geometrik doğrulama gerekir.
  Ek kontrol yalnız `retrieval.max_geometry_pairs` bütçesinin kalanından yapılır.
  Bu yol en az iki gözlem gerektirir. Bütçe veya kanıt yoksa kabul edilmez.

Bu seçenekler hedef ile arka planı maske ile ayırmaz. Özellikle geniş aday kutuları
ve birbirine benzeyen nesneler ayrıca değerlendirilmelidir. Daha fazla kayıt,
kendiliğinden daha fazla doğru tespit anlamına gelmez.

`memory_events.jsonl` kabul yolu, ebeveyn, köken derinliği ve ret nedenini;
`summary.json` kazanan referansları ve ek bellek doğrulama çağrılarını içerir.
`memory_verification_ms` model/geometri maliyetini, `memory_ms` banka güncellemesini
ayrı ölçer. `total_verification_calls`, tespit ve bellek doğrulama çağrılarını toplar.

## İsteğe bağlı takip ve kimlik kontrolü

`tracking.enabled: true` ile seçilen kısa süreli takipçi açılır. Takip ilk güvenilir
tespitten sonra başlar; ilk tespiti veya nesne kimliğini tek başına çözmez.
Depodaki `configs/default.yaml` MIL + `verify` modunu ve patch doğrulamasını açar.
Programatik `Config()` varsayılanında takip ve patch doğrulaması kapalıdır.
Yeni veri üzerinde değerlendirmeden genel doğruluk artışı varsayılmamalıdır.

Aşağıdaki `propagate` ve tek takip yaşam döngüsü seçenekleri yalnız tek kutu modunda
geçerlidir. Çoklu modun etkin `verify` davranışı yukarıda açıklanmıştır.

- `tracking.mode`: `verify` her işlenen kareyi bağımsız doğrular; takip yalnız konum/adayı
  ve zamansal kanıtı destekler. `propagate` aradaki karelerde ayrı `TRACKED` çıktısı üretir,
  daha az doğrulama yapar; kutu kayması ve kimlik kontrol aralığı ayrıca değerlendirilmelidir.
- `tracking.backend`: `flow` hafif optik akıştır; `mil` MIL kutusunu ek optik akış tutarlılığıyla denetler. Her ikisinde DINOv3 görünüş kontrolü uygulanır.
- Takipçi başarı bayrağı kimlik güveni değildir; iki seçenek de bağımsız kimlik doğrulamasıyla birlikte kullanılmalıdır.
- `tracking.reverify_interval_sec` kimlik kontrolü denemeleri arasındaki süre sınırıdır.
  Akış veya görünüş bozulursa bu süre beklenmeden arama/doğrulama yapılır.
- `tracking.max_unverified_sec`: başarısız bir geometrik kontrolden sonra güvenilir hareket ve
  donmuş görünüş şablonu destekliyorsa konumu koruyabilecek toplam doğrulanmamış süre.
  Günlük ayarlarda `0` ile kapalıdır. Deneysel pozitif değer kontrol aralığından kısa olamaz; her başarısız
  deneme bu süreyi yeniden başlatmaz. Kimlik çelişkisi veya hareket kaybında beklenmez.
- `tracking.identity_policy`: `anchor` R0/temporal kapısını, `verified_bank` ayrıca
  önceden kabul edilmiş gerçek bellek kaydının geometrik ve görsel kanıtını kullanır.
  `verified_bank_min_cosine` bu ek yolun benzerlik eşiğidir; tek başına tespit sağlamaz.
- `tracking.proposal_duplicate_iou`: hareket kutusunun mevcut adayla tekrar sayılma eşiği.
- `tracking.max_gap_sec` aşılırsa eski konum taşınmaz. Örnekleme aralığıyla uyumlu olmalıdır.
- Yeniden doğrulamada Florence adaylarına güvenilir hareket kutusu eklenebilir;
  toplam doğrulama denemesi bütçesi değişmez.
- `tracking.acquisition_anchor_min_cosine` ilk/yeniden edinimde R0 benzerlik kapısıdır.
  Daha yüksek değer yanlış kabulü azaltabilir, farklı görünüşleri de reddedebilir;
  kalibre edilmiş olasılık değildir.
- `FOUND` bağımsız görsel/geometrik kontrolden geçer. `TRACKED` yalnız zamansal
  konum aktarımıdır ve uzun süreli belleğe kabul edilmez. Belleğin ardışık
  doğrulaması bekliyorsa takip yerine bağımsız kontrol sürdürülür.
- `prediction.tracking.identity_checks` aday bazında R0, görünüş ve konum kanıtlarını;
  `state` alanı `SEARCHING`, `TRACKING`, `UNCERTAIN` veya `LOST` durumunu kaydeder.
  `last_verified_sec`, `last_verification_attempt_sec`, `unverified_age_sec` ve
  `verification_failure` alanları kontrol denemesini son başarılı doğrulamadan ayırır.
- İsteğe bağlı `reference.bbox_xyxy: [x1, y1, x2, y2]`, referans fotoğrafındaki
  hedefi piksel koordinatlarıyla sınırlar. `null` görüntünün tamamını kullanır.
  Bu ayar video koordinatlarını değiştirmez. İsteğe bağlı maske aynı referans kesimine uygulanır.

`tracking_ms`, hareket kestirimiyle birlikte takip kutusunun DINOv3 görünüş kontrolünü de içerir.
`tracking_array_bytes` yalnız bilinen NumPy durumunu ölçer; MIL iç tahsislerini kapsamaz.

Takip yapılandırması `static`/`dynamic` referans belleğinden bağımsızdır.
Kısa süreli görünüş şablonu yalnız yeni doğrulanmış tespitte yenilenir.
Takip/kimlik eşikleri veri üzerinde ölçülmelidir; tüm nesnelerde başarı garantisi yoktur.

## Çıktılar ve video gösterimi

Her çalışma benzersiz bir `runs/` alt klasörüne yazılır. Çıktı kökü `--output-root` ile değiştirilebilir.

| Dosya | Açıklama |
|---|---|
| `run_manifest.json` | Durum, kaynak hash'leri, model sürümleri, ortam ve Git commit'i |
| `resolved_config.yaml` | Gerçekte kullanılan tüm ayarlar |
| `predictions.jsonl` | Kare kararları, adaylar, cosine değerleri ve geometri kanıtları |
| `detections.csv` | Kabul edilen nesne başına bir satır; tespitsiz kare için bir boş kutu satırı |
| `memory_events.jsonl` | Bellek kabul, ret, bekleme ve çıkarma olayları |
| `frame_timings.csv`, `resource_usage.csv` | Aşama süreleri ve kaynak kullanımı |
| `summary.json`, `summary.html` | Çalıştırma özeti |
| `run.log` | Tanı kayıtları |
| `annotated_video.mp4`, `render_manifest.json` | İsteğe bağlı video ve çizim/zamanlama bilgileri |

`predictions.jsonl` kare başına tek kayıttır; `detections[]` o karenin tüm kabul
edilen nesnelerini içerir. Üst düzey `bbox_xyxy`, cosine ve geometri alanları eski
araçlarla uyum için yalnız birincil sonucu özetler. Çoklu sonuçları okumak için
`detections[]` kullanılmalıdır. CSV'de `instance_id`, `detection_index` ve
`detection_count` bulunur. Aynı kareye ait satırlarda kare süresi tekrarlanır;
toplam maliyet için `frame_timings.csv` kullanılmalıdır.

Özette `counts.FOUND` en az bir tespiti olan **kare** sayısıdır;
`detected_instances` tüm karelerdeki kabul edilen kutuların toplamıdır (benzersiz
fiziksel nesne sayısı değildir). `max_detections_per_frame` ve
`detection_count_distribution` çoklu sonuç dağılımını gösterir. Eski tek kutulu
kayıtlar okunabilir; eski bir videoyu tekrar çizmek geçmişte kaydedilmemiş ikinci
tespiti üretmez.

- **Yeşil:** `FOUND` olarak kabul edilen bütün nesne kutuları.
- **Mavi:** `TRACKED`; bağımsız kimlik doğrulaması yapılmadan takip edilen konum.
- **Turuncu:** aday kutuları ve kayıtlı cosine değerleri; kabul edilmiş tespit anlamına gelmez.
- Aynı kutuda yeşil tespit çizgisi turuncu aday çizgisinin üzerine çizilir.
- Yalnız işlenmiş kaynak karelere çizim yapılır. Ara karelere kutu taşınmaz; bu yüzden kutular kesikli görünebilir.
- Video üretimi modelleri tekrar çalıştırmaz; kaynak PTS zamanlamasını korur, ses eklemez.
- Kısmi veya iptal edilmiş çalıştırmaların videosu son işlenmiş karede biter.
- Eski kayıtlar aday bilgisi içermiyorsa aday kutusu veya skor uydurulmaz.

Ham video, referans fotoğrafı ve model ağırlıkları sonuç klasörüne kopyalanmaz. Kaynak yollarının yerel erişim kaydı `~/.cache/uav-refmatch/sources/` altında tutulur. Kaynak taşındığında yeni yolun hash'i doğrulanır.

## İsteğe bağlı referans maskesi

EdgeTAM, referanstaki nesneyi arka plandan ayırmak için **bir kez** çalıştırılabilir.
Bu araç video takibi başlatmaz. Günlük ayarlarda kayıtlı maske yoksa video
işlenirken EdgeTAM yüklenmez.

```bash
uav-refmatch prepare-mask --reference /tam/yol/reference.jpg \
  --box 20 30 500 400 --device mps \
  --output experiments/reference_masks/ornek
```

Kutu koordinatları örnektir; kendi fotoğrafınızdaki hedefin `x1 y1 x2 y2`
koordinatlarını kullanın. İsteğe bağlı, tekrarlanabilir `--positive x y` ve
`--negative x y` işaretleri maskeyi yönlendirir. CPU/CUDA için `--device` değiştirilebilir.
İlk kullanım ağırlıkları indirir; sonrasında `--local-files-only` kullanılabilir.

Araç üç `mask_N.png`, renkli `review_N.jpg` önizlemeleri ve model sürümü, kaynak
SHA256, maskelerin SHA256 ve süre bilgisini içeren `manifest.json` üretir.
Önizlemeyi kontrol ederek nesneyi doğru kapsayan maskeyi seçin; yüksek maske
kalite skoru nesnenin doğru kimlikte olduğunu göstermez. Var olan çıktı klasörü
üzerine yazılmaz. PNG maskesi, **orijinal referans fotoğrafıyla aynı boyutta**,
tek kanallı ve 0/255 (veya 0/1) olmalıdır. `reference.bbox_xyxy` varsa aynı kesim
maskeye de uygulanır; siyah bölge arka plan, beyaz bölge nesnedir.

`configs/default.yaml` içindeki mevcut bölümlere seçilen yolu girin:

```yaml
reference:
  mask_path: /tam/yol/mask_1.png
  bbox_xyxy: null
memory:
  require_foreground_anchor: false
```

Yalnız maske yolu verildiğinde (`object_support.mode: "off"`) R0 eşleşmelerinin
nesne üzerindeki desteği ayrıca ölçülür; **tespit kararı değişmez**. `verified_pairs[].geometry.diagnostics.reference_foreground`
alanı ve özette `reference_foreground_audit` bu ölçümleri içerir. Ek model çağrısı
yapılmaz; aynı eşleşmelerde ikinci bir geometri kontrolü çalışır. Bunlar doğruluk
etiketi değil, tanılama bilgileridir.

`memory.require_foreground_anchor: true` seçilirse yeni bellek kaydı ayrıca
aynı adayın maskeli R0 **EfficientLoFTR** kanıtını ve mevcut bellek geometri
eşiklerini karşılamalıdır. Kanıt eksikse veya bütçe nedeniyle R0 denenmediyse
kayıt alınmaz (`REJECTED_FOREGROUND`). Kazanan başka bellek kaydı olsa bile aynı
adayın R0 kanıtı kullanılabilir; başka adayın kanıtı kullanılamaz. Bu muhafazakâr
koruma görünüş bankasının büyümesini sınırlayabilir ve varsayılan olarak kapalıdır.
Eşleşmeler maske dışında kaldığı için geometrik doğrulamadan silinmez.

Model: [EdgeTAM resmî projesi](https://github.com/facebookresearch/EdgeTAM),
[kullanılan Transformers dönüşümü](https://huggingface.co/yonigozlan/EdgeTAM-hf).
Sabit model sürümü kodda kayıtlıdır; mevcut Transformers/timm bağımlılıkları kullanılır.

## İsteğe bağlı nesne ve arka plan kontrolü

Geniş bir kutunun geometrisi doğrulansa bile eşleşmeler arka plana ait olabilir.
`object_support`, mevcut kabul koşullarını geçen adayları ayrıca değerlendiren
bir kontroldür. İlk referansın maskeli DINOv3 patch temsilini ve arka plan
temsilini bir kez çıkarır. Seçilen video adaylarında EdgeTAM maskesi üretir;
adayın maske içi temsilinin referans nesnesine mi, referans arka planına mı
daha çok benzediğini karşılaştırır. İnce yapılar için patch'in maske tarafından
kaplanan oranı kullanılır; yalnız patch merkezine bakılmaz.

Günlük ayar `object_support.mode: auto` yalnızca gözden geçirilmiş maskeleri kullanır.
Önce referans maskesini yukarıdaki araçla hazırlayıp görsel olarak kontrol edin.
Maske, `reference.bbox_xyxy` kesiminden sonra da hem nesne hem arka plan içermelidir;
tamamen beyaz/siyah maske bu karşılaştırmayı sağlayamaz.

Onayladığınız ikili maskeyi proje kökündeki `reference_masks/<SHA256>.png` yoluna
kaydedin. Dosya adında **orijinal referans fotoğrafının** SHA256 değerini kullanın.
Bu değer maske hazırlama kaydında bulunur. `reviewed_masks_dir` yolu YAML dosyasına
göre çözülür. Fotoğraf içeriği değişirse eski maske otomatik seçilmez.

Elle kontrol için mevcut `configs/default.yaml` bölümlerini aşağıdaki gibi düzenleyebilirsiniz.

```yaml
reference:
  mask_path: /tam/yol/denetlenmis_maske.png
  bbox_xyxy: null
object_support:
  mode: audit
  max_candidates: 2
  max_extra_ms: 500.0
memory:
  require_object_support: false
```

- **`auto` (günlük ayar)** açıkça belirtilen `reference.mask_path` dosyasına öncelik verir.
  Aksi halde fotoğrafın SHA256 değeriyle eşleşen bir maske arar. Maske bulunursa
  `filter` ve bellek için nesne desteği zorunluluğu açılır. Bulunmazsa `"off"` ile
  devam edilir. Etkin ayarlar her çalıştırmanın `resolved_config.yaml` dosyasına yazılır.
- **`"off"`:** ek segmentasyon modeli yüklenmez, aday kontrolü yapılmaz.
  YAML'da `off` değerini tırnak içinde yazın.
- **`audit`:** ek kanıtları ve maliyeti kaydeder; tespit kabulünü değiştirmez.
  Bellek koruması da kapalıysa bellek kabul koşulları değişmez.
- **`filter`:** mevcut koşullara ek olarak nesne benzerliğinin arka plan
  benzerliğinden büyük olmasını ister. Pozitif fark tek başına kimlik doğrulamaz;
  önceki benzerlik, geometri ve kimlik kontrolleri korunur. Bu kural kalibre edilmiş
  doğruluk olasılığı değildir ve yeni verilerde değerlendirilmelidir.
- **`memory.require_object_support: true`:** belleğe alınacak aynı adayın başarılı
  nesne desteğini de zorunlu tutar. `audit` veya `filter` gerektirir. Mevcut bellek
  kalite, köken, geometri ve ardışık onay koşullarının yerine geçmez.

`max_candidates`, **kare başına** ek kontrol sayısıdır; tek nesne sınırlaması değildir.
Her bağımsız aday ayrı kontrol edilir. `max_extra_ms`, bu aşamada yeni bir aday
işlemine başlamanın süre sınırıdır; devam eden aday işlemi sınırı aşabilir.
Günlük `auto` modunda `keep_verified_on_budget` açılır. Yalnızca ek kontrol
bütçesi tükendiği için incelenemeyen doğrulanmış kutular korunur, belleğe alınmaz.
Arka plan olarak değerlendirilen aday elenir. Elle seçilen `filter` modunda
`keep_verified_on_budget` varsayılan olarak kapalıdır ve incelenemeyen aday da
elenir. Takip açıksa `tracking.mode: verify` kullanın.

EdgeTAM en yüksek maske kalite skoruyla alternatif seçer; hedef benzerliğiyle
en uygun görünen maskeyi seçerek kendi kanıtını güçlendirmez. DINOv3 patch
özellikleri varsa önbellekten paylaşılır; yoksa ek çıkarım maliyeti kaydedilir.
Her adaydan sonra EdgeTAM görüntü özellikleri bırakılır; zamansal maske belleği
ve ek LoFTR/RANSAC çağrısı başlatılmaz. Model ağırlıkları çalışma boyunca yüklüdür.

`predictions.jsonl` içindeki `object_support.candidates`, iki benzerliği,
farklarını, maske kalite skorunu, bütçe/ret nedenini ve aşama sürelerini içerir.
`object_support_ms` toplam ek süreyi; özet ise segmentasyon ve ek uzamsal model
çağrılarını gösterir. Başlangıç/model ısınması manifestte ayrı kaydedilir.
`suggested_bbox_xyxy` ve `mask_box_agreement` yalnız tanılama içindir: tespit
kutuları otomatik daraltılmaz. Maske desteği, kutunun sıkılığını veya bütün görünür
hedeflerin bulunmasını garanti etmez; önceki aşamalarda elenen adayları kurtarmaz.

## Proje yapısı

```text
configs/default.yaml       Kullanım yapılandırması
src/uav_refmatch/
  core/                    Tipler, protokoller ve çalışma ortamı
  data/                    Video okuma ve kare örnekleme
  proposals/               Florence-2 ve kutu hazırlama
  features/                DINOv3 temsilleri
  matching/                Retrieval, EfficientLoFTR ve yönelim
  segmentation/            EdgeTAM, maske özellikleri ve bütçeli nesne desteği
  geometry/                RANSAC doğrulama
  decision/                Tespit kararı
  memory/                  Statik/dinamik referans belleği
  tracking/                Hareket takibi ve takip yaşam döngüsü
  evaluation/              Süre ve kaynak ölçümü
  outputs/                 Kayıt, rapor ve video çizimi
  pipeline.py              Ortak işlem hattı
  service.py, worker.py     Yaşam döngüsü, süreç ve iptal yönetimi
  cli.py, ui.py             Komut satırı ve Gradio
scripts/                   Kurulum ve erişim kontrol araçları
tests/                     Uygulama birim ve entegrasyon testleri
docs/                      Model ve lisans bilgileri
ui/                        İsteğe bağlı Python arayüz giriş noktası
experiments/               Yalnız yerel deneyler; Git dışında
runs/                      Yerel uygulama çıktıları; Git dışında
```

`experiments/` klonlanan depoda bulunmaz. Yerel deney ayarları, ölçümler, analizler ve yardımcı araçlar burada tutulur; CI/CD kapsamına girmez. Uygulama testleri ise kaynak kodla birlikte korunur. Deneyler için `--output-root experiments/runs` kullanılabilir. Geçmiş bir uygulama sürümüne dönmek için yalnız YAML değil, ilgili Git commit'i de gereklidir.

## Geliştirme ve test

```bash
python -m pytest -q
ruff check src tests ui scripts
ruff format --check src tests ui scripts
python -m pip check
```

Gerçek model entegrasyon testleri varsayılan olarak atlanır. Modeller ve erişimler hazırsa macOS/Linux üzerinde açıkça çalıştırılabilir:

```bash
UAV_REAL_MODELS=1 python -m pytest tests/test_integration.py -v
```

Bu testler model bağlantılarını doğrular; nesne tespit doğruluğu deneyi değildir. `FOUND` sayısı tek başına precision/recall göstermez. Küçük, örtülmüş, az dokulu nesneler ve sert bakış açısı değişimleri başarısızlığa yol açabilir. İşlem hattı bu durumlarda doğrulanmamış bir tespit üretmek yerine `NOT_FOUND` döndürebilir.
