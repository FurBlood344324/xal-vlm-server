# xal-vlm-server

X-AnyLabeling için **toplu otomatik etiketleme sunucusu**: WeVisOne-VL-4B bellekte hazır bir vLLM'de durur.
İstemcide `Ctrl+B` klasörün tamamını tek istekte gönderir, sunucu hepsini toplu koşar, her görüntünün yanına
X-AnyLabeling `.json`'u yazılır.

- **Bir dataset = bir profil** (`profiles/<id>.yaml`): istemde sorulacak ifadeler, dönecek sınıflar, çelişki kuralları.
  Profiller istemcide **görev menüsünde** seçilir. Hepsi aynı vLLM'i kullanır, profil eklemek ek GPU belleği istemez.
- Ölçüm (24 GB RTX 3090, bf16): klasör yükleme ~8 s, sonra ~0,27 s/görüntü. Model sunucu açılışında bir kez (~1 dk) yüklenir.

```
server/      Dockerfile, model (wevisone_batch.py), saf mantık (vlm_core.py), model ve sunucu ayarları
profiles/    dataset profilleri; _template.yaml şablon (okunmaz)
client/      istemci yaması, ~/.xanylabelingrc şablonu
deploy/      run.sh (konteyneri kur/başlat), .env.example
tests/       çevrimdışı testler (GPU gerekmez)
```

## 1. Sunucu

Gerekenler: NVIDIA GPU (≥24 GB; daha küçük kartta `gpu_memory_utilization` ve `chunk` küçült), NVIDIA sürücüsü,
Docker + NVIDIA Container Toolkit. Windows'ta Docker WSL2 üzerinden; komutlar WSL kabuğunda koşar.

**Ağırlıklar (bir kez):** `vlm-models` volume'üne indirilir, imaja girmez.
```bash
docker volume create vlm-models
docker run --rm -v vlm-models:/models python:3.11-slim bash -c \
  "pip install -q huggingface_hub && hf download tencent/WeVisOne-VL-4B \
   --revision 6b44a45873b4bbc7dca383922504430dc60eca23 --local-dir /models/WeVisOne-VL-4B"
```

**Kur ve başlat (sunucunun kendisinde):** komut, Docker ve GPU'nun olduğu makinede koşar.
```bash
# Linux
BUILD=1 deploy/run.sh                   # .env yoksa anahtarı gizli sorar; imajı kurar, başlatır (GPU 0, port 8000)
```
```powershell
# Windows (Docker Desktop, PowerShell)
powershell -ExecutionPolicy Bypass -File deploy\run.ps1 -Build
```
Seçenekler: GPU, port, profil klasörü, imaj adı (`GPU=1 PORT=8001 deploy/run.sh` · `run.ps1 -Gpu 1 -Port 8001
-ProfilesDir D:\profiller -Image xal-vlm-server:0.2`). Konteyner `--restart unless-stopped` ile çalışır; Docker
açılınca kendisi kalkar. Hazır olduğunu görmek için: `docker logs -f xal-vlm-server` → `wevisone_batch loaded`.

**ssh ile kurulum (istemci makinesinden, tek seferde):** repo sunucuya arşivle kopyalanır (sunucuda GitHub girişi
gerekmez), anahtar ssh borusundan girer (komut satırına ve geçmişe yazılmaz). `.env` zaten varsa anahtar okunmaz.
```bash
# Windows sunucu (ssh varsayılan kabuğu cmd; yol ev dizinine göre)
git archive HEAD | ssh <sunucu> "(if not exist Desktop\VLM\xal-vlm-server mkdir Desktop\VLM\xal-vlm-server) & tar -xf - -C Desktop\VLM\xal-vlm-server"
cat <anahtar-dosyası> | ssh <sunucu> "powershell -NoProfile -ExecutionPolicy Bypass -File Desktop\VLM\xal-vlm-server\deploy\run.ps1 -ApiKeyStdin -Build"

# Linux sunucu
git archive HEAD | ssh <sunucu> "mkdir -p xal-vlm-server && tar -x -C xal-vlm-server"
cat <anahtar-dosyası> | ssh <sunucu> "BUILD=1 xal-vlm-server/deploy/run.sh"

# izleme
ssh <sunucu> "docker logs -f xal-vlm-server"
```
Windows'ta ssh oturumunda Docker Desktop'ın kimlik deposu "Belirtilen oturum yok" hatası verebilir (imaj çekerken).
O durumda boş kimlik yardımcılı ayrı bir docker config'i saran bir `.cmd` yaz ve `-Docker <yol>` ile ver
(ya da `DOCKER_CMD` ortam değişkeni). Güncelleme: aynı iki satır (yeni arşiv + `-Build`).

**Ağ:** istemci başka makinedeyse sunucuda `PORT` TCP olarak açılmalı (Windows: Güvenlik Duvarı → Gelen kural).
Mümkünse kuralı yalnız istemci IP'lerine kısıtla.

**Kontrol:** `curl -s -H "Token: <anahtar>" http://<sunucu>:8000/v1/models` → `wevisone_batch` ve profil listesi.

## 2. İstemci

X-AnyLabeling **4.3.4** (yama bu sürüme göre). CPU kurulumu yeterli; çıkarım sunucuda.

**Linux (pyenv):**
```bash
pyenv virtualenv 3.11 xanylabeling
~/.pyenv/versions/xanylabeling/bin/pip install "x-anylabeling-cvhub[cpu]==4.3.4"
ln -sf ~/.pyenv/versions/xanylabeling/bin/xanylabeling ~/.local/bin/xanylabeling
~/.pyenv/versions/xanylabeling/bin/python client/patch_client_autosession.py
```
İstemciyi kendi ortamına kur: paket `opencv-contrib-python-headless` getirir, başka bir ortamdaki `cv2`'yi bozabilir.

**Windows:** Python 3.11 ile aynı adımlar (`py -3.11 -m venv xal`, `xal\Scripts\pip install ...`, yama
`xal\Scripts\python client\patch_client_autosession.py`). Hazır `.exe` sürümüne yama uygulanamaz.
*(Windows istemcisi henüz denenmedi.)*

**Bağlantı:** `client/xanylabelingrc.template`'teki bloğu `~/.xanylabelingrc` (Windows: `%USERPROFILE%\.xanylabelingrc`)
içine koy, `<...>` alanlarını doldur. İstemciyi kapatıp aç.

**Kullanım:** Otomatik etiketleme → Remote-Server → *WeVisOne-VL toplu (vLLM)* → görev menüsünden profil →
klasörü aç → `Ctrl+B`. Yama sayesinde önce Gönder'e basmak gerekmez; klasör ya da profil değişince oturum kendisi
yenilenir. İstemci paketi yeniden kurulursa yamayı tekrar çalıştır (idempotent).

## 3. Yeni dataset (profil)

1. `cp profiles/_template.yaml profiles/<id>.yaml`, alanları doldur (açıklamalar dosyada).
2. Sunucu dosya değişikliğini kendisi okur; bozuk profil varsa logda hata yazar ve öncekiyle devam eder.
3. İstemcide modeli yeniden seç: görev menüsünde yeni profil görünür.
4. Birkaç doğrulanmış görüntüyle sonucu puanla; `label_map` ifadeleri sonucu belirgin değiştirir.

## Test

```bash
uvx --with pyyaml pytest tests -q
```
