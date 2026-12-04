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

**Kur ve başlat:**
```bash
git clone <bu repo> && cd xal-vlm-server
cp deploy/.env.example deploy/.env      # XANYLABELING_API_KEY doldur (openssl rand -hex 24)
BUILD=1 deploy/run.sh                   # imajı kurar, konteyneri başlatır (GPU 0, port 8000)
docker logs -f xal-vlm-server           # "wevisone_batch loaded" görünce hazır
```
Seçenekler: `GPU=1`, `PORT=8001`, `PROFILES_DIR=/baska/klasor`, `IMAGE=xal-vlm-server:0.2`. Konteyner
`--restart unless-stopped` ile çalışır; Docker açılınca kendisi kalkar. Güncelleme: `git pull && BUILD=1 deploy/run.sh`.

**Windows (Docker Desktop, PowerShell, elle):** `run.sh` bash ister; Windows'ta aynı adımlar doğrudan:
```powershell
cd $HOME\Desktop\VLM\xal-vlm-server            # repo burada (git clone ya da kopya)
copy deploy\.env.example deploy\.env; notepad deploy\.env
docker build -f server\Dockerfile -t xal-vlm-server:0.1 .
docker rm -f xal-vlm-server
docker run -d --name xal-vlm-server --restart unless-stopped --gpus all -e CUDA_VISIBLE_DEVICES=0 `
  -e HF_HUB_OFFLINE=1 -e HF_HOME=/models/hf --env-file deploy\.env `
  -v vlm-models:/models:ro -v "${PWD}\profiles:/opt/xal/profiles:ro" -p 8000:8000 xal-vlm-server:0.1
docker logs -f xal-vlm-server
```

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
