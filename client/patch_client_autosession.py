"""X-AnyLabeling istemci yaması (4.3.4): Ctrl+B video toplu modunu tek tuşa indirir.

Yamasız:
  - Ctrl+B'den önce metin kutusu dolu bir Gönder şart; yoksa "No video session initialized" deyip sessizce çıkar.
  - Klasör değişince Ctrl+B eski klasörün karelerini yürütür (listeyi yalnız Gönder yolu kontrol ediyor).
  - Seçili görev (profil) video uçlarına gitmez; sunucu hangi dataset profilini kullanacağını bilemez.
Yamalı:
  - Ctrl+B oturum yoksa, klasör ya da görev değiştiyse açık görüntüyle oturumu kendisi açar, sonra toplu koşar.
  - Video istemine params.current_task eklenir.

Kullanım (istemcinin kendi python'uyla; idempotent, paket yeniden kurulunca tekrar çalıştır):
  <istemci-python> client/patch_client_autosession.py
"""
import os
from pathlib import Path

import anylabeling
import anylabeling.services.auto_labeling.remote_server as rs

MARK = "# [yama v2] otomatik video oturumu"
p = Path(rs.__file__)
src = p.read_text(encoding="utf-8")
if MARK in src:
    print(f"zaten yamalı: {p}")
    raise SystemExit(0)

# v1 yaması (görev yok) varsa önce geri al
V1 = '''        # [yama] otomatik video oturumu: oturum yoksa ya da klasör değiştiyse Ctrl+B kendisi açar
        _w = getattr(self, "_widget", None)
        _list = getattr(_w, "image_list", []) if _w else []
        if _w and getattr(_w, "filename", None) and (
            not self.video_session_id or self.video_session_image_list != _list
        ):
            logger.info("Video session missing or stale, initializing automatically")
            self._handle_video_prompt(_w.filename, "auto")
'''
src = src.replace(V1, "")

PATCHES = [
    (  # 1) Ctrl+B: oturumu kendisi aç / tazele
        '''        """Handle video propagation using SSE streaming."""
        if not self.video_session_id:
''',
        '''        """Handle video propagation using SSE streaming."""
        ''' + MARK + ''': oturum yoksa, klasör ya da görev değiştiyse Ctrl+B kendisi açar
        _w = getattr(self, "_widget", None)
        _list = getattr(_w, "image_list", []) if _w else []
        if _w and getattr(_w, "filename", None) and (
            not self.video_session_id
            or self.video_session_image_list != _list
            or getattr(self, "_yama_task", None) != self.current_task
        ):
            logger.info("Video session missing or stale, initializing automatically")
            self._handle_video_prompt(_w.filename, "auto")
            self._yama_task = self.current_task
        if not self.video_session_id:
''',
    ),
    (  # 2) metin istemine seçili görevi ekle
        '''                    "text_prompt": text_prompt.rstrip("."),
                    "frame_index": current_index,
                    "params": {
                        "conf_threshold": self.conf_threshold,
                        "epsilon_factor": self.epsilon_factor,
                    },
''',
        '''                    "text_prompt": text_prompt.rstrip("."),
                    "frame_index": current_index,
                    "params": {
                        "conf_threshold": self.conf_threshold,
                        "epsilon_factor": self.epsilon_factor,
                        "current_task": self.current_task,  # [yama v2]
                    },
''',
    ),
]
for old, new in PATCHES:
    assert src.count(old) == 1, f"yama noktası bulunamadı (istemci {anylabeling.__version__}, beklenen 4.3.4)"
    src = src.replace(old, new)

# uv paketleri önbellekten sabit bağla (hardlink) kurar: yerinde yazmak önbelleği ve diğer ortamları da değiştirir.
# Yeni dosyaya yazıp os.replace ile bağı kopar; yalnız bu ortam değişir.
tmp = p.with_suffix(".py.yama")
tmp.write_text(src, encoding="utf-8")
os.replace(tmp, p)
print(f"yamalandı: {p}")
