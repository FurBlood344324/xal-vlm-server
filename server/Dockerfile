# X-AnyLabeling-Server + WeVisOne-VL toplu modeli (vLLM). Build context: repo kökü.
#   docker build -f server/Dockerfile -t xal-vlm-server:<sürüm> .
ARG VLLM_IMAGE=vllm/vllm-openai:v0.23.0
FROM ${VLLM_IMAGE}

# Sunucu kaynağı sabit commit'e iğnelenir (upstream değişince imaj sessizce değişmesin)
ARG XAL_SERVER_REF=978a7af
RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN git clone https://github.com/CVHub520/X-AnyLabeling-Server /opt/xal \
    && git -C /opt/xal checkout ${XAL_SERVER_REF}
WORKDIR /opt/xal
# Yalnız çekirdek bağımlılıklar; vLLM/torch/transformers taban imajdan gelir.
RUN pip install --no-cache-dir -e .

COPY server/vlm_core.py server/wevisone_batch.py /opt/xal/app/models/
COPY server/wevisone_batch.yaml /opt/xal/configs/auto_labeling/wevisone_batch.yaml
COPY server/server.yaml /opt/xal/cfg/server.yaml
RUN printf 'enabled_models:\n  - wevisone_batch\n' > /opt/xal/cfg/models.yaml
# Profiller imaja varsayılan olarak girer; çalışırken /opt/xal/profiles volume ile değiştirilir.
COPY profiles/ /opt/xal/profiles/

EXPOSE 8000
ENTRYPOINT ["x-anylabeling-server", "--config", "/opt/xal/cfg/server.yaml", "--models-config", "/opt/xal/cfg/models.yaml"]
