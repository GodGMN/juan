ARG JUAN_HIP_IMAGE=juan:hip
FROM ${JUAN_HIP_IMAGE} AS kernels
USER root
RUN apt-get -o Dir::Etc::sourcelist=/etc/apt/sources.list.d/rocm.list -o Dir::Etc::sourceparts=- update && apt-get install -y --no-install-recommends hipblas-dev hipcub-dev rocprim-dev && rm -rf /var/lib/apt/lists/*
COPY --from=tintero /src /tintero/src
COPY --from=tintero /include /tintero/include
COPY build-hip.sh parallel.patch joint.hpp image.hpp prefill.cpp /src/
RUN bash /src/build-hip.sh /tintero /build

FROM ${JUAN_HIP_IMAGE}
USER root
RUN apt-get -o Dir::Etc::sourcelist=/etc/apt/sources.list.d/rocm.list -o Dir::Etc::sourceparts=- update && apt-get install -y --no-install-recommends hipblas && rm -rf /var/lib/apt/lists/*
COPY --from=kernels /build/libjuan_qwen4_hip.so /app/target/
COPY --from=tintero /LICENSE /app/LICENSE.tintero
COPY tokenizer.py start.sh /app/qwen4/
ENV JUAN_QWEN4_GGUF=/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
    TINTERO_QWEN4_PREFIX=1 TINTERO_QWEN4_ELASTIC=0 TINTERO_QWEN4_PLE_HOST_MIB=0 \
    TINTERO_QWEN4_PLE_READ_AHEAD=0 TINTERO_QWEN4_PLE_ROW_CACHE=1
USER 10001:10001
ENTRYPOINT ["sh", "/app/qwen4/start.sh"]
