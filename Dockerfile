FROM debian:bookworm-slim AS base
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl && rm -rf /var/lib/apt/lists/*

FROM base AS build
RUN apt-get update && apt-get install -y --no-install-recommends git gcc libc6-dev clang-19 lld-19
ARG TARGETARCH
RUN set -eu; case "$TARGETARCH" in \
 amd64) arch=x86_64; sha=1ed9c1a22f26a5de04901a0cd2ac4e5dc86fc74dc1151231d30cc01f88a1b9c8 ;; \
 arm64) arch=arm64; sha=248d179c4d42c238a05ab8508b5de2c9ee32782290532274e8056393e46d1e90 ;; \
 *) exit 1 ;; esac; \
 curl -fLsS --retry 3 "https://github.com/anomalyco/blood/releases/download/v0.0.19/blood-0.0.19-linux-${arch}.tar.gz" -o /tmp/blood.tgz && \
 echo "$sha  /tmp/blood.tgz" | sha256sum -c - && mkdir /opt/blood && tar xzf /tmp/blood.tgz -C /opt/blood
ENV PATH="/opt/blood:/usr/lib/llvm-19/bin:${PATH}"
WORKDIR /src
COPY package.blood package.lock ./
RUN blood pkg fetch
ENV BLOOD_CC=/usr/bin/clang-19
COPY src/ src/
RUN blood check && blood --frozen build juan.main -o /juan

FROM base AS runtime
WORKDIR /app
COPY --from=build /juan /app/juan
COPY config/ config/
COPY setup/serve.sh /app/
RUN mkdir /models && chown 10001:10001 /models
USER 10001:10001
ARG JUAN_HF_REPO=""
ARG JUAN_HF_REVISION=main
ENV JUAN_HF_REPO=${JUAN_HF_REPO} JUAN_HF_REVISION=${JUAN_HF_REVISION}
ENV JUAN_BIND=0.0.0.0 JUAN_DIR=/models JUAN_CALIBRATION=config/calibration_4b_v4.json JUAN_MODEL=juan-4b-v4
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=10s --retries=12 --start-period=10m CMD curl -fsS http://127.0.0.1:${JUAN_PORT:-8080}/health || exit 1
ENTRYPOINT ["/app/juan"]

FROM nvidia/cuda:12.8.1-devel-ubuntu22.04 AS cuda-build
WORKDIR /src
COPY cuda/ cuda/
RUN ./cuda/build.sh

FROM runtime AS gpu
COPY --from=cuda-build /src/target/libjuan_cuda*.so /app/
COPY --from=cuda-build /usr/local/cuda/lib64/libcublas.so.12 /app/libcublas.so.12
COPY --from=cuda-build /usr/local/cuda/lib64/libcublasLt.so.12 /app/libcublasLt.so.12
ENV LD_LIBRARY_PATH=/app:/usr/local/nvidia/lib64 JUAN_BACKEND=auto NVIDIA_DRIVER_CAPABILITIES=compute,utility

FROM rocm/dev-ubuntu-24.04:7.2 AS hip-base
RUN apt-get -o Dir::Etc::sourcelist=/etc/apt/sources.list.d/rocm.list -o Dir::Etc::sourceparts=- update && apt-get install -y --no-install-recommends rocblas-dev && rm -rf /var/lib/apt/lists/*
FROM hip-base AS hip
WORKDIR /app
COPY cuda/ cuda/
RUN ./cuda/build.sh hip && mkdir /models && chown 10001:10001 /models
COPY --from=build /juan /app/juan
COPY config/ config/
COPY setup/serve.sh /app/
ENV LD_LIBRARY_PATH=/app/target:/opt/rocm/lib JUAN_BACKEND=hip JUAN_BIND=0.0.0.0 JUAN_DIR=/models
USER 10001:10001
EXPOSE 8080
HEALTHCHECK --start-period=10m CMD curl -fsS http://127.0.0.1:8080/health || exit 1
ENTRYPOINT ["/app/juan"]

FROM nvidia/cuda:12.8.1-devel-ubuntu22.04 AS mega-build
RUN apt-get update && apt-get install -y --no-install-recommends patch
COPY --from=tintero /src /tintero/src
COPY qwen4/ /build/
RUN LIBRARY_PATH=/usr/local/cuda/lib64/stubs bash /build/build-cuda.sh /tintero /out

FROM runtime AS mega
COPY --from=mega-build /out/libjuan_qwen4_cuda.so /app/
COPY --from=mega-build /usr/local/cuda/lib64/libcublas.so.12 /app/libcublas.so.12
COPY --from=mega-build /usr/local/cuda/lib64/libcublasLt.so.12 /app/libcublasLt.so.12
COPY --from=tintero /LICENSE /app/LICENSE.tintero
ENV LD_LIBRARY_PATH=/app:/usr/local/nvidia/lib64 NVIDIA_DRIVER_CAPABILITIES=compute,utility

FROM hip-base AS mega-hip-base
RUN apt-get -o Dir::Etc::sourcelist=/etc/apt/sources.list.d/rocm.list -o Dir::Etc::sourceparts=- update && apt-get install -y --no-install-recommends hipblas && rm -rf /var/lib/apt/lists/*

FROM mega-hip-base AS mega-hip-build
RUN apt-get -o Dir::Etc::sourcelist=/etc/apt/sources.list.d/rocm.list -o Dir::Etc::sourceparts=- update && apt-get install -y --no-install-recommends hipblas-dev hipcub-dev rocprim-dev && rm -rf /var/lib/apt/lists/*
COPY --from=tintero /src /tintero/src
COPY --from=tintero /include /tintero/include
COPY qwen4/build-hip.sh qwen4/parallel.patch qwen4/joint.hpp qwen4/image.hpp qwen4/prefill.cpp /build/
ARG JUAN_HIP_ARCH=gfx1151
RUN bash /build/build-hip.sh /tintero /out

FROM mega-hip-base AS mega-hip
WORKDIR /app
COPY --from=build /juan /app/juan
COPY --from=mega-hip-build /out/libjuan_qwen4_hip.so /app/target/
COPY --from=tintero /LICENSE /app/LICENSE.tintero
COPY setup/serve.sh /app/
ENV LD_LIBRARY_PATH=/app/target:/opt/rocm/lib JUAN_BACKEND=hip JUAN_BIND=0.0.0.0
USER 10001:10001
EXPOSE 8080
HEALTHCHECK --start-period=10m CMD curl -fsS http://127.0.0.1:8080/health || exit 1
ENTRYPOINT ["sh", "/app/serve.sh"]

FROM runtime AS cpu
