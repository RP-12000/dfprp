# dfprp worker image for SaladCloud (any NVIDIA GPU). Build from the repository root:
#   docker build -f salad/Dockerfile -t dfprp-salad .
# GitHub builds and publishes it as ghcr.io/rp-12000/dfprp-salad (.github/workflows/salad-image.yml).
#
# dfprp compiles its kernels at run time with NVRTC for the card it finds. NVRTC 12.8 knows every NVIDIA GPU up to
# the RTX 50 series; a host driver too old for its PTX makes the CUDA self-test fail, and the worker then uses NVIDIA's
# OpenCL driver instead (same results; CUDA was not faster than OpenCL on a T4).
ARG CUDA=12.8.1

# the devel image has g++, the CUDA headers, NVRTC, the libcuda stub and the OpenCL headers + loader
FROM nvidia/cuda:${CUDA}-devel-ubuntu22.04 AS build
WORKDIR /src
COPY dfprp.cpp dfprp.cl gpu_backend.h logline.h ./
# libcuda comes from the host driver at run time (the stub's SONAME is libcuda.so.1); libnvrtc ships in the image
RUN g++ -O2 -std=c++17 -DCL_USE_DEPRECATED_OPENCL_1_1_APIS -DCL_USE_DEPRECATED_OPENCL_1_2_APIS -DDFPRP_CUDA \
      -I/usr/local/cuda/include dfprp.cpp -o dfprp -L/usr/local/cuda/lib64 -lOpenCL \
      /usr/local/cuda/lib64/libnvrtc.so /usr/local/cuda/lib64/stubs/libcuda.so -Wl,-rpath,/opt/dfprp/lib \
    && mkdir -p /out/lib && cp dfprp dfprp.cl /out/ \
    && cp -a /usr/local/cuda/lib64/libnvrtc.so.* /usr/local/cuda/lib64/libnvrtc-builtins.so.* /out/lib/
# BENCH ONLY (branch bench-linepass): the patched dfprp from bench/new, same flags, into /opt/dfprp/new/
COPY bench/new/dfprp.cpp bench/new/dfprp.cl /src/new/
RUN cp gpu_backend.h logline.h new/ && cd new \
    && g++ -O2 -std=c++17 -DCL_USE_DEPRECATED_OPENCL_1_1_APIS -DCL_USE_DEPRECATED_OPENCL_1_2_APIS -DDFPRP_CUDA \
      -I/usr/local/cuda/include dfprp.cpp -o dfprp -L/usr/local/cuda/lib64 -lOpenCL \
      /usr/local/cuda/lib64/libnvrtc.so /usr/local/cuda/lib64/stubs/libcuda.so -Wl,-rpath,/opt/dfprp/lib \
    && mkdir -p /out/new && cp dfprp dfprp.cl /out/new/

FROM nvidia/cuda:${CUDA}-base-ubuntu22.04
RUN apt-get update && apt-get install -y --no-install-recommends python3 ocl-icd-libopencl1 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /etc/OpenCL/vendors && echo libnvidia-opencl.so.1 > /etc/OpenCL/vendors/nvidia.icd
COPY --from=build /out/ /opt/dfprp/
COPY salad/salad_worker.py tools/tune.sh /opt/dfprp/
COPY bench/bench.sh /opt/dfprp/bench.sh
# NVIDIA_DISABLE_REQUIRE: start on hosts whose driver is older than CUDA 12.8 too (the OpenCL fallback covers them)
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    NVIDIA_DISABLE_REQUIRE=1 \
    LD_LIBRARY_PATH=/opt/dfprp/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
    DFPRP_EXE=/opt/dfprp/dfprp \
    WORK_DIR=/work \
    PYTHONUNBUFFERED=1
WORKDIR /work
ENTRYPOINT ["python3", "-u", "/opt/dfprp/salad_worker.py"]
