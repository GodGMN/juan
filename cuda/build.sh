#!/bin/sh
set -eu
mkdir -p target
for size in nano 4 14; do
    flag=
    suffix=
    if [ "$size" = nano ]; then flag=-DJUAN_NANO; suffix=_nano; fi
    if [ "$size" = 14 ]; then flag=-DJUAN_14B; suffix=_14b; fi
    case "${1:-cuda}" in
      cuda) nvcc -O3 -std=c++17 -Xcompiler=-fPIC -shared -gencode=arch=compute_89,code=sm_89 -gencode=arch=compute_89,code=compute_89 $flag cuda/juan.cu -lcublas -o target/libjuan_cuda$suffix.so ;;
      hip) hipcc -O3 -std=c++17 -fPIC -shared --offload-arch=gfx1151 --offload-arch=gfx1100 $flag -x hip cuda/juan.cu -x none -lrocblas -o target/libjuan_hip$suffix.so ;;
      *) exit 2 ;;
    esac
done
