FILTER = grep -E "iterations|max|all nodes"

ARCH = sm_60
HOST_COMP = mpicc
NVCC = /usr/local/cuda-10.2/bin/nvcc

prog_omp: prog.cpp
	xlC_r -O1 -qsmp=omp -qarch=pwr8 prog.cpp -o prog_omp

prog_mpi: prog_mpi.cpp
	mpixlC -O1 -qarch=pwr8 prog_mpi.cpp -o prog_mpi

prog_hybrid: prog_mpi.cpp
	mpixlC -O1 -qsmp=omp -qarch=pwr8 prog_mpi.cpp -o prog_hybrid

prog_cuda: prog_cuda.cu
	$(NVCC) -O1 -arch=$(ARCH) -ccbin $(HOST_COMP) prog_cuda.cu -o prog_cuda -lstdc++

prog_seq: prog.cpp
	xlC -O1 -qarch=pwr8 prog.cpp -o prog_seq

upload:
	scp prog.cpp prog_mpi.cpp prog_cuda.cu Makefile omp_*.lsf hyb_*.lsf cuda_*.lsf big_*.lsf polus:~/skmodel/

local:
	g++ -O1 -Wno-unknown-pragmas prog.cpp -o prog
	./prog 20 20
	./prog 40 40
	./prog 80 80

run400:
	bsub < omp_2_400x600.lsf
	bsub < omp_4_400x600.lsf
	bsub < omp_8_400x600.lsf
	bsub < omp_16_400x600.lsf

run800:
	bsub < omp_4_800x1200.lsf
	bsub < omp_8_800x1200.lsf
	bsub < omp_16_800x1200.lsf
	bsub < omp_32_800x1200.lsf

mpi80:
	mpisubmit.pl -p 1 prog_mpi -- 80 80
	mpisubmit.pl -p 2 prog_mpi -- 80 80
	mpisubmit.pl -p 4 prog_mpi -- 80 80

mpi400:
	mpisubmit.pl -p 2 prog_mpi -- 400 600
	mpisubmit.pl -p 4 prog_mpi -- 400 600
	mpisubmit.pl -p 8 prog_mpi -- 400 600
	mpisubmit.pl -p 16 prog_mpi -- 400 600

mpi800:
	mpisubmit.pl -p 4 prog_mpi -- 800 1200
	mpisubmit.pl -p 8 prog_mpi -- 800 1200
	mpisubmit.pl -p 16 prog_mpi -- 800 1200
	mpisubmit.pl -p 32 prog_mpi -- 800 1200

hybrid400:
	bsub < hyb_2x1_400x600.lsf
	bsub < hyb_2x2_400x600.lsf
	bsub < hyb_2x4_400x600.lsf
	bsub < hyb_2x8_400x600.lsf

hybrid800:
	bsub < hyb_4x1_800x1200.lsf
	bsub < hyb_4x2_800x1200.lsf
	bsub < hyb_4x4_800x1200.lsf
	bsub < hyb_4x8_800x1200.lsf

big_seq_omp:
	bsub < big_seq.lsf
	bsub < big_omp_4.lsf
	bsub < big_omp_8.lsf
	bsub < big_omp_16.lsf

big_omp_gpu:
	bsub < big_omp_20.lsf
	bsub < big_omp_160.lsf
	mpisubmit.pl -p 1 -g prog_cuda -- 12800 19200 30
	bsub < big_cuda_2.lsf

big_mpi:
	mpisubmit.pl -p 4 prog_mpi -- 12800 19200 30
	mpisubmit.pl -p 8 prog_mpi -- 12800 19200 30
	mpisubmit.pl -p 16 prog_mpi -- 12800 19200 30
	mpisubmit.pl -p 20 prog_mpi -- 12800 19200 30

big_hybrid:
	bsub < big_hyb_20x1.lsf
	bsub < big_hyb_20x2.lsf
	bsub < big_hyb_20x4.lsf
	bsub < big_hyb_20x8.lsf

results_big:
	grep -E "executed on|sequential|OpenMP threads|MPI processes|GPU|iterations|max\||all nodes|time" big_*.out prog_mpi.*.out prog_cuda.*.out

results:
	grep -E "threads|iterations|total" omp_*.out

results_mpi:
	grep -E "MPI processes|warning|M = |iterations|max|all nodes|total" prog_mpi.*.out

results_hybrid:
	grep -E "MPI processes|warning|M = |iterations|max|all nodes|total" hyb_*.out

clean:
	rm -f *.out *.err

.PHONY: upload local check_hybrid run400 run800 mpi80 mpi400 mpi800 hybrid400 hybrid800 big_seq_omp big_omp_gpu big_mpi big_hybrid results results_mpi results_hybrid results_big clean
