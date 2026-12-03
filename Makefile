FILTER = grep -E "iterations|max|all nodes"

prog_omp: prog.cpp
	xlC_r -O1 -qsmp=omp -qarch=pwr8 prog.cpp -o prog_omp

prog_mpi: prog_mpi.cpp
	mpixlC -O1 -qarch=pwr8 prog_mpi.cpp -o prog_mpi

prog_hybrid: prog_mpi.cpp
	mpixlC -O1 -qsmp=omp -qarch=pwr8 prog_mpi.cpp -o prog_hybrid

upload:
	scp prog.cpp prog_mpi.cpp Makefile omp_*.lsf hyb_*.lsf polus:~/skmodel/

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

results:
	grep -E "threads|iterations|total" omp_*.out

results_mpi:
	grep -E "MPI processes|warning|M = |iterations|max|all nodes|total" prog_mpi.*.out

results_hybrid:
	grep -E "MPI processes|warning|M = |iterations|max|all nodes|total" hyb_*.out

clean:
	rm -f *.out *.err

.PHONY: upload local check_hybrid run400 run800 mpi80 mpi400 mpi800 hybrid400 hybrid800 results results_mpi results_hybrid clean
