# Tuned for specific machine "IP" type. 
# For any other machine use mipspro-mips3 or mipspro-mips4.
# Try MIPSPRO_EXTRA=-lfastm for faster math functions, or MIPSPRO_EXTRA=-DPREFETCH_AHEAD=512
# for another prefetch distance (default 256, in floats. 0 = off).
MIPSPRO_EXTRA =

# 32 bit programs can use 2 GB of memory. For larger models: ABI=-64
ABI = -n32

# First target, so this is what a plain "make" runs.
help:
	@echo 'Please specify your machine type:'
	@echo ''
	@echo '  make mipspro-ip27    Origin 200/2000, Onyx2'
	@echo '  make mipspro-ip28    Indigo2 R10000'
	@echo '  make mipspro-ip30    Octane'
	@echo '  make mipspro-ip32    O2'
	@echo '  make mipspro-ip35    Origin 300/3000, Onyx 300/3000, Fuel, Tezro'
	@echo ''
	@echo 'Machine not listed? Build for its CPU type instead:'
	@echo '  make mipspro-mips3   R4000, R4400, R4600 (Indy, Indigo2, Indigo2 IMPACT with R4400)'
	@echo '  make mipspro-mips4   R5000, R8000, R10000 and newer'
	@echo ''
	@echo 'The program is built as run.<target>. Run "hinv" to see your IP and CPU type.'
	@echo ''
	@echo 'Optional extra compiler flags:'
	@echo '  make mipspro-ip30 MIPSPRO_EXTRA=-lfastm                  faster math functions'
	@echo '  make mipspro-ip30 MIPSPRO_EXTRA=-DPREFETCH_AHEAD=512     prefetch distance (default 256, 0 = off)'
	@echo '  make mipspro-ip35 ABI=-64                                64 bit, for models that need more than 2 GB'
	@echo ''
	@echo 'You also need a model to run. Start with stories15M.bin (60MB):'
	@echo '  wget https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin'

mipspro-ip27 mipspro-ip28 mipspro-ip30 mipspro-ip32 mipspro-ip35:
	cc run_bigendian_mipspro.c -o run.$@ $(ABI) -Ofast=`echo $@ | sed 's/mipspro-//'` $(MIPSPRO_EXTRA) -lm -lpthread

# Not tuned for a machine, only limited to the instruction set of the CPU.
mipspro-mips3 mipspro-mips4:
	cc run_bigendian_mipspro.c -o run.$@ $(ABI) -`echo $@ | sed 's/mipspro-//'` -O3 -OPT:roundoff=2:Olimit=0 $(MIPSPRO_EXTRA) -lm -lpthread
