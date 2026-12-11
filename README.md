# llama2.c-IRIX

Inference Llama 2 in one file of pure C - for MIPS/IRIX

Fork of [karpathy/llama2.c](https://github.com/karpathy/llama2.c) but optimized for Silicon Graphics MIPS big endian CPUs and MIPSPro compiler.

## Building on IRIX with MIPSpro compiler

Run `make` to see a list of available make targets and select the one matching your hardware for best optimization.

Tuned for Octane (also: `ip32` = O2, `ip27` = Origin 2000, `ip35` = Origin 300/3000):

```sh
make mipspro-ip30
```

Any MIPS IV CPU (R5000, R8000, R10000 and later):

```sh
make mipspro
```

R4000, R4400, R4600:

```sh
make mipspro3
```

## Download a model

You need to download a model first. Start with the `stories15M.bin` (60MB) model:

```sh
wget https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
```

If you have enough RAM and CPU power (like 16 CPUs on numalink), you can also try the 110M model:

```sh
wget https://huggingface.co/karpathy/tinyllamas/resolve/main/stories110M.bin
```

## Run llama2

Quick test:

```sh
./run.mipspro-ip35 stories15M.bin
```

This should generate a short story and uses one thread per available CPU.

You can also use the `-c` option to override number of threads.

`--help` will print more options.
