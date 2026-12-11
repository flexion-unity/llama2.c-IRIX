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
make mipspro-mips4
```

R4000, R4400, R4600:

```sh
make mipspro-mips3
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

To run the simple 15M (or 110M) stories model:

```sh
./run.mipspro-ip35 stories15M.bin
```

This should generate a short story and uses one thread per available CPU. The 15M model can run at about 117 token/sec on 16x 600 MHz MIPS R14000 machine.

You can also use the `-c` option to override number of threads. `--help` will print more options.


## SmolLM2: a model you can talk to

Warning: for "big iron" only :) You can expect about 5 tok/sec with the smollm2-360M model on a Origin 300 rack with a total of 16x 600 MHz R14000 CPUs and 6 GB RAM.


[SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) answers a wide range of questions. It has to be converted first, on a PC with Python 3 and numpy:

```sh
mkdir smollm2-135m && cd smollm2-135m
for f in config.json tokenizer.json model.safetensors; do
  wget https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/$f
done
cd ..
python3 convert_smollm2.py smollm2-135m smollm2-135m.bin
```

For the larger and smarter model replace `135M` with `360M`.

| Model | File size | Memory used |
|---|---|---|
| SmolLM2-135M | 269 MB | about 0.7 GB |
| SmolLM2-360M | 724 MB | about 1.7 GB |

Copy the `.bin` file to the IRIX machine, next to `tokenizer_smollm2.bin`, and start a chat:

```sh
./run.mipspro-ip35 smollm2-135m.bin -m chat -t 0.2
```

A low temperature (`-t`) gives more sensible answers. Press return at the system prompt to use the default one.

The 360M model needs a 64 bit build, a 32 bit one runs out of memory:

```sh
make mipspro-ip35 ABI=-64
```

If that still runs out of memory, check the limits of your shell (`limit` in csh, `ulimit -a` in sh).

The context is limited to 2048 tokens. `convert_smollm2.py --seq-len` changes that, but a longer one needs more memory.

